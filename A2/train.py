"""
Задача A (MTS, эмоции по аудио) — ансамбль MLP с адаптацией к домену теста.

Проблема: на случайной отложенной выборке MLP даёт macro-F1 0.86, а в Контесте 0.755.
Публичный тест отличается от train (классификатор train/test: AUC 0.75), и чем реплика
train больше похожа на тест, тем хуже её угадывает модель.

Решение:
  1. Веса важности: реплики train, похожие на тест, весят больше при обучении.
     Похожесть — вероятность "это тест" от логистической регрессии на PCA-256
     (train против public_test, out-of-fold). Вес = p / (1 - p), обрезанный в [0.05, 20].
  2. Ансамбль из 3 MLP с разными сидами (усреднение вероятностей).
  3. Самообучение (несколько этапов): ансамбль предыдущего этапа размечает public_test,
     уверенные ответы добавляются в обучение, и 3 MLP обучаются заново.
     Этап 2: порог уверенности 0.7, вес тестовых реплик = медиана весов train.
     Этап 3: метки от ансамбля этапа 2, порог 0.6, вес = 95-й перцентиль весов train
             (тестовые реплики точнее всего описывают нужный домен).
     Разметка теста не используется — только эмбеддинги.
     Этап 4: метки от этапа 3, порог 0.5, вес = 99-й перцентиль.
     Контест (public): A1 75.55, этап 2 76.54, этап 3 77.30.

MLP: стандартизация -> Dropout(0.2) -> Linear(2048,1024) -> BatchNorm -> GELU -> Dropout(0.4)
     -> Linear(1024,4); AdamW + OneCycle, 40 эпох, веса классов, label smoothing 0.05.

Запуск (рядом train.npz и public_test.npz):
    python train.py --stages 4   # этапы 1-4 -> weights/stage{1,2,3,4}_seed*.pt
Если веса этапа уже есть в weights/, этап не переобучается, а загружается.
Предсказание делает predict.py по сохранённым весам.
"""
import argparse
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

SEED = 42
SEEDS = [42, 1, 2]

# Фиксируем все генераторы случайных чисел для воспроизводимости
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
os.environ["PYTHONHASHSEED"] = str(SEED)
torch.use_deterministic_algorithms(True)

HIDDEN, DROPOUT, EPOCHS, BATCH = 1024, 0.4, 40, 512
# этап -> (порог уверенности псевдометок, перцентиль весов train для тестовых реплик)
PSEUDO = {2: (0.7, 50), 3: (0.6, 95), 4: (0.5, 99)}
WEIGHTS_DIR = 'weights'


def make_model(n_in, n_classes):
    return nn.Sequential(
        nn.Dropout(0.2),
        nn.Linear(n_in, HIDDEN), nn.BatchNorm1d(HIDDEN), nn.GELU(), nn.Dropout(DROPOUT),
        nn.Linear(HIDDEN, n_classes),
    )


def importance_weights(X, X_test):
    """p(тест | x) / p(train | x) для каждой реплики train (out-of-fold)."""
    mu, sd = X.mean(0), X.std(0) + 1e-6
    pca = PCA(256, random_state=SEED).fit((X[::4] - mu) / sd)
    Z = np.vstack([pca.transform((X - mu) / sd), pca.transform((X_test - mu) / sd)])
    is_test = np.r_[np.zeros(len(X)), np.ones(len(X_test))]
    p = np.zeros(len(Z))
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=SEED).split(Z, is_test):
        clf = LogisticRegression(max_iter=1000, class_weight='balanced').fit(Z[tr], is_test[tr])
        p[va] = clf.predict_proba(Z[va])[:, 1]
    p = p[:len(X)]
    return np.clip(p / (1 - p), 0.05, 20)


def fit_one(Xn, y, sample_w, n_classes, seed):
    torch.manual_seed(seed)
    model = make_model(Xn.shape[1], n_classes)
    Xt, yt = torch.tensor(Xn), torch.tensor(y)
    cw = torch.tensor(len(y) / (n_classes * np.bincount(y, minlength=n_classes)), dtype=torch.float32)
    sw = torch.tensor(sample_w / sample_w.mean(), dtype=torch.float32)
    lossf = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.05, reduction='none')
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=EPOCHS * (len(y) // BATCH + 1))
    for ep in range(EPOCHS):
        t = time.time(); model.train()
        perm = torch.randperm(len(y))
        for i in range(0, len(y), BATCH):
            b = perm[i:i + BATCH]
            opt.zero_grad(); (lossf(model(Xt[b]), yt[b]) * sw[b]).mean().backward(); opt.step(); sched.step()
        if (ep + 1) % 10 == 0:
            print(f"    сид {seed}: эпоха {ep + 1}/{EPOCHS} ({time.time() - t:.0f} c/эпоха)", flush=True)
    return model


def predict_proba(models, X):
    probs = []
    for model in models:
        model.eval()
        with torch.no_grad():
            probs.append(torch.softmax(model(torch.tensor(X)), 1).numpy())
    return np.mean(probs, axis=0)


def train_stage(name, Xn, y, w, n_classes, extra):
    paths = [os.path.join(WEIGHTS_DIR, f'{name}_seed{seed}.pt') for seed in SEEDS]
    if all(os.path.exists(pth) for pth in paths):
        print(f"  {name}: веса уже есть, загружаем", flush=True)
        models = []
        for pth in paths:
            model = make_model(Xn.shape[1], n_classes)
            model.load_state_dict(torch.load(pth, weights_only=False)['state_dict'])
            models.append(model)
        return models
    models = []
    for seed in SEEDS:
        print(f"  {name}: обучаем MLP с сидом {seed}", flush=True)
        model = fit_one(Xn, y, w, n_classes, seed)
        torch.save({'state_dict': model.state_dict(), **extra}, os.path.join(WEIGHTS_DIR, f'{name}_seed{seed}.pt'))
        models.append(model)
    return models


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stages', type=int, default=4, help='сколько этапов обучить (1 = без самообучения)')
    args = parser.parse_args()

    data = np.load('train.npz')
    X, y_str = data['embeddings'].astype(np.float32), data['targets']
    X_test = np.load('public_test.npz')['embeddings'].astype(np.float32)
    classes = np.unique(y_str)
    y = np.searchsorted(classes, y_str)
    os.makedirs(WEIGHTS_DIR, exist_ok=True)

    print("Считаем веса важности (похожесть реплик train на тест)...", flush=True)
    w = importance_weights(X, X_test)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xn, Xn_test = (X - mu) / sd, (X_test - mu) / sd
    extra = {'mu': mu, 'sd': sd, 'classes': classes.tolist()}

    models = train_stage('stage1', Xn, y, w, len(classes), extra)
    print("Этап 1 готов: python predict.py public_test.npz stage1", flush=True)
    for stage in range(2, args.stages + 1):
        conf, pct = PSEUDO[stage]
        P = predict_proba(models, Xn_test)
        sure = P.max(1) >= conf
        print(f"Этап {stage}: псевдометок {sure.sum()} из {len(P)} (p >= {conf}), "
              f"вес тестовых реплик = {pct}-й перцентиль", flush=True)
        X2 = np.vstack([Xn, Xn_test[sure]])
        y2 = np.r_[y, P.argmax(1)[sure]]
        w2 = np.r_[w, np.full(sure.sum(), np.percentile(w, pct))]
        models = train_stage(f'stage{stage}', X2, y2, w2, len(classes), extra)
        print(f"Этап {stage} готов: python predict.py public_test.npz stage{stage}", flush=True)


if __name__ == '__main__':
    main()
