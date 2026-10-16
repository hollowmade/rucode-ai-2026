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
  3. Самообучение (несколько этапов): ансамбль предыдущего этапа размечает тестовые
     реплики, уверенные ответы добавляются в обучение, и MLP обучаются заново.
     Этап 2: порог уверенности 0.7, вес тестовых реплик = медиана весов train.
     Этап 3: метки от ансамбля этапа 2, порог 0.6, вес = 95-й перцентиль весов train
             (тестовые реплики точнее всего описывают нужный домен).
     Этап 4: метки от этапа 3, порог 0.5, вес = 99-й перцентиль.
     Разметка теста не используется — только эмбеддинги.
  4. На последнем этапе ансамбль расширяется сетями другой формы (ARCHS): 3 'wide'
     (1024), 3 'deep' (1024-512), 3 'narrow' (512) — ошибки разных архитектур меньше
     совпадают. Финальная модель — 9 сетей.
  Контест (public): A1 75.55, этап 2 76.54, этап 3 77.30, этап 4 (3 сети) 77.55,
  этап 4 (9 сетей, финальная) 77.61.

MLP: стандартизация -> Dropout(0.2) -> [Linear -> BatchNorm -> GELU -> Dropout(0.4)] x слои
     -> Linear(., 4); AdamW + OneCycle, 40 эпох, веса классов, label smoothing 0.05.

Запуск (рядом train.npz и public_test.npz):
    python train.py
        этапы 1-4 на public_test -> weights/
    python train.py --pseudo-tests public_test.npz private_test.npz --weights-dir weights_private
        финал: самообучение на публичном и закрытом тесте -> weights_private/
Если веса этапа уже есть, этап не переобучается, а загружается. Этап 1 не зависит от
--pseudo-tests, поэтому его веса берутся из weights/, если они там есть.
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

DROPOUT, EPOCHS, BATCH = 0.4, 40, 512
# архитектура -> размеры скрытых слоёв; 'wide' используется на всех этапах,
# остальные добавляются в ансамбль только на последнем этапе
ARCHS = {'wide': (1024,), 'deep': (1024, 512), 'narrow': (512,)}
# этап -> (порог уверенности псевдометок, перцентиль весов train для тестовых реплик)
PSEUDO = {2: (0.7, 50), 3: (0.6, 95), 4: (0.5, 99)}
N_STAGES = 4
WEIGHTS_DIR = 'weights'


def make_model(n_in, n_classes, hidden=ARCHS['wide']):
    layers, prev = [nn.Dropout(0.2)], n_in
    for h in hidden:
        layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.GELU(), nn.Dropout(DROPOUT)]
        prev = h
    return nn.Sequential(*layers, nn.Linear(prev, n_classes))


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


def fit_one(Xn, y, sample_w, n_classes, seed, hidden):
    torch.manual_seed(seed)
    model = make_model(Xn.shape[1], n_classes, hidden)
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


def weight_path(weights_dir, stage, arch, seed):
    """Имена 'wide' без суффикса архитектуры — совместимы с весами первых версий A2."""
    suffix = '' if arch == 'wide' else f'_{arch}'
    return os.path.join(weights_dir, f'stage{stage}{suffix}_seed{seed}.pt')


def load_model(path, n_in, n_classes):
    saved = torch.load(path, weights_only=False)
    model = make_model(n_in, n_classes, tuple(saved.get('hidden', ARCHS['wide'])))
    model.load_state_dict(saved['state_dict'])
    return model


def train_stage(stage, archs, Xn, y, w, n_classes, extra, weights_dir):
    models = []
    for arch in archs:
        for seed in SEEDS:
            path = weight_path(weights_dir, stage, arch, seed)
            fallback = weight_path(WEIGHTS_DIR, stage, arch, seed)
            if stage == 1 and not os.path.exists(path) and os.path.exists(fallback):
                path = fallback   # этап 1 не зависит от --pseudo-tests
            if os.path.exists(path):
                print(f"  этап {stage} {arch} сид {seed}: веса уже есть, загружаем", flush=True)
                models.append(load_model(path, Xn.shape[1], n_classes))
                continue
            print(f"  этап {stage} {arch} сид {seed}: обучаем", flush=True)
            model = fit_one(Xn, y, w, n_classes, seed, ARCHS[arch])
            torch.save({'state_dict': model.state_dict(), 'hidden': list(ARCHS[arch]), **extra}, path)
            models.append(model)
    return models


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pseudo-tests', nargs='+', default=['public_test.npz'],
                        help='тестовые наборы (без разметки) для самообучения')
    parser.add_argument('--weights-dir', default=WEIGHTS_DIR, help='куда сохранять веса')
    parser.add_argument('--final-archs', nargs='+', default=list(ARCHS), choices=list(ARCHS),
                        help='архитектуры сетей на последнем этапе')
    args = parser.parse_args()

    data = np.load('train.npz')
    X, y_str = data['embeddings'].astype(np.float32), data['targets']
    X_public = np.load('public_test.npz')['embeddings'].astype(np.float32)
    X_pool = np.vstack([np.load(p)['embeddings'].astype(np.float32) for p in args.pseudo_tests])
    classes = np.unique(y_str)
    y = np.searchsorted(classes, y_str)
    os.makedirs(args.weights_dir, exist_ok=True)
    print(f"Самообучение на: {', '.join(args.pseudo_tests)} ({len(X_pool)} реплик); веса -> {args.weights_dir}/", flush=True)

    print("Считаем веса важности (похожесть реплик train на публичный тест)...", flush=True)
    w = importance_weights(X, X_public)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xn, Xn_pool = (X - mu) / sd, (X_pool - mu) / sd
    extra = {'mu': mu, 'sd': sd, 'classes': classes.tolist()}

    models = train_stage(1, ['wide'], Xn, y, w, len(classes), extra, args.weights_dir)
    for stage in range(2, N_STAGES + 1):
        conf, pct = PSEUDO[stage]
        P = predict_proba(models, Xn_pool)
        sure = P.max(1) >= conf
        print(f"Этап {stage}: псевдометок {sure.sum()} из {len(P)} (p >= {conf}), "
              f"вес тестовых реплик = {pct}-й перцентиль", flush=True)
        X2 = np.vstack([Xn, Xn_pool[sure]])
        y2 = np.r_[y, P.argmax(1)[sure]]
        w2 = np.r_[w, np.full(sure.sum(), np.percentile(w, pct))]
        archs = args.final_archs if stage == N_STAGES else ['wide']
        models = train_stage(stage, archs, X2, y2, w2, len(classes), extra, args.weights_dir)
    print(f"Готово. Теперь: python predict.py <тест.npz> --weights-dir {args.weights_dir}", flush=True)


if __name__ == '__main__':
    main()
