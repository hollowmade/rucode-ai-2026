"""
Задача A (MTS, эмоции по аудио) — MLP на эмбеддингах.

Модель: стандартизация признаков -> Dropout(0.2) -> Linear(2048, 1024) -> BatchNorm -> GELU
        -> Dropout(0.4) -> Linear(1024, 4). Около 2.1 млн параметров.
Обучение: AdamW + OneCycle, 40 эпох, CrossEntropy с весами классов (под macro-F1)
          и label smoothing 0.05.
Отложенная выборка 20%: логрегрессия из базового решения 0.7451, логрегрессия со
стандартизацией 0.8057, эта модель 0.8642 (macro-F1).

Запуск (рядом должен лежать train.npz):
    python train.py            # обучение на всём train, веса -> weights/model.pt
    python train.py --holdout  # обучение на 80%, macro-F1 на отложенных 20%
Предсказание делает predict.py по сохранённым весам.
"""
import argparse
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

SEED = 42

# Фиксируем все генераторы случайных чисел для воспроизводимости
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
os.environ["PYTHONHASHSEED"] = str(SEED)
torch.use_deterministic_algorithms(True)

HIDDEN, DROPOUT, EPOCHS, BATCH = 1024, 0.4, 40, 512
WEIGHTS_PATH = os.path.join('weights', 'model.pt')


def make_model(n_in, n_classes):
    return nn.Sequential(
        nn.Dropout(0.2),
        nn.Linear(n_in, HIDDEN), nn.BatchNorm1d(HIDDEN), nn.GELU(), nn.Dropout(DROPOUT),
        nn.Linear(HIDDEN, n_classes),
    )


def fit(X, y, n_classes, X_val=None, y_val=None):
    torch.manual_seed(SEED)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xt, yt = torch.tensor((X - mu) / sd), torch.tensor(y)
    model = make_model(X.shape[1], n_classes)
    weights = torch.tensor(len(y) / (n_classes * np.bincount(y)), dtype=torch.float32)
    lossf = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=EPOCHS * (len(y) // BATCH + 1))
    for ep in range(EPOCHS):
        t = time.time(); model.train()
        perm = torch.randperm(len(y))
        for i in range(0, len(y), BATCH):
            b = perm[i:i + BATCH]
            opt.zero_grad(); lossf(model(Xt[b]), yt[b]).backward(); opt.step(); sched.step()
        msg = f"  эпоха {ep + 1:2d}/{EPOCHS} ({time.time() - t:.0f} c)"
        if X_val is not None:
            msg += f"  macro-F1 на отложенных = {f1_score(y_val, predict_idx(model, mu, sd, X_val), average='macro'):.4f}"
        print(msg, flush=True)
    return model, mu, sd


def predict_idx(model, mu, sd, X):
    model.eval()
    with torch.no_grad():
        return model(torch.tensor((X - mu) / sd)).argmax(1).numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--holdout', action='store_true', help='оценить на отложенных 20%% вместо обучения финальной модели')
    args = parser.parse_args()

    data = np.load('train.npz')
    X, y_str = data['embeddings'].astype(np.float32), data['targets']
    classes = np.unique(y_str)
    y = np.searchsorted(classes, y_str)

    if args.holdout:
        Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
        fit(Xtr, ytr, len(classes), Xva, yva)
        return

    model, mu, sd = fit(X, y, len(classes))
    os.makedirs('weights', exist_ok=True)
    torch.save({'state_dict': model.state_dict(), 'mu': mu, 'sd': sd, 'classes': classes.tolist()}, WEIGHTS_PATH)
    print(f"Модель обучена, веса сохранены в {WEIGHTS_PATH}. Теперь: python predict.py public_test.npz")


if __name__ == '__main__':
    main()
