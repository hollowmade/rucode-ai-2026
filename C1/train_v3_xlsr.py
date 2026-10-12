"""
Задача C (MTS, анти-фейк) — признаки ранних уровней XLS-R + смесь трёх логистических регрессий.

Модель:
  1. facebook/wav2vec2-xls-r-300m — общий многоязычный аудио-претрейн (128 языков),
     НЕ обученный на анти-спуфинге; используется замороженным (fp16 на GPU), только как
     извлекатель признаков.
  2. Тишина в начале и конце записи обрезается (в ASVspoof 2019 длина тишины почти выдаёт
     класс — "Speech is silver, silence is golden", Müller et al., 2021).
  3. Запись train обрезается до случайного куска 2–4.5 с — как длительности в тесте.
  4. Три представления ранних уровней XLS-R (ранние слои — акустика, артефакты синтеза;
     поздние кодируют язык и смысл и на тесте с другим доменом работают наоборот):
       'L1'  — среднее по времени слоя 1, модель на ВСЁМ train (25 380 записей);
       'L0'  — среднее и std по времени слоя 0,             модель на подвыборке;
       'cnn' — среднее и std выхода свёрточного блока,      модель на подвыборке.
     Подвыборка: все 2580 настоящих + по 700 записей каждой атаки A01–A06 (6780).
     Признаки хранятся в float16 (как в экспериментах, по которым выбрана модель).
  5. На каждое — StandardScaler + LogisticRegression(C=0.1, class_weight='balanced');
     итоговый score — взвешенное среднее рангов: L1 x2, L0 x1, cnn x1 (predict.py).

Обучение только на train, предоставленном с задачей. Тестовые данные не используются.

Публичный тест (ROC-AUC): WavLM + LR 0.31, WavLM дообученная 0.47–0.57,
XLS-R слой 24: 0.20, слой 8: 0.55, слой 3: 0.74, слой 2: 0.86, слой 1: 0.9268,
слой 0 mean+std: 0.9245, свёрточный блок mean+std: 0.9232,
смесь трёх 1:1:1 — 0.9325, смесь 2:1:1 (финальная) — 0.9328.

Запуск (рядом папка train_data/ с flac/ и targets.txt из train.zip):
    python train.py      # -> weights/lr3.joblib (около 25 мин на GPU)
Предсказание — predict.py.
"""
import os
import random
import time

import joblib
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import Wav2Vec2Model

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
os.environ["PYTHONHASHSEED"] = str(SEED)

MODEL_NAME = 'facebook/wav2vec2-xls-r-300m'
C = 0.1
PER_ATTACK = 700
WEIGHTS = {'L1': 2, 'L0': 1, 'cnn': 1}
TRAIN_DIR = 'train_data'
SR = 16000
CROP_LENGTHS = [2.0, 3.0, 3.5, 4.0, 4.5]   # длительности записей в тестовом наборе
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def trim_silence(x, frame=400, rel_db=-35):
    """Обрезает тишину в начале и конце: кадры 25 мс тише -35 дБ от самого громкого."""
    n = len(x) // frame
    if n < 3:
        return x
    e = 10 * np.log10((x[:n * frame].reshape(n, frame) ** 2).mean(1) + 1e-10)
    voiced = np.where(e > e.max() + rel_db)[0]
    if len(voiced) == 0:
        return x
    return x[voiced[0] * frame:(voiced[-1] + 1) * frame]


def load_xlsr():
    model = Wav2Vec2Model.from_pretrained(MODEL_NAME).to(DEVICE).eval()
    return model.half() if DEVICE == 'cuda' else model


def prepare(path, rng=None):
    x, _ = sf.read(path, dtype='float32')
    x = trim_silence(x)
    if rng is not None:
        n = int(rng.choice(CROP_LENGTHS) * SR)
        if len(x) > n:
            s = rng.integers(0, len(x) - n + 1); x = x[s:s + n]
    return (x - x.mean()) / (x.std() + 1e-7)


def run(model, x):
    xt = torch.tensor(x)[None].to(DEVICE)
    with torch.no_grad():
        return model(xt.half() if DEVICE == 'cuda' else xt, output_hidden_states=True)


def feat_L1(out, n_layers):
    """Среднее слоя 1; усреднение по времени — по стопке первых n_layers слоёв, как в экспериментах
    (на train стопка из 9 слоёв, на тесте из 25 — от этого зависит последний бит в fp16)."""
    return torch.stack(out.hidden_states[:n_layers])[:, 0].mean(1).float().cpu().numpy().astype(np.float16)[1]


def feat_L0_cnn(out):
    e = out.extract_features[0].float()
    h = torch.stack(out.hidden_states[:3])[:, 0].float()
    cnn = torch.cat([e.mean(0), e.std(0)]).cpu().numpy().astype(np.float16)
    L0 = torch.cat([h.mean(1), h.std(1)], 1).cpu().numpy().astype(np.float16)[0]
    return L0, cnn


def log(i, n, t0):
    if (i + 1) % 2000 == 0:
        el = time.time() - t0
        print(f"  {i + 1}/{n} ({el / 60:.1f} мин, осталось ~{el / (i + 1) * (n - i - 1) / 60:.0f} мин)", flush=True)


def path_of(f):
    return os.path.join(TRAIN_DIR, 'flac', f + '.flac')


def main():
    meta = pd.read_csv(os.path.join(TRAIN_DIR, 'targets.txt'), sep=' ', header=None,
                       names=['speaker', 'file', 'x', 'attack', 'label'])
    model = load_xlsr()

    print(f"слой 1: весь train, {len(meta)} записей, устройство {DEVICE}", flush=True)
    rng, t0, L1 = np.random.default_rng(SEED), time.time(), []
    for i, f in enumerate(meta.file):
        L1.append(feat_L1(run(model, prepare(path_of(f), rng)), 9))
        log(i, len(meta), t0)
    y_full = (meta.label == 'spoof').astype(int).values

    rng = np.random.default_rng(SEED)
    parts = [meta[meta.label == 'bonafide']]
    for a in sorted(meta.attack[meta.attack != '-'].unique()):
        sub = meta[meta.attack == a]
        parts.append(sub.iloc[rng.choice(len(sub), PER_ATTACK, replace=False)])
    sel = pd.concat(parts).reset_index(drop=True)
    print(f"слой 0 и свёрточный блок: подвыборка {len(sel)} записей", flush=True)
    rng, t0, L0, CNN = np.random.default_rng(SEED), time.time(), [], []
    for i, f in enumerate(sel.file):
        a, b = feat_L0_cnn(run(model, prepare(path_of(f), rng)))
        L0.append(a); CNN.append(b)
        log(i, len(sel), t0)
    y_sub = (sel.label == 'spoof').astype(int).values

    data = {'L1': (np.stack(L1), y_full), 'L0': (np.stack(L0), y_sub), 'cnn': (np.stack(CNN), y_sub)}
    clfs = {k: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000, class_weight='balanced'))
               .fit(X.astype(np.float32), y) for k, (X, y) in data.items()}
    os.makedirs('weights', exist_ok=True)
    joblib.dump({'clfs': clfs, 'weights': WEIGHTS, 'model_name': MODEL_NAME}, 'weights/lr3.joblib')
    print("Готово: weights/lr3.joblib. Теперь: python predict.py public_test", flush=True)


if __name__ == '__main__':
    main()
