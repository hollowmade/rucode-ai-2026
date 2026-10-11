"""
Задача C (MTS, анти-фейк) — признаки ранних слоёв XLS-R + логистическая регрессия.

Модель:
  1. facebook/wav2vec2-xls-r-300m — общий многоязычный аудио-претрейн (128 языков),
     НЕ обученный на анти-спуфинге; используется замороженным, только как извлекатель признаков.
  2. Тишина в начале и конце записи обрезается (в ASVspoof 2019 длина тишины почти выдаёт
     класс — "Speech is silver, silence is golden", Müller et al., 2021).
  3. Запись train обрезается до случайного куска 2–4.5 с — как длительности в тесте.
  4. Признак — среднее по времени скрытого состояния слоя LAYERS (ранний слой: акустика,
     артефакты синтеза; поздние слои кодируют язык и смысл и на тесте с другим доменом
     работают наоборот).
  5. StandardScaler + LogisticRegression(C=0.1, class_weight='balanced').

Обучение только на train, предоставленном с задачей. Тестовые данные не используются.

Публичный тест (ROC-AUC): WavLM + LR 0.31, WavLM дообученная 0.47–0.57,
XLS-R слой 24: 0.20, слой 8: 0.55, слой 3: 0.74, слой 2: 0.86, слой 1: 0.93.

Запуск (рядом папка train_data/ с flac/ и targets.txt из train.zip):
    python train.py      # -> weights/lr.joblib (около 20 мин на GPU, несколько часов на CPU)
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
LAYERS = [1]
C = 0.1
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


def features(model, paths, rng=None):
    """[N, len(LAYERS) * 1024]: среднее по времени скрытых состояний слоёв LAYERS."""
    out, t0 = [], time.time()
    for i, p in enumerate(paths):
        x, _ = sf.read(p, dtype='float32')
        if x.ndim > 1:
            x = x.mean(1)
        x = trim_silence(x)
        if rng is not None:
            n = int(rng.choice(CROP_LENGTHS) * SR)
            if len(x) > n:
                s = rng.integers(0, len(x) - n + 1); x = x[s:s + n]
        x = (x - x.mean()) / (x.std() + 1e-7)
        xt = torch.tensor(x)[None].to(DEVICE)
        with torch.no_grad():
            hs = model(xt.half() if DEVICE == 'cuda' else xt, output_hidden_states=True).hidden_states
        out.append(torch.cat([hs[l][0].mean(0) for l in LAYERS]).float().cpu().numpy())
        if (i + 1) % 2000 == 0:
            el = time.time() - t0
            print(f"  {i + 1}/{len(paths)} ({el / 60:.1f} мин, осталось ~{el / (i + 1) * (len(paths) - i - 1) / 60:.0f} мин)", flush=True)
    return np.stack(out)


def main():
    meta = pd.read_csv(os.path.join(TRAIN_DIR, 'targets.txt'), sep=' ', header=None,
                       names=['speaker', 'file', 'x', 'attack', 'label'])
    y = (meta.label == 'spoof').astype(int).values
    paths = [os.path.join(TRAIN_DIR, 'flac', f + '.flac') for f in meta.file]
    print(f"train: {len(y)} записей ({(y == 0).sum()} настоящих), устройство {DEVICE}", flush=True)
    X = features(load_xlsr(), paths, np.random.default_rng(SEED))
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000, class_weight='balanced'))
    clf.fit(X, y)
    os.makedirs('weights', exist_ok=True)
    joblib.dump({'clf': clf, 'layers': LAYERS, 'model_name': MODEL_NAME}, 'weights/lr.joblib')
    print("Готово: weights/lr.joblib. Теперь: python predict.py public_test", flush=True)


if __name__ == '__main__':
    main()
