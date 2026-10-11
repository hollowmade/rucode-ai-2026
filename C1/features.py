"""
Признаки для задачи C: скрытые состояния WavLM-base-plus (общий аудио-претрейн, не анти-спуфинг),
усреднённые по времени (mean + std) для каждого из 13 слоёв.

Перед WavLM запись обрезается до случайного куска длиной 2–4.5 с (как в тестовом наборе:
там все записи нарезаны на 2, 3, 3.5, 4, 4.5 с). Иначе модель может выучить
длительность и тишину вокруг фразы, которые в ASVspoof 2019 отличают подделки,
вместо самих артефактов синтеза.
"""
import time

import numpy as np
import soundfile as sf
import torch
from transformers import WavLMModel

MODEL_NAME = 'microsoft/wavlm-base-plus'
SR = 16000
CROP_LENGTHS = [2.0, 3.0, 3.5, 4.0, 4.5]   # длительности, как в тестовом наборе


DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def load_model():
    torch.set_num_threads(12)
    model = WavLMModel.from_pretrained(MODEL_NAME).to(DEVICE)
    model.eval()
    return model


def load_audio(path, crop_rng=None):
    x, sr = sf.read(path, dtype='float32')
    assert sr == SR, f'{path}: частота {sr}, ожидается {SR}'
    if x.ndim > 1:
        x = x.mean(1)
    if crop_rng is not None:
        n = int(crop_rng.choice(CROP_LENGTHS) * SR)
        if len(x) > n:
            start = crop_rng.integers(0, len(x) - n + 1)
            x = x[start:start + n]
    return (x - x.mean()) / (x.std() + 1e-7)   # как в нормализации входа WavLM


@torch.no_grad()
def embed(model, x):
    """Возвращает [13, 768 * 2]: mean и std по времени для каждого слоя."""
    out = model(torch.tensor(x)[None].to(DEVICE), output_hidden_states=True)
    h = torch.stack(out.hidden_states)[:, 0]          # [13, T, 768]
    return torch.cat([h.mean(1), h.std(1)], 1).cpu().numpy().astype(np.float16)


def embed_files(paths, crop_seed=None, log_every=500):
    model = load_model()
    rng = np.random.default_rng(crop_seed) if crop_seed is not None else None
    feats, t0 = [], time.time()
    for i, p in enumerate(paths):
        feats.append(embed(model, load_audio(p, rng)))
        if (i + 1) % log_every == 0:
            el = time.time() - t0
            print(f"  {i + 1}/{len(paths)} ({el / 60:.1f} мин, осталось ~{el / (i + 1) * (len(paths) - i - 1) / 60:.0f} мин)", flush=True)
    return np.stack(feats)
