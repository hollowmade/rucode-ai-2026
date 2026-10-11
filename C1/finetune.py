"""
Задача C — дообучение WavLM-base-plus на анти-спуфинг (end-to-end, GPU).

Модель: WavLM (свёрточный энкодер заморожен) -> скрытые состояния слоя LAYER
        -> среднее по времени -> Linear(768, 2).
Обобщение на невиданные атаки:
  - атака A06 (voice conversion) и 1/6 дикторов настоящей речи не участвуют в обучении,
    на них после каждой эпохи считается ROC-AUC;
  - маленький learning rate для WavLM, аугментации: случайная длина куска (как в тесте),
    громкость, слабый шум;
  - в каждой эпохе настоящих и поддельных записей поровну.

  - v2: обрезка тишины в начале и конце записи (в ASVspoof 2019 длина тишины почти выдаёт
    класс — "Speech is silver, silence is golden", Müller et al., 2021), случайная
    полосовая фильтрация (другой микрофон / телефонная линия) и шум с разным SNR.

    python finetune.py          # обучение -> weights/finetune.pt
"""
import os
import random
import time

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from transformers import WavLMModel

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
os.environ["PYTHONHASHSEED"] = str(SEED)

MODEL_NAME = 'microsoft/wavlm-base-plus'
TRAIN_DIR = 'train_data'
HOLDOUT_ATTACK = 'A06'
LAYER = 6                 # средние слои SSL-моделей лучше всего ловят артефакты синтеза
EPOCHS, PER_CLASS, BATCH = 4, 2580, 8
CROP_LENGTHS = [2.0, 3.0, 3.5, 4.0, 4.5]
SR = 16000
DEVICE = 'cuda'
WEIGHTS = 'weights/finetune_v2.pt'


class SpoofNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.wavlm = WavLMModel.from_pretrained(MODEL_NAME)
        self.wavlm.feature_extractor._freeze_parameters()
        self.head = nn.Linear(self.wavlm.config.hidden_size, 2)

    def forward(self, x, mask):
        out = self.wavlm(x, attention_mask=mask, output_hidden_states=True)
        h = out.hidden_states[LAYER]                                   # [B, T, 768]
        frames = self.wavlm._get_feature_vector_attention_mask(h.shape[1], mask).unsqueeze(-1).float()
        pooled = (h * frames).sum(1) / frames.sum(1).clamp(min=1)
        return self.head(pooled)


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


def band_filter(x, rng):
    """Случайная полосовая фильтрация в частотной области."""
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / SR)
    lo, hi = rng.uniform(0, 300), rng.uniform(3400, 8000)
    X[(f < lo) | (f > hi)] *= rng.uniform(0, 0.3)
    return np.fft.irfft(X, len(x)).astype(np.float32)


def load(path, rng=None):
    x, sr = sf.read(path, dtype='float32')
    if x.ndim > 1:
        x = x.mean(1)
    x = trim_silence(x)
    if rng is not None:
        n = int(rng.choice(CROP_LENGTHS) * SR)
        if len(x) > n:
            s = rng.integers(0, len(x) - n + 1); x = x[s:s + n]
        if rng.random() < 0.5:
            x = band_filter(x, rng)
        if rng.random() < 0.5:
            snr = rng.uniform(10, 40)
            x = x + rng.normal(0, x.std() / 10 ** (snr / 20) + 1e-7, len(x)).astype(np.float32)
        x = x * rng.uniform(0.3, 1.0)
    return (x - x.mean()) / (x.std() + 1e-7)


def batchify(waves):
    n = max(len(w) for w in waves)
    x = np.zeros((len(waves), n), np.float32); m = np.zeros((len(waves), n), np.int64)
    for i, w in enumerate(waves):
        x[i, :len(w)] = w; m[i, :len(w)] = 1
    return torch.tensor(x).to(DEVICE), torch.tensor(m).to(DEVICE)


@torch.no_grad()
def score(model, paths, bs=8):
    model.eval(); out = []
    for i in range(0, len(paths), bs):
        x, m = batchify([load(p) for p in paths[i:i + bs]])
        with torch.autocast('cuda', dtype=torch.float16):
            out.append(torch.softmax(model(x, m).float(), 1)[:, 1].cpu().numpy())
    return np.concatenate(out)


def main():
    meta = pd.read_csv(os.path.join(TRAIN_DIR, 'targets.txt'), sep=' ', header=None,
                       names=['speaker', 'file', 'x', 'attack', 'label'])
    meta['path'] = [os.path.join(TRAIN_DIR, 'flac', f + '.flac') for f in meta.file]
    meta['y'] = (meta.label == 'spoof').astype(int)
    bona = meta[meta.y == 0]
    _, va_idx = next(GroupKFold(6).split(bona, groups=bona.speaker))
    val_bona = set(bona.index[va_idx])
    is_val = meta.index.isin(val_bona) | (meta.attack == HOLDOUT_ATTACK)
    tr, va = meta[~is_val], meta[is_val]
    va = pd.concat([va[va.y == 0], va[va.y == 1].sample(800, random_state=SEED)])
    print(f"обучение: {len(tr)} ({(tr.y == 0).sum()} настоящих), проверка: {len(va)} (атака {HOLDOUT_ATTACK} + новые дикторы)", flush=True)

    model = SpoofNet().to(DEVICE)
    opt = torch.optim.AdamW([{'params': model.wavlm.parameters(), 'lr': 2e-5},
                             {'params': model.head.parameters(), 'lr': 1e-3}], weight_decay=1e-2)
    scaler = torch.amp.GradScaler()
    lossf = nn.CrossEntropyLoss()
    rng = np.random.default_rng(SEED)
    tr_b, tr_s = tr[tr.y == 0], tr[tr.y == 1]
    os.makedirs('weights', exist_ok=True)
    best = 0
    for ep in range(EPOCHS):
        model.train(); t0 = time.time()
        ep_df = pd.concat([tr_b.sample(PER_CLASS, replace=True, random_state=SEED + ep),
                           tr_s.sample(PER_CLASS, random_state=SEED + ep)]).sample(frac=1, random_state=SEED + ep)
        for i in range(0, len(ep_df), BATCH):
            b = ep_df.iloc[i:i + BATCH]
            x, m = batchify([load(p, rng) for p in b.path])
            yb = torch.tensor(b.y.values).to(DEVICE)
            with torch.autocast('cuda', dtype=torch.float16):
                loss = lossf(model(x, m).float(), yb)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            if (i // BATCH) % 100 == 0:
                print(f"  эпоха {ep + 1} шаг {i // BATCH}/{len(ep_df) // BATCH} loss {loss.item():.3f} ({(time.time() - t0) / 60:.1f} мин)", flush=True)
        auc = roc_auc_score(va.y, score(model, list(va.path)))
        print(f"ЭПОХА {ep + 1}: AUC на невиданной атаке {HOLDOUT_ATTACK} и новых дикторах = {auc:.4f} ({(time.time() - t0) / 60:.1f} мин)", flush=True)
        if auc > best:
            best = auc
            torch.save(model.state_dict(), WEIGHTS)
    print(f"Лучший AUC {best:.4f}, веса -> {WEIGHTS}", flush=True)


if __name__ == '__main__':
    main()
