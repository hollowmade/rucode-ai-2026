"""
Ещё два независимых вида признаков для задачи C (порядок, сид, обрезка тишины и кропы —
как в feat_spec.py train_full):

  mod    — модуляционный спектр: лог-энергия 20 полос (треугольные фильтры по мел-шкале) во
           времени -> БПФ по времени -> мощность в 8 полосах частот модуляции 0.5–25 Гц.
           Синтезированная речь обычно слишком «ровная», без естественных микроколебаний.
  phase2 — фаза подробнее: STFT n_fft=1024 (513 полос), отклонение мгновенной частоты —
           перцентили 10/50/90 модуля и std; групповая задержка — среднее модуля и std.

    python feat_mod.py mod test      python feat_mod.py mod train_full
    python feat_mod.py phase2 test   python feat_mod.py phase2 train_full
"""
import glob
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

from train import SEED, path_of, prepare

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
SR = 16000


def mel_fb(n_fft, n_mels, sr=SR):
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    imel = lambda m: 700 * (10 ** (m / 2595) - 1)
    pts = imel(np.linspace(mel(0), mel(sr / 2), n_mels + 2))
    freqs = np.linspace(0, sr / 2, n_fft // 2 + 1)
    fb = np.zeros((n_mels, len(freqs)), np.float32)
    for i in range(n_mels):
        l, c, r = pts[i], pts[i + 1], pts[i + 2]
        fb[i] = np.clip(np.minimum((freqs - l) / (c - l), (r - freqs) / (r - c)), 0, None)
    return torch.tensor(fb, device=DEVICE)


FB = mel_fb(512, 20)
WIN512, WIN1024 = torch.hann_window(400).to(DEVICE), torch.hann_window(1024).to(DEVICE)
MOD_EDGES = [0.5, 1, 2, 4, 6, 8, 12, 16, 25]           # Гц, полосы частот модуляции
FRAME_RATE = SR / 160                                   # 100 кадров в секунду


def mod_stats(x):
    X = torch.stft(torch.tensor(x).to(DEVICE), n_fft=512, hop_length=160, win_length=400, window=WIN512, return_complex=True)
    E = torch.log(FB @ (X.abs() ** 2) + 1e-8)            # [20, T]
    E = E - E.mean(1, keepdim=True)
    M = torch.fft.rfft(E, n=max(E.shape[1], 256), dim=1).abs() ** 2
    f = torch.fft.rfftfreq(max(E.shape[1], 256), 1 / FRAME_RATE).to(DEVICE)
    bands = [torch.log(M[:, (f >= lo) & (f < hi)].mean(1) + 1e-8) for lo, hi in zip(MOD_EDGES[:-1], MOD_EDGES[1:])]
    return torch.cat(bands).cpu().numpy().astype(np.float32)          # 20 * 8 = 160


def wrap(p):
    return torch.remainder(p + np.pi, 2 * np.pi) - np.pi


EXP1024 = (2 * np.pi * 160 * torch.arange(513, device=DEVICE) / 1024)[:, None]


def phase2_stats(x):
    X = torch.stft(torch.tensor(x).to(DEVICE), n_fft=1024, hop_length=160, win_length=1024, window=WIN1024, return_complex=True)
    ph = torch.angle(X)
    inst = wrap(ph[:, 1:] - ph[:, :-1] - EXP1024).abs()
    gd = wrap(ph[1:, :] - ph[:-1, :])
    q = torch.quantile(inst, torch.tensor([0.1, 0.5, 0.9], device=DEVICE), dim=1)
    return torch.cat([q.reshape(-1), inst.std(1), gd.abs().mean(1), gd.std(1)]).cpu().numpy().astype(np.float32)


def main():
    kind, part = sys.argv[1], sys.argv[2]
    fn = {'mod': mod_stats, 'phase2': phase2_stats}[kind]
    cache = f'cache_{kind}'
    os.makedirs(cache, exist_ok=True)
    if part == 'train_full':
        sel = pd.read_csv(os.path.join('train_data', 'targets.txt'), sep=' ', header=None,
                          names=['speaker', 'file', 'x', 'attack', 'label'])
        paths, rng = [path_of(f) for f in sel.file], np.random.default_rng(SEED)
        sel.to_csv(f'{cache}/train_full_meta.csv', index=False)
    else:
        paths, rng = sorted(glob.glob('public_test/*.wav')), None
        pd.DataFrame({'idx': [os.path.basename(p) for p in paths]}).to_csv(f'{cache}/public_test_idx.csv', index=False)
    t0 = time.time()
    feats = [fn(prepare(p, rng)) for p in paths]
    out = 'train_full' if part == 'train_full' else 'public_test'
    np.save(f'{cache}/{out}_feats.npy', np.stack(feats))
    print(f'Готово: {cache}/{out}_feats.npy {np.stack(feats).shape} ({(time.time() - t0) / 60:.1f} мин)', flush=True)


if __name__ == '__main__':
    main()
