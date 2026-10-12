"""
Фазовые признаки для задачи C: вокодеры синтеза часто восстанавливают фазу неестественно.
STFT как в feat_spec.py (n_fft=512, окно 25 мс, шаг 10 мс), для каждой из 257 полос:
  - отклонение мгновенной частоты (разность фазы между кадрами минус ожидаемый сдвиг,
    свёрнутая в [-pi, pi]): среднее модуля и std;
  - групповая задержка (разность фазы между соседними полосами): среднее модуля и std.
Обрезка тишины и кропы — как в train.py, порядок и сид — как в feat_spec.py train_full.

    python feat_phase.py test
    python feat_phase.py train_full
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
CACHE = 'cache_phase'
WINDOW = torch.hann_window(400).to(DEVICE)
HOP, NFFT = 160, 512
EXPECTED = (2 * np.pi * HOP * torch.arange(NFFT // 2 + 1, device=DEVICE) / NFFT)[:, None]


def wrap(p):
    return torch.remainder(p + np.pi, 2 * np.pi) - np.pi


def phase_stats(x):
    X = torch.stft(torch.tensor(x).to(DEVICE), n_fft=NFFT, hop_length=HOP, win_length=400, window=WINDOW, return_complex=True)
    ph = torch.angle(X)                                     # [257, T]
    inst = wrap(ph[:, 1:] - ph[:, :-1] - EXPECTED)          # отклонение мгновенной частоты
    gd = wrap(ph[1:, :] - ph[:-1, :])                       # групповая задержка, [256, T]
    w = (X.abs() > 1e-4).float()                            # не считать фазу там, где почти нет энергии
    inst_w, gd_w = w[:, 1:] * w[:, :-1], w[1:, :] * w[:-1, :]
    def ms(v, m):
        n = m.sum(1).clamp(min=1)
        mean = (v.abs() * m).sum(1) / n
        std = torch.sqrt(((v - (v * m).sum(1, keepdim=True) / n[:, None]) ** 2 * m).sum(1) / n)
        return mean, std
    a, b = ms(inst, inst_w); c, d = ms(gd, gd_w)
    return torch.cat([a, b, c, d]).cpu().numpy().astype(np.float32)


def main():
    part = sys.argv[1]
    os.makedirs(CACHE, exist_ok=True)
    if part == 'train_full':
        sel = pd.read_csv(os.path.join('train_data', 'targets.txt'), sep=' ', header=None,
                          names=['speaker', 'file', 'x', 'attack', 'label'])
        paths, rng = [path_of(f) for f in sel.file], np.random.default_rng(SEED)
        sel.to_csv(f'{CACHE}/train_full_meta.csv', index=False)
    else:
        paths, rng = sorted(glob.glob('public_test/*.wav')), None
        pd.DataFrame({'idx': [os.path.basename(p) for p in paths]}).to_csv(f'{CACHE}/public_test_idx.csv', index=False)
    t0 = time.time()
    feats = [phase_stats(prepare(p, rng)) for p in paths]
    out = 'train_full' if part == 'train_full' else 'public_test'
    np.save(f'{CACHE}/{out}_feats.npy', np.stack(feats))
    print(f'Готово: {CACHE}/{out}_feats.npy {np.stack(feats).shape} ({(time.time() - t0) / 60:.1f} мин)', flush=True)


if __name__ == '__main__':
    main()
