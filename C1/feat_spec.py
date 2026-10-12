"""
Спектральные признаки для задачи C (без нейросетей): линейный лог-спектр STFT (n_fft=512,
257 полос до 8 кГц, окно 25 мс, шаг 10 мс). Для каждой полосы по времени: среднее, std,
перцентили 10/50/90 и std первой разности (как быстро меняется спектр).
Обрезка тишины и кропы — как в train.py; подвыборка train — как у XLS-R.

    python feat_spec.py test  [v2]
    python feat_spec.py train [v2]
    python feat_spec.py train_full [v2]   # весь train (25 380)
v2: n_fft=1024 (513 полос), перцентили 5/25/50/75/95, асимметрия, эксцесс, std первой разности.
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
CACHE = 'cache_spec'
WINDOW = torch.hann_window(400).to(DEVICE)


def spec_stats(x):
    X = torch.stft(torch.tensor(x).to(DEVICE), n_fft=512, hop_length=160, win_length=400, window=WINDOW, return_complex=True)
    S = torch.log(X.abs() ** 2 + 1e-10)                      # [257, T]
    q = torch.quantile(S, torch.tensor([0.1, 0.5, 0.9], device=DEVICE), dim=1)
    d = S[:, 1:] - S[:, :-1]
    return torch.cat([S.mean(1), S.std(1), q.reshape(-1), d.std(1)]).cpu().numpy().astype(np.float32)


def spec_stats_v2(x):
    win = torch.hann_window(1024).to(DEVICE)
    X = torch.stft(torch.tensor(x).to(DEVICE), n_fft=1024, hop_length=160, win_length=1024, window=win, return_complex=True)
    S = torch.log(X.abs() ** 2 + 1e-10)                      # [513, T]
    q = torch.quantile(S, torch.tensor([0.05, 0.25, 0.5, 0.75, 0.95], device=DEVICE), dim=1)
    mu, sd = S.mean(1, keepdim=True), S.std(1, keepdim=True) + 1e-6
    z = (S - mu) / sd
    d = S[:, 1:] - S[:, :-1]
    return torch.cat([mu[:, 0], sd[:, 0], q.reshape(-1), (z ** 3).mean(1), (z ** 4).mean(1), d.std(1)]).cpu().numpy().astype(np.float32)


def main():
    part = sys.argv[1]
    v2 = len(sys.argv) > 2 and sys.argv[2] == 'v2'
    fn = spec_stats_v2 if v2 else spec_stats
    cache = CACHE + ('_v2' if v2 else '')
    os.makedirs(cache, exist_ok=True)
    if part == 'train_full':
        sel = pd.read_csv(os.path.join('train_data', 'targets.txt'), sep=' ', header=None,
                          names=['speaker', 'file', 'x', 'attack', 'label'])
        paths, rng = [path_of(f) for f in sel.file], np.random.default_rng(SEED)
        sel.to_csv(f'{cache}/train_full_meta.csv', index=False)
    elif part == 'train':
        sel = pd.read_csv('cache_cnn/train_meta.csv')
        paths, rng = [path_of(f) for f in sel.file], np.random.default_rng(SEED)
        sel.to_csv(f'{cache}/train_meta.csv', index=False)
    else:
        paths, rng = sorted(glob.glob('public_test/*.wav')), None
        pd.DataFrame({'idx': [os.path.basename(p) for p in paths]}).to_csv(f'{cache}/public_test_idx.csv', index=False)
    t0 = time.time()
    feats = [fn(prepare(p, rng)) for p in paths]
    out = part if part.startswith('train') else 'public_test'
    np.save(f'{cache}/{out}_feats.npy', np.stack(feats))
    print(f'Готово: {cache}/{out}_feats.npy {np.stack(feats).shape} ({(time.time() - t0) / 60:.1f} мин)', flush=True)


if __name__ == '__main__':
    main()
