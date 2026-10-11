"""
Извлекает и кэширует признаки WavLM.

    python extract.py train   # подвыборка train -> cache/train_feats.npy, cache/train_meta.csv
    python extract.py test public_test   # все .wav из папки -> cache/<имя>_feats.npy

Подвыборка train: все 2580 настоящих записей + по 700 записей каждой из 6 атак (A01–A06),
итого 6780 — чтобы уложиться по времени на CPU. Выбор фиксирован сидом.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

from features import embed_files

SEED = 42
TRAIN_DIR = 'train_data'
PER_ATTACK = 700


def main():
    # необязательные ключи: --cache DIR (папка кэша), --per-attack N (0 = все записи)
    args = sys.argv[1:]
    cache = args[args.index('--cache') + 1] if '--cache' in args else 'cache'
    per_attack = int(args[args.index('--per-attack') + 1]) if '--per-attack' in args else PER_ATTACK
    os.makedirs(cache, exist_ok=True)
    if sys.argv[1] == 'train':
        meta = pd.read_csv(os.path.join(TRAIN_DIR, 'targets.txt'), sep=' ', header=None,
                           names=['speaker', 'file', 'x', 'attack', 'label'])
        rng = np.random.default_rng(SEED)
        parts = [meta[meta.label == 'bonafide']]
        for a in sorted(meta.attack[meta.attack != '-'].unique()):
            sub = meta[meta.attack == a]
            parts.append(sub if per_attack == 0 else sub.iloc[rng.choice(len(sub), per_attack, replace=False)])
        sel = pd.concat(parts).reset_index(drop=True)
        print(f"train: {len(sel)} записей ({(sel.label == 'bonafide').sum()} настоящих)", flush=True)
        paths = [os.path.join(TRAIN_DIR, 'flac', f + '.flac') for f in sel.file]
        np.save(f'{cache}/train_feats.npy', embed_files(paths, crop_seed=SEED))
        sel.to_csv(f'{cache}/train_meta.csv', index=False)
    else:
        name = sys.argv[2]
        paths = sorted(glob.glob(os.path.join(name, '*.wav')))
        print(f"{name}: {len(paths)} записей", flush=True)
        np.save(f'{cache}/{name}_feats.npy', embed_files(paths))
        pd.DataFrame({'idx': [os.path.basename(p) for p in paths]}).to_csv(f'{cache}/{name}_idx.csv', index=False)
    print("Готово", flush=True)


if __name__ == '__main__':
    main()
