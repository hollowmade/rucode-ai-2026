"""
Задача C (MTS) — предсказание по сохранённым весам, без обучения.

    python predict.py public_test     # папка с .wav
    python predict.py private_test
Результат: submission_seed_42.csv (idx, score), score — уверенность, что запись поддельная.
"""
import glob
import os
import sys

import joblib
import pandas as pd

import train
from train import SEED, features, load_xlsr


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else 'public_test'
    paths = sorted(glob.glob(os.path.join(folder, '*.wav')))
    saved = joblib.load('weights/lr.joblib')
    train.LAYERS = saved['layers']
    s = saved['clf'].predict_proba(features(load_xlsr(), paths))[:, 1]
    out = f'submission_seed_{SEED}.csv'
    pd.DataFrame({'idx': [os.path.basename(p) for p in paths], 'score': s}).to_csv(out, index=False)
    print(f"Готово: {out} ({len(paths)} записей, доля score > 0.5: {(s > 0.5).mean():.3f})")


if __name__ == '__main__':
    main()
