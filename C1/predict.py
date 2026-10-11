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
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from train import SEED, features, load_xlsr


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else 'public_test'
    paths = sorted(glob.glob(os.path.join(folder, '*.wav')))
    clfs = joblib.load('weights/lr3.joblib')['clfs']
    F = features(load_xlsr(), paths)
    # среднее рангов трёх моделей: для ROC-AUC важен только порядок записей
    s = np.mean([rankdata(clf.predict_proba(F[k])[:, 1]) / len(paths) for k, clf in clfs.items()], 0)
    out = f'submission_seed_{SEED}.csv'
    pd.DataFrame({'idx': [os.path.basename(p) for p in paths], 'score': s}).to_csv(out, index=False)
    print(f"Готово: {out} ({len(paths)} записей, доля score > 0.5: {(s > 0.5).mean():.3f})")


if __name__ == '__main__':
    main()
