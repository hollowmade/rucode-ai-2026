"""
Задача C (MTS) — предсказание по сохранённым весам, без обучения.

    python predict.py public_test     # папка с .wav
    python predict.py private_test
Результат: submission_seed_42.csv (idx, score), score — уверенность, что запись поддельная
(взвешенное среднее рангов трёх моделей: для ROC-AUC важен только порядок записей).
"""
import glob
import os
import sys

import joblib
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from train import SEED, feat_L0_cnn, feat_L1, load_xlsr, prepare, run


def order_key(path):
    stem = os.path.splitext(os.path.basename(path))[0]
    return (0, int(stem), '') if stem.isdigit() else (1, 0, stem)


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else 'public_test'
    paths = sorted(glob.glob(os.path.join(folder, '*.wav')), key=order_key)
    saved = joblib.load('weights/lr3.joblib')
    model = load_xlsr()
    F = {'L1': [], 'L0': [], 'cnn': []}
    for p in paths:
        out = run(model, prepare(p))
        F['L1'].append(feat_L1(out, 25))
        a, b = feat_L0_cnn(out)
        F['L0'].append(a); F['cnn'].append(b)
    names = ['L1', 'L0', 'cnn']
    probs = [saved['clfs'][k].predict_proba(np.stack(F[k]).astype(np.float32))[:, 1] for k in names]
    R = np.array([rankdata(pr) / len(paths) for pr in probs])
    w = np.array([saved['weights'][k] for k in names])
    s = (R * w[:, None]).sum(0) / w.sum()
    out = f'submission_seed_{SEED}.csv'
    pd.DataFrame({'idx': [os.path.basename(p) for p in paths], 'score': s}).to_csv(out, index=False)
    print(f"Готово: {out} ({len(paths)} записей)")


if __name__ == '__main__':
    main()
