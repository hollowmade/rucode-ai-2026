"""
Задача B (Сбер) — предсказание по сохранённым весам, без обучения.

Запуск (сначала один раз python train.py):
    python predict.py public_test.csv
    python predict.py private_test.csv
Результат: submission_seed_42.csv (customer_id, accepted).
"""
import os
import sys

import joblib
import pandas as pd
from catboost import CatBoostClassifier

from train import SEED, THRESHOLD, WEIGHTS_DIR, predict_proba, preprocess


def main():
    test_path = sys.argv[1] if len(sys.argv) > 1 else 'public_test.csv'
    test = pd.read_csv(test_path)

    saved = joblib.load(os.path.join(WEIGHTS_DIR, 'gam.joblib'))
    cb = CatBoostClassifier()
    cb.load_model(os.path.join(WEIGHTS_DIR, 'catboost.cbm'))

    X = preprocess(test, saved['credit_median'])[saved['columns']]
    proba = predict_proba(saved['gam'], cb, X)

    filename = f'submission_seed_{SEED}.csv'
    pd.DataFrame({'customer_id': test['customer_id'], 'accepted': (proba >= THRESHOLD).astype(int)}) \
        .to_csv(filename, index=False)
    print(f"Готово: {filename} ({len(test)} строк, доля 1: {(proba >= THRESHOLD).mean():.3f})")


if __name__ == '__main__':
    main()
