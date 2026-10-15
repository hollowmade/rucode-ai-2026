"""
Задача B (Сбер) — предсказание по сохранённым весам, без обучения.

    python predict.py public_test.csv
    python predict.py private_test.csv
Результат: submission_seed_42.csv (customer_id, accepted).
"""
import os
import sys

import joblib
import pandas as pd

from train import GAM, SEED, THRESHOLD, WEIGHTS_DIR, preprocess  # noqa: F401 (GAM нужен для загрузки весов)


def main():
    test_path = sys.argv[1] if len(sys.argv) > 1 else 'public_test.csv'
    test = pd.read_csv(test_path)
    saved = joblib.load(os.path.join(WEIGHTS_DIR, 'gam.joblib'))
    proba = saved['model'].predict_proba(preprocess(test, saved['credit_median']))
    filename = f'submission_seed_{SEED}.csv'
    pd.DataFrame({'customer_id': test['customer_id'], 'accepted': (proba >= THRESHOLD).astype(int)}).to_csv(filename, index=False)
    print(f"Готово: {filename} ({len(test)} строк, доля 1: {(proba >= THRESHOLD).mean():.3f})")


if __name__ == '__main__':
    main()
