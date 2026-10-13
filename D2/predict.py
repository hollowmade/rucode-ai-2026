"""
Задача D — предсказание по сохранённым весам, без обучения.

    python predict.py hard_test.csv
Результат: submission_seed_42.csv (customer_id, protection_score), значения в [0, 100].
"""
import json
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

from train import SEED, load_members, prep, weight_path


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else 'hard_test.csv'
    te = pd.read_csv(path)
    meta = json.load(open('weights/meta.json', encoding='utf-8'))
    X = prep(te, meta['categories'], meta['credit_median'])[meta['columns']]
    members = load_members()
    variants = []
    for m in members:
        preds = [lgb.Booster(model_file=weight_path(m['name'], j)).predict(X) for j in range(len(m['models']))]
        variants.append(np.clip(np.mean(preds, 0), 0, 100))
    p = np.mean(variants, 0)
    out = f'submission_seed_{SEED}.csv'
    pd.DataFrame({'customer_id': te['customer_id'], 'protection_score': np.round(p, 4)}).to_csv(out, index=False)
    print(f"Готово: {out} ({len(te)} строк, моделей в смеси: {len(variants)}, среднее {p.mean():.2f})")


if __name__ == '__main__':
    main()
