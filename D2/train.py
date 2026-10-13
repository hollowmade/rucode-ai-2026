"""
Задача D (Сбер, «Клиент под защитой») — регрессия protection_score, метрика RMSE.

Главное наблюдение: в hard_train.csv к целевой переменной добавлен сильный шум
(остатки любых моделей ~ нормальные со стд около 10.5), а в тесте ответы чистые. Значит, задача —
как можно точнее оценить СРЕДНЕЕ E[y | x], не подстраиваясь под шум.

Модель: смесь 189 вариантов LightGBM (197 моделей) с регуляризацией против шума — маленький шаг
(0.01), крупные листья, ограниченное число деревьев (1000–1600). Варианты отличаются настройками
(min_child_samples, num_leaves, colsample, subsample, lambda, min_split_gain, max_bin) и сидом;
полный список — configs.json. Каждый вариант даёт предсказание (среднее по своим сидам, обрезка
в [0, 100]), итог — простое среднее по вариантам. Усреднение многих разных недоученных моделей
гасит их случайные ошибки: 5 вариантов — 82.26, 13 — 83.37, 189 — 84.54 на публичном тесте.

Обучение только на hard_train.csv; тестовые данные не используются.

Запуск (рядом hard_train.csv):
    python train.py       # -> weights/*.txt + weights/meta.json, около 12 минут на CPU
Предсказание — predict.py.
"""
import json
import os
import random

import lightgbm as lgb
import numpy as np
import pandas as pd

SEED = 42
random.seed(SEED); np.random.seed(SEED); os.environ["PYTHONHASHSEED"] = str(SEED)

CATS = ['gender', 'region', 'city_type', 'education', 'family_status', 'employment', 'wealth_segment']
NAN_COLS = ['house_value', 'car_value', 'average_claim_cost', 'credit_score', 'smartphone_age',
            'days_since_last_login', 'customer_loyalty', 'marketing_response', 'health_index']


def prep(df, categories=None, credit_median=None):
    """Пропуски -> флаг + заполнение; категории -> pandas category с фиксированным словарём."""
    X = df.drop(columns=['customer_id', 'protection_score'], errors='ignore').copy()
    for c in NAN_COLS:
        if c in X:
            X[c + '_na'] = X[c].isna().astype(int)
            X[c] = X[c].fillna(credit_median if c == 'credit_score' else 0)
    for c in CATS:
        X[c] = pd.Categorical(X[c].astype(str), categories=categories[c] if categories else None)
    return X


def load_members():
    return json.load(open('configs.json', encoding='utf-8'))


def weight_path(name, j):
    return f'weights/{name}_{j}.txt'


def main():
    d = pd.read_csv('hard_train.csv')
    credit_median = float(d['credit_score'].median())
    X = prep(d, credit_median=credit_median)
    y = d['protection_score'].values
    categories = {c: list(X[c].cat.categories) for c in CATS}
    os.makedirs('weights', exist_ok=True)
    members = load_members()
    for i, m in enumerate(members):
        for j, p in enumerate(m['models']):
            lgb.LGBMRegressor(**p).fit(X, y).booster_.save_model(weight_path(m['name'], j))
        print(f"\r{i + 1}/{len(members)} {m['name']}", end='', flush=True)
    json.dump({'categories': categories, 'credit_median': credit_median, 'columns': list(X.columns)},
              open('weights/meta.json', 'w', encoding='utf-8'), ensure_ascii=False)
    print("\nГотово: weights/. Теперь: python predict.py hard_test.csv")


if __name__ == '__main__':
    main()
