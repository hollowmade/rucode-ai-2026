"""
Задача B (Сбер) — улучшенная версия Task_B_Sber/train.py.

Что изменилось по сравнению с train.py:
  1. Локальная проверка: 5-фолдовая стратифицированная кросс-валидация.
     F1 считается на данных, которые модель не видела, — без отправки в Контест.
  2. Ранняя остановка по валидации вместо фиксированных 800 итераций
     (на train у старой модели F1 = 1.0, то есть она переобучалась).
  3. Подбор порога вероятности под F1 вместо стандартного 0.5.
  4. Ансамбль: предсказание = среднее по 5 фолдам x нескольким сидам.
  5. Дополнительные признаки: флаги пропусков и их количество.

Запуск (из папки B1, рядом должны лежать train.csv и public_test.csv):
    python train.py             # улучшенная модель + сабмит
    python train.py --baseline  # CV-оценка старой модели из train.py для сравнения
"""
import argparse
import random
import os

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

SEED = 42
SEEDS = [42]            # сиды для ансамбля (можно добавить ещё, напр. [42, 7, 2026])
N_FOLDS = 5

# Фиксируем все генераторы случайных чисел для воспроизводимости
random.seed(SEED)
np.random.seed(SEED)
os.environ["PYTHONHASHSEED"] = str(SEED)

BASE_CAT_COLS = ['gender', 'region', 'family_status', 'education', 'employment_type', 'smartphone_brand']


def preprocess_data(df):
    """Та же логика пропусков, что и в train.py."""
    data = df.copy()
    data.loc[data['has_credit'] == 0, 'loan_amount'] = data.loc[data['has_credit'] == 0, 'loan_amount'].fillna(0)
    data.loc[data['previous_insurance'] == 0, 'insurance_claims'] = data.loc[data['previous_insurance'] == 0, 'insurance_claims'].fillna(0)
    data['mobile_app_usage'] = data['mobile_app_usage'].fillna(0)
    data[BASE_CAT_COLS] = data[BASE_CAT_COLS].fillna('Missing')
    return data


def add_features(data, num_cols_with_nan):
    """Флаги пропусков: сам факт, что клиент не указал данные, часто информативен."""
    data = data.copy()
    data['n_missing'] = data[num_cols_with_nan].isna().sum(axis=1) if num_cols_with_nan else 0
    for col in num_cols_with_nan:
        data[f'{col}_isnull'] = data[col].isna().astype(int)
    return data


def get_cat_cols(df):
    cat_cols = [c for c in df.columns if df[c].dtype == object or str(df[c].dtype) in ('string', 'str', 'category')]
    return sorted(set(cat_cols) | set(BASE_CAT_COLS), key=list(df.columns).index)


def best_threshold(y_true, proba):
    thresholds = np.arange(0.20, 0.80, 0.01)
    scores = [f1_score(y_true, (proba >= t).astype(int)) for t in thresholds]
    i = int(np.argmax(scores))
    return float(thresholds[i]), float(scores[i])


def run_baseline_cv(X, y, cat_cols):
    """Старая модель (800 итераций, порог 0.5), оценённая честно на CV."""
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    oof = np.zeros(len(X))
    for fold, (tr, va) in enumerate(skf.split(X, y), 1):
        model = CatBoostClassifier(iterations=800, learning_rate=0.05, random_seed=SEED,
                                   cat_features=cat_cols, eval_metric='F1', verbose=0)
        model.fit(X.iloc[tr], y.iloc[tr])
        oof[va] = model.predict_proba(X.iloc[va])[:, 1]
        print(f"  фолд {fold}: F1 = {f1_score(y.iloc[va], (oof[va] >= 0.5).astype(int)):.4f}")
    pred = (oof >= 0.5).astype(int)
    print(f"\nBASELINE (train.py) на CV:  F1 = {f1_score(y, pred):.4f}   accuracy = {accuracy_score(y, pred):.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--baseline', action='store_true', help='оценить старую модель на CV и выйти')
    args = parser.parse_args()

    if not os.path.exists('train.csv') or not os.path.exists('public_test.csv'):
        print("ОШИБКА: train.csv и public_test.csv не найдены! Положи их в папку Task_B_Sber.")
        return

    train = pd.read_csv('train.csv')
    test = pd.read_csv('public_test.csv')

    X = preprocess_data(train.drop(['customer_id', 'accepted'], axis=1))
    y = train['accepted'].astype(int)
    X_test = preprocess_data(test.drop(['customer_id'], axis=1))

    cat_cols = get_cat_cols(X)
    X[cat_cols] = X[cat_cols].fillna('Missing').astype(str)
    X_test[cat_cols] = X_test[cat_cols].fillna('Missing').astype(str)

    print(f"train: {X.shape}, test: {X_test.shape}, доля класса 1: {y.mean():.3f}")

    if args.baseline:
        run_baseline_cv(X, y, cat_cols)
        return

    num_cols_with_nan = [c for c in X.columns if c not in cat_cols and X[c].isna().any()]
    X = add_features(X, num_cols_with_nan)
    X_test = add_features(X_test, num_cols_with_nan)

    oof = np.zeros(len(X))
    test_proba = np.zeros(len(X_test))
    n_models = 0

    for seed in SEEDS:
        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
        oof_seed = np.zeros(len(X))
        for fold, (tr, va) in enumerate(skf.split(X, y), 1):
            model = CatBoostClassifier(
                iterations=3000,
                learning_rate=0.05,
                depth=6,
                l2_leaf_reg=5,
                random_seed=seed,
                cat_features=cat_cols,
                eval_metric='Logloss',
                early_stopping_rounds=100,
                use_best_model=True,
                verbose=0,
            )
            model.fit(X.iloc[tr], y.iloc[tr], eval_set=(X.iloc[va], y.iloc[va]))
            oof_seed[va] = model.predict_proba(X.iloc[va])[:, 1]
            test_proba += model.predict_proba(X_test)[:, 1]
            n_models += 1
            print(f"  сид {seed}, фолд {fold}: итераций {model.get_best_iteration()}, "
                  f"F1@0.5 = {f1_score(y.iloc[va], (oof_seed[va] >= 0.5).astype(int)):.4f}")
        oof += oof_seed / len(SEEDS)

    test_proba /= n_models

    pred05 = (oof >= 0.5).astype(int)
    thr, f1_thr = best_threshold(y, oof)
    print(f"\nНОВАЯ МОДЕЛЬ на CV:  F1@0.5 = {f1_score(y, pred05):.4f}   accuracy = {accuracy_score(y, pred05):.4f}")
    print(f"                     лучший порог = {thr:.2f}  ->  F1 = {f1_thr:.4f}")

    importances = pd.Series(model.get_feature_importance(), index=X.columns).sort_values(ascending=False)
    print("\nТоп-10 признаков:\n" + importances.head(10).round(2).to_string())

    sub = pd.DataFrame({'customer_id': test['customer_id'], 'accepted': (test_proba >= thr).astype(int)})
    filename = f'submission_seed_{SEEDS[0]}.csv'
    sub.to_csv(filename, index=False)
    print(f"\nГотово: {filename} (доля 1 в предсказаниях: {sub['accepted'].mean():.3f}). Загружай в Яндекс Контест.")


if __name__ == '__main__':
    main()
