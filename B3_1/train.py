"""
Задача B (Сбер) — финальная модель: ансамбль GAM + CatBoost с очисткой шума в разметке.

Модель:
  - GAM: логистическая регрессия на сплайнах (степень 2, 3 узла) по каждому числовому
    признаку + one-hot по категориальным. Данные почти аддитивные: каждый признак
    влияет на вероятность покупки гладкой (не всегда монотонной) кривой, например
    возраст — пик в середине. GAM ловит это лучше бустинга при 6000 строках.
  - CatBoost: добирает взаимодействия признаков, которых нет в GAM.
  - Итог: 0.7 * P(GAM) + 0.3 * P(CatBoost), порог 0.5.
  - Очистка шума: перед обучением GAM делает out-of-fold прогноз по train, и строки,
    где он уверенно (|p - y| >= 0.8) не согласен с меткой, выкидываются (~35 из 6000).
    Это, скорее всего, шум генератора данных: он размывает границу классов.
    CV F1: 0.9611 -> 0.9636 (и +0.0025..0.0033 на двух других разбиениях).

Запуск (рядом должен лежать train.csv):
    python train.py        # обучение на всём train, веса сохраняются в weights/
    python train.py --cv   # дополнительно 5-фолдовая проверка F1 перед обучением
Предсказание делает predict.py по сохранённым весам.
"""
import argparse
import os
import random

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

SEED = 42

# Фиксируем все генераторы случайных чисел для воспроизводимости
random.seed(SEED)
np.random.seed(SEED)
os.environ["PYTHONHASHSEED"] = str(SEED)

CAT_COLS = ['gender', 'region', 'family_status', 'education', 'employment_type', 'smartphone_brand']
NAN_COLS = ['loan_amount', 'credit_score', 'mobile_app_usage', 'insurance_claims']
GAM_WEIGHT = 0.5
THRESHOLD = 0.5
NOISE_CUTOFF = 0.8   # |p_oof - y| >= NOISE_CUTOFF -> строка считается шумом
WEIGHTS_DIR = 'weights'


def preprocess(df, credit_median):
    """Пропуски -> флаги + осмысленные заполнения. Используется и в predict.py."""
    X = df.drop(columns=['customer_id', 'accepted'], errors='ignore').copy()
    for c in NAN_COLS:
        X[c + '_na'] = X[c].isna().astype(int)
    X['loan_amount'] = X['loan_amount'].fillna(0)            # нет кредита -> сумма 0
    X['insurance_claims'] = X['insurance_claims'].fillna(0)  # не было страховки -> 0 обращений
    X['mobile_app_usage'] = X['mobile_app_usage'].fillna(0)  # приложение не привязано -> 0 сессий
    X['credit_score'] = X['credit_score'].fillna(credit_median)
    X[CAT_COLS] = X[CAT_COLS].fillna('Missing').astype(str)
    
    # --- НОВЫЕ СУПЕР-ФИЧИ ---
    X['income_per_family_member'] = X['monthly_income'] / (X['children'] + 1)
    X['loan_to_income'] = X['loan_amount'] / (X['monthly_income'] + 1)
    X['financial_activity'] = X['number_of_bank_products'] + X['has_credit']
    X['age_to_income'] = X['monthly_income'] / (X['age'] + 1)
    
    return X


def make_gam(num_cols):
    ct = ColumnTransformer([
        ('spline', make_pipeline(StandardScaler(),
                                 SplineTransformer(n_knots=3, degree=2, knots='quantile')), num_cols),
        ('onehot', OneHotEncoder(handle_unknown='ignore'), CAT_COLS),
    ])
    return make_pipeline(ct, StandardScaler(with_mean=False),
                         LogisticRegression(C=0.3, max_iter=5000))


def make_catboost():
    return CatBoostClassifier(iterations=1200, learning_rate=0.03, depth=7, l2_leaf_reg=3,
                              random_seed=SEED, cat_features=CAT_COLS, verbose=0,
                              allow_writing_files=False)


def drop_noisy(X, y, num_cols):
    """Убирает строки, где out-of-fold GAM уверенно не согласен с меткой."""
    p_oof = cross_val_predict(make_gam(num_cols), X, y, cv=5, method='predict_proba')[:, 1]
    keep = np.abs(p_oof - y) < NOISE_CUTOFF
    return X[keep], y[keep]


def fit_ensemble(X, y):
    num_cols = [c for c in X.columns if c not in CAT_COLS]
    n_before = len(y)
    X, y = drop_noisy(X, y, num_cols)
    print(f"  очистка шума: убрано {n_before - len(y)} строк из {n_before}", flush=True)
    gam = make_gam(num_cols).fit(X, y)
    cb = make_catboost().fit(X, y)
    return gam, cb


def predict_proba(gam, cb, X):
    return GAM_WEIGHT * gam.predict_proba(X)[:, 1] + (1 - GAM_WEIGHT) * cb.predict_proba(X)[:, 1]


def run_cv(train, y):
    oof = np.zeros(len(y))
    for fold, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(train, y), 1):
        median = train.iloc[tr]['credit_score'].median()
        X_tr, X_va = preprocess(train.iloc[tr], median), preprocess(train.iloc[va], median)
        gam, cb = fit_ensemble(X_tr, y[tr])
        oof[va] = predict_proba(gam, cb, X_va)
        print(f"  фолд {fold}: F1 = {f1_score(y[va], oof[va] >= THRESHOLD):.4f}", flush=True)
    print(f"CV F1 = {f1_score(y, oof >= THRESHOLD):.4f}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cv', action='store_true', help='сначала оценить модель 5-фолдовой кросс-валидацией')
    args = parser.parse_args()

    train = pd.read_csv('train.csv')
    y = train['accepted'].astype(int).values

    if args.cv:
        run_cv(train, y)

    credit_median = train['credit_score'].median()
    X = preprocess(train, credit_median)
    gam, cb = fit_ensemble(X, y)

    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    joblib.dump({'gam': gam, 'credit_median': credit_median, 'columns': list(X.columns)},
                os.path.join(WEIGHTS_DIR, 'gam.joblib'))
    cb.save_model(os.path.join(WEIGHTS_DIR, 'catboost.cbm'))
    print(f"Модель обучена, веса сохранены в {WEIGHTS_DIR}/. Теперь: python predict.py public_test.csv")


if __name__ == '__main__':
    main()
