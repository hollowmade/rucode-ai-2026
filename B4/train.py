"""
Задача B (Сбер) — финальная модель: GAM с подобранной формой каждого признака, попарными
взаимодействиями и очисткой шума в разметке. Одна логистическая регрессия, ~100 коэффициентов.

Что выяснили (подробности — README):
  - данные устроены как P(покупка) = sigmoid(сумма вкладов признаков + несколько произведений);
    там, где модель уверена (p < 0.02 или > 0.98), метки почти идеально чистые, все ошибки — в
    «середине», поэтому выигрыш даёт точная форма вкладов, а не более гибкая модель;
  - форма каждого числового признака выбрана жадно по log-loss на CV из {выбросить, прямая,
    логарифм, парабола, сплайн с 3 узлами} (FORMS); 5 признаков оказались лишними;
  - 8 попарных произведений стандартизированных признаков (PAIRS), отобраны жадно так же;
  - очистка шума: out-of-fold прогноз этой же модели по train, строки с |p - y| >= 0.8
    выкидываются (~34 из 6000), затем модель обучается заново.
  CV F1 (3 разбиения × 5 фолдов): прошлый финал B3_1 0.961–0.964 -> 0.9673. Публичный тест 97.13.

Запуск (рядом train.csv):
    python train.py        # -> weights/gam.joblib
Предсказание — predict.py.
"""
import os
import random

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

SEED = 42
random.seed(SEED); np.random.seed(SEED); os.environ["PYTHONHASHSEED"] = str(SEED)

CAT_COLS = ['gender', 'region', 'family_status', 'education', 'employment_type', 'smartphone_brand']
NAN_COLS = ['loan_amount', 'credit_score', 'mobile_app_usage', 'insurance_claims']
# форма вклада каждого числового признака в логит
FORMS = {'age': 'spline', 'city_population': 'drop', 'children': 'quad', 'monthly_income': 'spline',
         'owns_car': 'spline', 'owns_house': 'drop', 'years_with_bank': 'log', 'number_of_bank_products': 'lin',
         'average_monthly_balance': 'drop', 'has_credit': 'lin', 'loan_amount': 'log', 'credit_score': 'lin',
         'number_of_card_transactions_month': 'drop', 'online_payments_share': 'spline', 'mobile_app_usage': 'quad',
         'smartphone_price': 'spline', 'smartphone_age_months': 'quad', 'marketing_contacts_last_year': 'quad',
         'previous_campaign_response': 'log', 'previous_insurance': 'spline', 'insurance_claims': 'lin',
         'loan_amount_na': 'spline', 'credit_score_na': 'spline', 'mobile_app_usage_na': 'spline', 'insurance_claims_na': 'drop'}
# попарные взаимодействия (произведение стандартизированных признаков)
PAIRS = [('online_payments_share', 'previous_campaign_response'), ('smartphone_price', 'smartphone_age_months'),
         ('smartphone_price', 'previous_insurance'), ('number_of_bank_products', 'owns_car'),
         ('age', 'previous_campaign_response'), ('mobile_app_usage', 'previous_campaign_response'),
         ('monthly_income', 'marketing_contacts_last_year'), ('mobile_app_usage', 'smartphone_price')]
C = 3.0
THRESHOLD = 0.5
NOISE_CUTOFF = 0.8
WEIGHTS_DIR = 'weights'


def preprocess(df, credit_median):
    """Пропуски -> флаги + осмысленные заполнения."""
    X = df.drop(columns=['customer_id', 'accepted'], errors='ignore').copy()
    for c in NAN_COLS:
        X[c + '_na'] = X[c].isna().astype(int)
    X['loan_amount'] = X['loan_amount'].fillna(0)            # нет кредита -> сумма 0
    X['insurance_claims'] = X['insurance_claims'].fillna(0)  # не было страховки -> 0 обращений
    X['mobile_app_usage'] = X['mobile_app_usage'].fillna(0)  # приложение не привязано -> 0 сессий
    X['credit_score'] = X['credit_score'].fillna(credit_median)
    X[CAT_COLS] = X[CAT_COLS].fillna('Missing').astype(str)
    return X


class GAM:
    """Логистическая регрессия на признаках заданной формы + one-hot категорий + произведения пар."""

    def fit(self, X, y):
        self.stats, self.splines = {}, {}
        for c, form in FORMS.items():
            if form == 'drop':
                continue
            x = self._raw(X[c], form)
            self.stats[c] = (x.mean(), x.std() + 1e-9)
            if form == 'spline':
                z = (x - self.stats[c][0]) / self.stats[c][1]
                self.splines[c] = SplineTransformer(n_knots=3, degree=2, knots='quantile').fit(z[:, None])
        self.pair_stats = {c: (X[c].mean(), X[c].std() + 1e-9) for p in PAIRS for c in p}
        self.onehot = OneHotEncoder(handle_unknown='ignore', sparse_output=False).fit(X[CAT_COLS])
        A = self._design(X)
        self.scaler = StandardScaler().fit(A)
        self.lr = LogisticRegression(C=C, max_iter=5000).fit(self.scaler.transform(A), y)
        return self

    def predict_proba(self, X):
        return self.lr.predict_proba(self.scaler.transform(self._design(X)))[:, 1]

    @staticmethod
    def _raw(col, form):
        x = col.values.astype(float)
        return np.log1p(np.maximum(x, 0)) if form == 'log' else x

    def _design(self, X):
        parts = []
        for c, form in FORMS.items():
            if form == 'drop':
                continue
            mu, sd = self.stats[c]
            z = (self._raw(X[c], form) - mu) / sd
            if form in ('lin', 'log'):
                parts.append(z[:, None])
            elif form == 'quad':
                parts.append(np.c_[z, z ** 2])
            else:
                parts.append(self.splines[c].transform(z[:, None]))
        parts.append(self.onehot.transform(X[CAT_COLS]))
        for c1, c2 in PAIRS:
            (m1, s1), (m2, s2) = self.pair_stats[c1], self.pair_stats[c2]
            parts.append((((X[c1].values - m1) / s1) * ((X[c2].values - m2) / s2))[:, None])
        return np.hstack(parts)


def drop_noisy(X, y):
    """Убирает строки, где out-of-fold прогноз модели уверенно (|p - y| >= 0.8) не согласен с меткой."""
    p = np.zeros(len(y))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y):
        p[b] = GAM().fit(X.iloc[a], y[a]).predict_proba(X.iloc[b])
    keep = np.abs(p - y) < NOISE_CUTOFF
    return X[keep], y[keep]


def main():
    train = pd.read_csv('train.csv')
    y = train['accepted'].astype(int).values
    credit_median = train['credit_score'].median()
    X = preprocess(train, credit_median)
    Xc, yc = drop_noisy(X, y)
    print(f"Очистка шума: убрано {len(y) - len(yc)} строк из {len(y)}", flush=True)
    model = GAM().fit(Xc, yc)
    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    joblib.dump({'model': model, 'credit_median': credit_median}, os.path.join(WEIGHTS_DIR, 'gam.joblib'))
    print(f"Готово: {WEIGHTS_DIR}/gam.joblib ({model.lr.coef_.size + 1} коэффициентов). "
          f"Теперь: python predict.py public_test.csv")


if __name__ == '__main__':
    main()
