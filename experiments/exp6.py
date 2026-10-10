# Новые признаки для GAM: отношения (доступность) и попарные взаимодействия сильных признаков
import sys, os, warnings, itertools
sys.path.insert(0, '../B2'); os.chdir('../B2')
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from train import preprocess, make_gam, CAT_COLS
warnings.filterwarnings('ignore')
train = pd.read_csv('train.csv'); y = train.accepted.values
folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(train, y))

def ratios(X):
    X = X.copy()
    X['price_to_income'] = X.smartphone_price / X.monthly_income
    X['balance_to_income'] = X.average_monthly_balance / X.monthly_income
    X['loan_to_income'] = X.loan_amount / X.monthly_income
    X['tx_per_product'] = X.number_of_card_transactions_month / X.number_of_bank_products
    X['income_per_member'] = X.monthly_income / (1 + X.children)
    return X

def cv(fe, C=0.3, drop=()):
    oof = np.zeros(len(y))
    for tr, va in folds:
        med = train.iloc[tr].credit_score.median()
        Xtr, Xva = fe(preprocess(train.iloc[tr], med)), fe(preprocess(train.iloc[va], med))
        Xtr, Xva = Xtr.drop(columns=list(drop)), Xva.drop(columns=list(drop))
        num = [c for c in Xtr.columns if c not in CAT_COLS]
        g = make_gam(num); g[-1].C = C
        oof[va] = g.fit(Xtr, y[tr]).predict_proba(Xva)[:, 1]
    return f1_score(y, oof >= .5), oof

base, _ = cv(lambda X: X); print(f'GAM база: {base:.4f}', flush=True)
s, _ = cv(ratios); print(f'+ все отношения: {s:.4f}', flush=True)
for r in ['price_to_income', 'balance_to_income', 'loan_to_income', 'tx_per_product', 'income_per_member']:
    s, _ = cv(lambda X, r=r: ratios(X)[list(X.columns) + [r]]); print(f'  + {r}: {s:.4f}', flush=True)
TOP = ['smartphone_price', 'monthly_income', 'credit_score', 'number_of_card_transactions_month',
       'average_monthly_balance', 'smartphone_age_months', 'previous_insurance', 'previous_campaign_response', 'age']
res = []
for a, b in itertools.combinations(TOP, 2):
    def fe(X, a=a, b=b):
        X = X.copy(); X[f'{a}*{b}'] = (X[a] - X[a].mean()) / X[a].std() * (X[b] - X[b].mean()) / X[b].std(); return X
    res.append((cv(fe)[0], f'{a} * {b}'))
for s, n in sorted(res, reverse=True)[:8]: print(f'  взаимодействие {n}: {s:.4f}')
