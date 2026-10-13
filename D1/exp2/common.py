# Общие функции для экспериментов D (сессия 2): данные, CV, сохранение проб
import os, sys
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import KFold
sys.stdout.reconfigure(encoding='utf-8')
D1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, D1)
from train import prep, CATS  # тот же препроцессинг, что в финале

tr = pd.read_csv(os.path.join(D1, 'hard_train.csv')); te = pd.read_csv(os.path.join(D1, 'hard_test.csv'))
y = tr.protection_score.values
credit_median = float(tr.credit_score.median())
X = prep(tr, credit_median=credit_median)
cats = {c: list(X[c].cat.categories) for c in CATS}
Xte = prep(te, cats, credit_median)[list(X.columns)]
folds = list(KFold(5, shuffle=True, random_state=42).split(X))
logit = lambda p: np.log(np.clip(p, .1, 99.9) / (100 - np.clip(p, .1, 99.9)))
expit = lambda z: 100 / (1 + np.exp(-z))

def lgbp(mcs=100, n=1000, lr=0.01, seed=42, **kw):
    p = dict(n_estimators=n, learning_rate=lr, num_leaves=15, min_child_samples=mcs, subsample=0.8, subsample_freq=1,
             colsample_bytree=0.5, reg_lambda=1, random_state=seed, verbose=-1); p.update(kw); return p

def fit_pred(params, Xa, ya, Xb, w=None):
    return lgb.LGBMRegressor(**params).fit(Xa, ya, sample_weight=w).predict(Xb)

def cv(fn):
    """fn(Xa, ya, Xb) -> pred; возвращает OOF"""
    oof = np.zeros(len(y))
    for a, b in folds: oof[b] = fn(X.iloc[a], y[a], X.iloc[b])
    return oof

rmse = lambda p, t=y: float(np.sqrt(np.mean((p - t) ** 2)))

def save(name, p):
    p = np.clip(p, 0, 100); d = os.path.join(D1, 'probe', name); os.makedirs(d, exist_ok=True)
    pd.DataFrame({'customer_id': te.customer_id, 'protection_score': np.round(p, 4)}).to_csv(os.path.join(d, 'submission_seed_42.csv'), index=False)
    return p

def probe(name): return pd.read_csv(os.path.join(D1, 'probe', name, 'submission_seed_42.csv')).protection_score.values
