# Эксперименты для задачи B: сравнение моделей на одинаковых фолдах (5-fold, seed 42)
import sys, warnings
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from sklearn.preprocessing import SplineTransformer, StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
import lightgbm as lgb
from catboost import CatBoostClassifier
warnings.filterwarnings('ignore')
SEED = 42
d = pd.read_csv(sys.argv[1])
y = d.accepted.values
X = d.drop(columns=['customer_id', 'accepted']).copy()
CATS = ['gender', 'region', 'family_status', 'education', 'employment_type', 'smartphone_brand']
for c in ['loan_amount', 'credit_score', 'mobile_app_usage', 'insurance_claims']:
    X[c + '_na'] = X[c].isna().astype(int)
X['loan_amount'] = X['loan_amount'].fillna(0)
X['insurance_claims'] = X['insurance_claims'].fillna(0)
X['mobile_app_usage'] = X['mobile_app_usage'].fillna(0)
X['credit_score'] = X['credit_score'].fillna(X['credit_score'].median())
X[CATS] = X[CATS].fillna('Missing')
for c in ['monthly_income', 'average_monthly_balance', 'smartphone_price', 'city_population', 'loan_amount']:
    X['log_' + c] = np.log1p(X[c])
NUM = [c for c in X.columns if c not in CATS]
skf = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y))

def report(name, oof):
    ts = np.arange(.2, .8, .01); f = [f1_score(y, oof >= t) for t in ts]
    print(f'{name:28s} F1@.5={f1_score(y, oof >= .5):.4f}  best={max(f):.4f} thr={ts[np.argmax(f)]:.2f}', flush=True)
    return oof

def cv(fit_predict):
    oof = np.zeros(len(y))
    for tr, va in skf:
        oof[va] = fit_predict(X.iloc[tr], y[tr], X.iloc[va])
    return oof

def gam(C, knots=6, cols=None):
    cols = cols or [c for c in NUM if not c.startswith('log_')]
    def fp(Xtr, ytr, Xva):
        ct = ColumnTransformer([
            ('spl', make_pipeline(StandardScaler(), SplineTransformer(n_knots=knots, degree=3, knots='quantile')), cols),
            ('oh', OneHotEncoder(handle_unknown='ignore'), CATS)])
        m = make_pipeline(ct, StandardScaler(with_mean=False), LogisticRegression(C=C, max_iter=5000))
        return m.fit(Xtr, ytr).predict_proba(Xva)[:, 1]
    return fp

def lgbm(Xtr, ytr, Xva):
    Xtr = Xtr.copy(); Xva = Xva.copy()
    for c in CATS:
        Xtr[c] = Xtr[c].astype('category'); Xva[c] = pd.Categorical(Xva[c], categories=Xtr[c].cat.categories)
    m = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.03, num_leaves=15, min_child_samples=30,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5, random_state=SEED, verbose=-1)
    return m.fit(Xtr, ytr).predict_proba(Xva)[:, 1]

def cb(Xtr, ytr, Xva):
    m = CatBoostClassifier(iterations=700, learning_rate=0.05, depth=6, l2_leaf_reg=5, random_seed=SEED,
                           cat_features=CATS, verbose=0, thread_count=-1)
    return m.fit(Xtr, ytr).predict_proba(Xva)[:, 1]

res = {}
for C in [0.03, 0.1, 0.3, 1]:
    res[f'gam C={C}'] = report(f'GAM spline C={C}', cv(gam(C)))
res['lgbm'] = report('LightGBM', cv(lgbm))
res['cb'] = report('CatBoost', cv(cb))
best_gam = max((k for k in res if k.startswith('gam')), key=lambda k: max(f1_score(y, res[k] >= t) for t in np.arange(.2, .8, .01)))
report(f'blend {best_gam}+cb', (res[best_gam] + res['cb']) / 2)
report(f'blend {best_gam}+cb+lgbm', (res[best_gam] + res['cb'] + res['lgbm']) / 3)
np.save('oof_exp1.npy', np.vstack([res[k] for k in res]))
