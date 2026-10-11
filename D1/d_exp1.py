# Задача D: сравнение моделей на 5 фолдах, RMSE и баллы Контеста (100 * (1 - RMSE / 7))
import sys, time, warnings
import numpy as np, pandas as pd
from sklearn.model_selection import KFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler
from sklearn.linear_model import RidgeCV
import lightgbm as lgb
from catboost import CatBoostRegressor
warnings.filterwarnings('ignore'); sys.stdout.reconfigure(encoding='utf-8')
SEED = 42
d = pd.read_csv('hard_train.csv'); y = d.protection_score.values
CATS = ['gender', 'region', 'city_type', 'education', 'family_status', 'employment', 'wealth_segment']
def prep(df):
    X = df.drop(columns=['customer_id', 'protection_score'], errors='ignore').copy()
    for c in ['house_value', 'car_value', 'average_claim_cost', 'credit_score', 'smartphone_age', 'days_since_last_login', 'customer_loyalty', 'marketing_response', 'health_index']:
        if c in X:
            X[c + '_na'] = X[c].isna().astype(int); X[c] = X[c].fillna(0 if c != 'credit_score' else X[c].median())
    X[CATS] = X[CATS].astype(str)
    return X
X = prep(d); NUM = [c for c in X.columns if c not in CATS]
folds = list(KFold(5, shuffle=True, random_state=SEED).split(X))
logit = lambda p: np.log(np.clip(p, .1, 99.9) / (100 - np.clip(p, .1, 99.9)))
expit = lambda z: 100 / (1 + np.exp(-z))
def cv(name, fit_pred, tf=None):
    t = time.time(); oof = np.zeros(len(y))
    for tr, va in folds:
        yt = y[tr] if tf is None else logit(y[tr])
        p = fit_pred(X.iloc[tr], yt, X.iloc[va])
        oof[va] = p if tf is None else expit(p)
    oof = np.clip(oof, 0, 100); r = np.sqrt(np.mean((oof - y) ** 2))
    print(f'{name:28s} RMSE {r:.3f}  баллы {100 * (1 - r / 7):5.1f}  ({time.time() - t:.0f} c)', flush=True)
    return oof
def gam(knots):
    def f(Xt, yt, Xv):
        ct = ColumnTransformer([('s', make_pipeline(StandardScaler(), SplineTransformer(n_knots=knots, degree=3, knots='quantile')), NUM),
                                ('o', OneHotEncoder(handle_unknown='ignore'), CATS)])
        return make_pipeline(ct, RidgeCV(alphas=np.logspace(-3, 3, 13))).fit(Xt, yt).predict(Xv)
    return f
def lgbm(Xt, yt, Xv):
    Xt, Xv = Xt.copy(), Xv.copy()
    for c in CATS: Xt[c] = Xt[c].astype('category'); Xv[c] = pd.Categorical(Xv[c], categories=Xt[c].cat.categories)
    return lgb.LGBMRegressor(n_estimators=3000, learning_rate=0.02, num_leaves=15, min_child_samples=20, subsample=0.8, subsample_freq=1,
                             colsample_bytree=0.5, reg_lambda=1, random_state=SEED, verbose=-1).fit(Xt, yt).predict(Xv)
def cb(Xt, yt, Xv):
    return CatBoostRegressor(iterations=1500, learning_rate=0.06, depth=6, random_seed=SEED, cat_features=CATS, verbose=0,
                             allow_writing_files=False, thread_count=-1).fit(Xt, yt).predict(Xv)
res = {}
res['gam4'] = cv('GAM сплайны (4 узла)', gam(4))
res['gam4_logit'] = cv('GAM на логит-шкале', gam(4), tf=True)
res['lgb'] = cv('LightGBM', lgbm)
res['lgb_logit'] = cv('LightGBM на логит-шкале', lgbm, tf=True)
res['cb'] = cv('CatBoost', cb)
res['cb_logit'] = cv('CatBoost на логит-шкале', cb, tf=True)
np.save('oof_exp1.npy', np.vstack(list(res.values())))
best = sorted(res, key=lambda k: np.mean((res[k] - y) ** 2))[:3]
for a in range(len(best)):
    for b in range(a + 1, len(best)):
        r = np.sqrt(np.mean(((res[best[a]] + res[best[b]]) / 2 - y) ** 2)); print(f'смесь {best[a]}+{best[b]}: RMSE {r:.3f} баллы {100 * (1 - r / 7):.1f}')
