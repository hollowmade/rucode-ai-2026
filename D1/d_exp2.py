# Гипотеза: score = 100 * (1 - prod(остаточных рисков)) -> log(100 - score) аддитивен
import sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore'); sys.stdout.reconfigure(encoding='utf-8')
exec(open('d_exp1.py', encoding='utf-8').read().split('res = {}')[0])
def cvt(name, f, fwd, inv):
    oof = np.zeros(len(y))
    for tr, va in folds:
        oof[va] = inv(f(X.iloc[tr], fwd(y[tr]), X.iloc[va]))
    oof = np.clip(oof, 0, 100); r = np.sqrt(np.mean((oof - y) ** 2))
    print(f'{name:34s} RMSE {r:.3f}  баллы {100 * (1 - r / 7):6.1f}', flush=True); return oof
from sklearn.linear_model import LinearRegression
def lin(Xt, yt, Xv):
    ct = ColumnTransformer([('n', StandardScaler(), NUM), ('o', OneHotEncoder(handle_unknown='ignore'), CATS)])
    return make_pipeline(ct, LinearRegression()).fit(Xt, yt).predict(Xv)
for eps in [0.0, 0.1]:
    fwd = lambda v, e=eps: np.log(100 + e - v); inv = lambda z, e=eps: 100 + e - np.exp(z)
    cvt(f'линейная на log(100-y), eps={eps}', lin, fwd, inv)
    cvt(f'GAM на log(100-y), eps={eps}', gam(4), fwd, inv)
cvt('линейная на y', lin, lambda v: v, lambda z: z)
cvt('линейная на log(y)', lin, np.log, np.exp)
