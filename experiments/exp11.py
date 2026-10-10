# Перепроверка очистки шума на других разбиениях (seed 1, 2)
import sys, os, warnings
sys.path.insert(0, '../B2'); os.chdir('../B2')
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import f1_score
from train import preprocess, fit_ensemble, predict_proba, make_gam, CAT_COLS
warnings.filterwarnings('ignore')
train = pd.read_csv('train.csv'); y = train.accepted.values
for seed in [1, 2]:
    base = np.zeros(len(y)); cl = {c: np.zeros(len(y)) for c in [0.9, 0.8]}
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=seed).split(train, y):
        med = train.iloc[tr].credit_score.median()
        Xtr, Xva = preprocess(train.iloc[tr], med), preprocess(train.iloc[va], med)
        gam, cb = fit_ensemble(Xtr, y[tr]); base[va] = predict_proba(gam, cb, Xva)
        num = [c for c in Xtr.columns if c not in CAT_COLS]
        p_in = cross_val_predict(make_gam(num), Xtr, y[tr], cv=5, method='predict_proba')[:, 1]
        for c in cl:
            keep = np.abs(p_in - y[tr]) < c
            g2, c2 = fit_ensemble(Xtr[keep], y[tr][keep]); cl[c][va] = predict_proba(g2, c2, Xva)
    print(f'разбиение {seed}: B2 {f1_score(y, base >= .5):.4f}  очистка0.9 {f1_score(y, cl[0.9] >= .5):.4f}  '
          f'очистка0.8 {f1_score(y, cl[0.8] >= .5):.4f}', flush=True)
