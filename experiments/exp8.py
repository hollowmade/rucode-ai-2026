# 1) Порог для ансамбля GAM+CatBoost: устойчив ли выигрыш от порога != 0.5 на разных разбиениях
# 2) Псевдоразметка: валидационный фолд играет роль теста, уверенные предсказания добавляются в обучение
import sys, os, warnings
sys.path.insert(0, '../B2'); os.chdir('../B2')
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from train import preprocess, fit_ensemble, predict_proba
warnings.filterwarnings('ignore')
train = pd.read_csv('train.csv'); y = train.accepted.values
TS = np.round(np.arange(0.40, 0.56, 0.01), 2)
CONF = [0.95, 0.9, 0.8]   # порог уверенности для псевдометок: p > c или p < 1-c
scores = {t: [] for t in TS}
pl = {c: [] for c in CONF}; pl_base = []
for seed in [42, 1, 2]:
    oof = np.zeros(len(y)); oof_pl = {c: np.zeros(len(y)) for c in CONF}
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=seed).split(train, y):
        med = train.iloc[tr].credit_score.median()
        Xtr, Xva = preprocess(train.iloc[tr], med), preprocess(train.iloc[va], med)
        gam, cb = fit_ensemble(Xtr, y[tr])
        oof[va] = predict_proba(gam, cb, Xva)
        if seed == 42:
            for c in CONF:
                sure = (oof[va] > c) | (oof[va] < 1 - c)
                Xp = pd.concat([Xtr, Xva[sure]]); yp = np.concatenate([y[tr], (oof[va][sure] >= .5).astype(int)])
                g2, c2 = fit_ensemble(Xp, yp)
                oof_pl[c][va] = predict_proba(g2, c2, Xva)
    for t in TS: scores[t].append(f1_score(y, oof >= t))
    print(f'разбиение {seed}: F1@0.50={f1_score(y, oof >= .5):.4f}  лучший порог {TS[np.argmax([f1_score(y, oof >= t) for t in TS])]}', flush=True)
    if seed == 42:
        print(f'  псевдоразметка: без неё {f1_score(y, oof >= .5):.4f}; ' +
              '; '.join(f'уверенность {c}: {f1_score(y, oof_pl[c] >= .5):.4f}' for c in CONF), flush=True)
print('\nпорог -> средний F1 по 3 разбиениям')
for t in TS: print(f'  {t:.2f}: {np.mean(scores[t]):.4f}  ({" ".join(f"{s:.4f}" for s in scores[t])})')
