# Общее для экспериментов B4: данные и препроцессинг из финала B3_1, повторная CV
import os, sys
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
sys.stdout.reconfigure(encoding='utf-8')
B31 = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'B3_1')
sys.path.insert(0, B31)
import train as T
tr = pd.read_csv(os.path.join(B31, 'train.csv')); te = pd.read_csv(os.path.join(B31, 'public_test.csv'))
y = tr.accepted.astype(int).values
SPLITS = [list(StratifiedKFold(5, shuffle=True, random_state=s).split(tr, y)) for s in (42, 7, 2026)]

def oof(fit_proba, splits=SPLITS, clean=False):
    """fit_proba(X_tr, y_tr, X_va) -> p; возвращает список OOF по каждому разбиению"""
    out = []
    for folds in splits:
        o = np.zeros(len(y))
        for a, b in folds:
            med = tr.iloc[a].credit_score.median()
            Xa, Xb = T.preprocess(tr.iloc[a], med), T.preprocess(tr.iloc[b], med); ya = y[a]
            if clean:
                Xa, ya = T.drop_noisy(Xa, ya, [c for c in Xa.columns if c not in T.CAT_COLS])
            o[b] = fit_proba(Xa, ya, Xb)
        out.append(o)
    return out

def f1s(ps, thr=0.5): return np.array([f1_score(y, p >= thr) for p in ps])
