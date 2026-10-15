# Новый GAM для B: подобранные формы признаков + попарные взаимодействия; очистка шума его же out-of-fold прогнозом
import json
from b5_inter import *
from sklearn.model_selection import StratifiedKFold
def gam_fit_pred(Xa, ya, Xb, pairs, C=3.0):
    A, B = design_i(Xa, Xb, forms, pairs); s = StandardScaler().fit(A)
    return LogisticRegression(C=C, max_iter=5000).fit(s.transform(A), ya).predict_proba(s.transform(B))[:, 1]
def clean(Xa, ya, pairs, cut=0.8):
    p = np.zeros(len(ya))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=42).split(Xa, ya):
        p[b] = gam_fit_pred(Xa.iloc[a], ya[a], Xa.iloc[b], pairs)
    k = np.abs(p - ya) < cut; return Xa[k], ya[k]
