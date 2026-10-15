# Полный вариант: новый GAM (формы + взаимодействия) ± очистка шума ± CatBoost; 3×5 CV, F1 при пороге 0.5 и лучшем общем пороге
import json, sys
from b5_inter import *
from catboost import CatBoostClassifier
from sklearn.model_selection import cross_val_predict, StratifiedKFold
pairs = [tuple(p) for p in json.load(open(sys.argv[1] if len(sys.argv) > 1 else 'pairs.json'))]
def gam_fit_pred(Xa, ya, Xb, C=3.0):
    A, B = design_i(Xa, Xb, forms, pairs); s = StandardScaler().fit(A)
    return LogisticRegression(C=C, max_iter=5000).fit(s.transform(A), ya).predict_proba(s.transform(B))[:, 1]
def clean(Xa, ya, cut=0.8):
    p = np.zeros(len(ya))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=42).split(Xa, ya):
        p[b] = gam_fit_pred(Xa.iloc[a], ya[a], Xa.iloc[b])
    k = np.abs(p - ya) < cut; return Xa[k], ya[k]
R = {k: [] for k in ['gam', 'gam_clean', 'cb_clean']}
for si in range(3):
    o = {k: np.zeros(len(y)) for k in R}
    for Xa, Xb, a, b in folds_data(si):
        ya = y[a]; o['gam'][b] = gam_fit_pred(Xa, ya, Xb)
        Xc, yc = clean(Xa, ya); o['gam_clean'][b] = gam_fit_pred(Xc, yc, Xb)
        # CatBoost на всех признаках B3_1 (как в финале), но на очищенных строках
        med = tr.iloc[a].credit_score.median(); Xa_full = T.preprocess(tr.iloc[a], med); Xb_full = T.preprocess(tr.iloc[b], med)
        keep = Xa_full.index.isin(Xc.index)
        o['cb_clean'][b] = T.make_catboost().fit(Xa_full[keep], yc).predict_proba(Xb_full)[:, 1]
    for k in R: R[k].append(o[k])
    print('разбиение %d готово' % si, flush=True)
def rep(name, P):
    F = f1s(P); thr = np.arange(0.3, 0.71, 0.02); Ft = np.array([f1s(P, t).mean() for t in thr])
    ll = np.mean([log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)) for p in P])
    print('%-28s log-loss %.4f  F1@0.5 %.4f (%s)  лучший порог %.2f -> %.4f' % (name, ll, F.mean(), ' '.join('%.4f' % v for v in F), thr[Ft.argmax()], Ft.max()), flush=True)
rep('GAM новый', R['gam']); rep('GAM новый + очистка', R['gam_clean']); rep('CatBoost (очистка)', R['cb_clean'])
for w in [0.9, 0.8, 0.7, 0.5]:
    rep('смесь %.1f GAM + %.1f CB' % (w, 1 - w), [w * g + (1 - w) * c for g, c in zip(R['gam_clean'], R['cb_clean'])])
np.save('oof_full_%s.npy' % (sys.argv[1].split('.')[0] if len(sys.argv) > 1 else 'pairs'), {k: np.array(v) for k, v in R.items()}, allow_pickle=True)
