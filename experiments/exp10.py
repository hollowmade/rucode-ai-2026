# 1) EBM (Explainable Boosting Machine) — GAM с кривыми из бустинга + парные взаимодействия
# 2) Очистка шума разметки: выкидываем из train строки, где модель уверенно не согласна с меткой
import sys, os, time, warnings
sys.path.insert(0, '../B2'); os.chdir('../B2')
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import f1_score
from interpret.glassbox import ExplainableBoostingClassifier
from train import preprocess, fit_ensemble, predict_proba, make_gam, CAT_COLS
warnings.filterwarnings('ignore')
train = pd.read_csv('train.csv'); y = train.accepted.values
folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(train, y))
f = lambda p, m=slice(None): f1_score(y[m], p[m] >= .5)
b2 = np.zeros(len(y)); ebm = {k: np.zeros(len(y)) for k in ['ebm_main', 'ebm_inter']}
clean = {k: np.zeros(len(y)) for k in [0.9, 0.8, 0.7]}; n_drop = {k: 0 for k in clean}
for i, (tr, va) in enumerate(folds, 1):
    t = time.time()
    med = train.iloc[tr].credit_score.median()
    Xtr, Xva = preprocess(train.iloc[tr], med), preprocess(train.iloc[va], med)
    gam, cb = fit_ensemble(Xtr, y[tr]); b2[va] = predict_proba(gam, cb, Xva)
    for k, inter in [('ebm_main', 0), ('ebm_inter', 10)]:
        m = ExplainableBoostingClassifier(interactions=inter, random_state=42, n_jobs=-1)
        ebm[k][va] = m.fit(Xtr, y[tr]).predict_proba(Xva)[:, 1]
    # шум: внутренняя OOF-вероятность GAM на train-фолде (сам фолд валидации не трогаем)
    num = [c for c in Xtr.columns if c not in CAT_COLS]
    p_in = cross_val_predict(make_gam(num), Xtr, y[tr], cv=5, method='predict_proba')[:, 1]
    for c in clean:
        keep = np.abs(p_in - y[tr]) < c
        n_drop[c] += (~keep).sum()
        g2, c2 = fit_ensemble(Xtr[keep], y[tr][keep]); clean[c][va] = predict_proba(g2, c2, Xva)
    print(f'фолд {i}: B2 {f(b2, va):.4f}  EBM {f(ebm["ebm_main"], va):.4f}  EBM+пары {f(ebm["ebm_inter"], va):.4f}  '
          f'очистка0.8 {f(clean[0.8], va):.4f}  ({time.time()-t:.0f} c)', flush=True)
print(f'\nB2 (GAM+CB):          {f(b2):.4f}')
print(f'EBM без пар:          {f(ebm["ebm_main"]):.4f}')
print(f'EBM с парами:         {f(ebm["ebm_inter"]):.4f}')
for w in [0.3, 0.5]:
    print(f'B2*{1-w:.1f} + EBM+пары*{w}: {f((1-w)*b2 + w*ebm["ebm_inter"]):.4f}')
for c in clean:
    print(f'очистка шума |p-y|>={c}: выкинуто {n_drop[c]/5:.0f} строк на фолд, F1 {f(clean[c]):.4f}')
np.save('../experiments/oof_exp10.npy', np.vstack([b2, ebm['ebm_main'], ebm['ebm_inter']]))
