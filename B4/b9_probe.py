# Пробы: новый GAM (8 взаимодействий) + очистка шума; и смесь с CatBoost 0.8/0.2
from b8_probe import *
from b_gam import gam_fit_pred, clean
pairs = [tuple(p) for p in json.load(open('pairs.json'))]
med = tr.credit_score.median()
Xa = T.preprocess(tr, med).drop(columns=BASE); Xb = T.preprocess(te, med).drop(columns=BASE)
Xc, yc = clean(Xa, y, pairs); print('очистка: убрано', len(y) - len(yc), 'строк')
g = gam_fit_pred(Xc, yc, Xb, pairs)
Xa_full, Xb_full = T.preprocess(tr, med), T.preprocess(te, med)
cb = T.make_catboost().fit(Xa_full[Xa_full.index.isin(Xc.index)], yc).predict_proba(Xb_full)[:, 1]
save('gam_p8_clean', g); save('gam_p8_clean_cb20', 0.8 * g + 0.2 * cb)
