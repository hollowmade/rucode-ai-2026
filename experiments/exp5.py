# 1) Оценка потолка F1 по откалиброванным вероятностям GAM
# 2) CatBoost поверх логитов GAM (baseline) — учит только то, что GAM упустил
# 3) Поиск взаимодействий: остатки GAM по парам признаков
import sys, os, warnings
sys.path.insert(0, '../B2'); os.chdir('../B2')
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from catboost import CatBoostClassifier, Pool
from train import preprocess, make_gam, make_catboost, CAT_COLS
warnings.filterwarnings('ignore')
train = pd.read_csv('train.csv'); y = train.accepted.values
folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(train, y))
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
gam_oof = np.zeros(len(y)); cb_oof = np.zeros(len(y)); boost_oof = {d: np.zeros(len(y)) for d in [2, 4]}
for tr, va in folds:
    med = train.iloc[tr].credit_score.median()
    Xtr, Xva = preprocess(train.iloc[tr], med), preprocess(train.iloc[va], med)
    num = [c for c in Xtr.columns if c not in CAT_COLS]
    g = make_gam(num).fit(Xtr, y[tr])
    gam_oof[va] = g.predict_proba(Xva)[:, 1]
    cb_oof[va] = make_catboost().fit(Xtr, y[tr]).predict_proba(Xva)[:, 1]
    btr, bva = logit(g.predict_proba(Xtr)[:, 1]), logit(gam_oof[va])
    for d in boost_oof:
        m = CatBoostClassifier(iterations=300, learning_rate=0.03, depth=d, l2_leaf_reg=10, random_seed=42,
                               cat_features=CAT_COLS, verbose=0, allow_writing_files=False)
        m.fit(Pool(Xtr, y[tr], cat_features=CAT_COLS, baseline=btr))
        boost_oof[d][va] = 1 / (1 + np.exp(-(m.predict(Pool(Xva, cat_features=CAT_COLS, baseline=bva), prediction_type='RawFormulaVal'))))
f = lambda p: f1_score(y, p >= .5)
print(f'GAM {f(gam_oof):.4f}  CB {f(cb_oof):.4f}  0.7GAM+0.3CB {f(.7*gam_oof+.3*cb_oof):.4f}')
for d in boost_oof:
    print(f'CatBoost поверх GAM depth={d}: {f(boost_oof[d]):.4f}   +0.3CB: {f(.7*boost_oof[d]+.3*cb_oof):.4f}')
p = .7 * gam_oof + .3 * cb_oof
print('калибровка (бин -> факт):', pd.Series(y).groupby(pd.cut(p, [0,.1,.3,.5,.7,.9,1])).mean().round(2).to_dict())
print(f'строк в зоне неуверенности 0.2-0.8: {((p>.2)&(p<.8)).mean():.3f}')
# ожидаемый F1, если вероятности истинные (Bernoulli): моделируем
rng = np.random.default_rng(0); sims = [f1_score(rng.random(len(p)) < p, p >= .5) for _ in range(200)]
print(f'ожидаемый F1 при идеальной калибровке ~ {np.mean(sims):.4f}')
np.save('../experiments/oof_exp5.npy', np.vstack([gam_oof, cb_oof]))
