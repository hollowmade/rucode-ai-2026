# Сетка LightGBM на CV (сырая шкала), по каждому варианту — лучшее число деревьев
import itertools, json
from common import *
ns = list(range(400, 6001, 200))
base = dict(mcs=50)
grid = [
    {}, dict(num_leaves=7), dict(num_leaves=31), dict(num_leaves=4), dict(max_depth=3, num_leaves=8),
    dict(colsample_bytree=0.3), dict(colsample_bytree=0.8), dict(reg_lambda=10), dict(reg_lambda=50),
    dict(mcs=20), dict(mcs=30), dict(subsample=0.5), dict(objective='huber', alpha=15), dict(objective='huber', alpha=8),
    dict(lr=0.005), dict(num_leaves=7, colsample_bytree=0.3), dict(min_split_gain=5), dict(path_smooth=50),
    dict(extra_trees=True), dict(max_bin=63), dict(linear_tree=True, linear_lambda=10),
]
res = []
for g in grid:
    kw = dict(base); kw.update(g); p = lgbp(**{k: v for k, v in kw.items() if k in ('mcs', 'lr')}, n=max(ns))
    p.update({k: v for k, v in kw.items() if k not in ('mcs', 'lr')})
    oo = {n: np.zeros(len(y)) for n in ns}
    try:
        for a, b in folds:
            m = lgb.LGBMRegressor(**p).fit(X.iloc[a], y[a])
            for n in ns: oo[n][b] = m.predict(X.iloc[b], num_iteration=n)
    except Exception as e:
        print(g, 'ошибка', e, flush=True); continue
    sc = {n: rmse(np.clip(oo[n], 0, 100)) for n in ns}; nb = min(sc, key=sc.get)
    print('%-55s лучшее n=%d CV %.4f  (n1200 %.4f)' % (json.dumps(g), nb, sc[nb], sc[1200]), flush=True)
    res.append((sc[nb], g, nb))
print('ГОТОВО')
