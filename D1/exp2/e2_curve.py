# Кривая CV по числу деревьев (сырая шкала), чтобы сравнить оптимум CV с оптимумом Контеста (~1100)
from common import *
ns = [300, 500, 700, 1000, 1200, 1500, 2000, 3000, 4000, 6000]
for mcs in [50, 100, 200]:
    oo = {n: np.zeros(len(y)) for n in ns}
    for a, b in folds:
        m = lgb.LGBMRegressor(**lgbp(mcs=mcs, n=max(ns))).fit(X.iloc[a], y[a])
        for n in ns: oo[n][b] = m.predict(X.iloc[b], num_iteration=n)
    print('mcs', mcs, ' '.join('%d:%.3f' % (n, rmse(oo[n])) for n in ns), flush=True)
