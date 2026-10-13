# LightGBM с cross-entropy на y/100: логит-структура, но оценка СРЕДНЕГО (а не медианы, как у регрессии на logit(y))
from common import *
ns = list(range(200, 6001, 200))
for lr, mcs in [(0.01, 50), (0.01, 100), (0.02, 50)]:
    oo = {n: np.zeros(len(y)) for n in ns}
    for a, b in folds:
        m = lgb.LGBMRegressor(**lgbp(mcs=mcs, n=max(ns), lr=lr, objective='cross_entropy')).fit(X.iloc[a], y[a] / 100)
        for n in ns: oo[n][b] = 100 * m.predict(X.iloc[b], num_iteration=n)
    sc = {n: rmse(oo[n]) for n in ns}; nb = min(sc, key=sc.get)
    print('xent lr %.2f mcs %d: лучшее n=%d CV %.4f | ' % (lr, mcs, nb, sc[nb]) + ' '.join('%d:%.3f' % (n, sc[n]) for n in ns[::3]), flush=True)
