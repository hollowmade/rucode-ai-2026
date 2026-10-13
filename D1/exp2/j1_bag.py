# Бэггинг: каждый LightGBM со случайными параметрами учится на своей бутстреп-выборке train
import json
from rnd import *
bad = bad_dir(); b13 = probe('blend13'); rng = np.random.default_rng(777); out = []
for i in range(150):
    p = rand_lgb(rng); idx = rng.integers(0, len(y), len(y))
    t = np.clip(fit_pred(p, X.iloc[idx], y[idx], Xte), 0, 100); c = np.corrcoef(t - b13, bad)[0, 1]
    out.append((p, int(rng.integers(0, 1)), c, t)); print('%3d corr %+.2f |v| %.2f' % (i, c, rmse(t, b13)), flush=True)
    if i % 10 == 9 or i == 149:
        np.save('bag_test.npy', np.array([o[3] for o in out])); json.dump([[o[0], o[2]] for o in out], open('bag_cfg.json', 'w'))
print('ГОТОВО')
