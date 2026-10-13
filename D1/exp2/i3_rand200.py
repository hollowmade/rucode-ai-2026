# Случайные варианты LightGBM в «хорошем» диапазоне, отбор по направлению (корреляция с проигравшими моделями <= 0.2)
import json
from common import *
b5 = probe('blend5'); b13 = probe('blend13')
bad = np.mean([(probe(k) - b5) / rmse(probe(k), b5) for k in
               ['gam_logit', 'lgb_linear_n1200', 'lgb_extra_n2000_5s', 'mlp_w32_5s', 'cb_d6', 'extra_n2000']], 0)
rng = np.random.default_rng(2026); R = []
for i in range(200):
    p = lgbp(mcs=int(rng.choice([20, 30, 50, 75, 100])), n=int(rng.choice([1000, 1100, 1200, 1300, 1400, 1600])), seed=int(rng.integers(1, 10 ** 6)),
             num_leaves=int(rng.choice([11, 15, 19, 23])), colsample_bytree=float(rng.choice([0.4, 0.5, 0.6, 0.7, 0.8])),
             subsample=float(rng.choice([0.7, 0.8, 0.9, 1.0])), reg_lambda=float(rng.choice([0, 1, 5, 10])),
             min_split_gain=float(rng.choice([0, 2, 5])), max_bin=int(rng.choice([63, 127, 255])))
    t = np.clip(fit_pred(p, X, y, Xte), 0, 100); c = np.corrcoef(t - b13, bad)[0, 1]
    R.append((p, t, c)); print('%2d corr %+.2f |v| %.2f  %s' % (i, c, rmse(t, b13), {k: p[k] for k in ['min_child_samples', 'n_estimators', 'num_leaves', 'colsample_bytree', 'subsample', 'reg_lambda', 'min_split_gain', 'max_bin']}), flush=True)
np.save('rand2_test.npy', np.array([r[1] for r in R])); json.dump([[r[0], r[2]] for r in R], open('rand2_cfg.json', 'w'))
