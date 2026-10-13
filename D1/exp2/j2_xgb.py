# XGBoost на видеокарте: случайные «недоученные» настройки, аналог LightGBM-вариантов
import json, warnings, xgboost as xgb
from rnd import *
warnings.filterwarnings('ignore')
bad = bad_dir(); b13 = probe('blend13'); rng = np.random.default_rng(555); out = []
for i in range(150):
    p = dict(n_estimators=int(rng.choice([1000, 1100, 1200, 1300, 1400, 1600])), learning_rate=0.01, grow_policy='lossguide', max_depth=0,
             max_leaves=int(rng.choice([11, 15, 19, 23])), min_child_weight=float(rng.choice([20, 30, 50, 75, 100])),
             subsample=float(rng.choice([0.7, 0.8, 0.9, 1.0])), colsample_bytree=float(rng.choice([0.4, 0.5, 0.6, 0.7, 0.8])),
             reg_lambda=float(rng.choice([0, 1, 5, 10])), gamma=float(rng.choice([0, 2, 5])), max_bin=int(rng.choice([63, 127, 255])),
             random_state=int(rng.integers(1, 10 ** 6)), tree_method='hist', device='cuda', enable_categorical=True, max_cat_to_onehot=1)
    t = np.clip(xgb.XGBRegressor(**p).fit(X, y).predict(Xte), 0, 100); c = np.corrcoef(t - b13, bad)[0, 1]
    out.append((p, c, t)); print('%3d corr %+.2f |v| %.2f' % (i, c, rmse(t, b13)), flush=True)
    if i % 10 == 9 or i == 149:
        np.save('xgb_test.npy', np.array([o[2] for o in out])); json.dump([[o[0], o[1]] for o in out], open('xgb_cfg.json', 'w'))
print('ГОТОВО')
