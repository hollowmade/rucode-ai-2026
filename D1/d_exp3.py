# Шум только в train: оценка тестового RMSE = sqrt(CV^2 - NOISE2), NOISE2 из LightGBM (CV 10.630, тест 1.94)
import sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore'); sys.stdout.reconfigure(encoding='utf-8')
exec(open('d_exp1.py', encoding='utf-8').read().split('res = {}')[0])
NOISE2 = 10.630 ** 2 - 1.94 ** 2
def run(name, f):
    oof = np.zeros(len(y))
    for tr, va in folds: oof[va] = f(X.iloc[tr], y[tr], X.iloc[va])
    cvr = np.sqrt(np.mean((np.clip(oof, 0, 100) - y) ** 2)); est = np.sqrt(max(cvr ** 2 - NOISE2, 0))
    print(f'{name:40s} CV {cvr:.3f} -> тест RMSE ~{est:.2f}, баллы ~{100 * (1 - est / 7):.0f}', flush=True)
    np.save(f'oof_{name}.npy', oof); return oof
def mk_lgb(mcs, lr, n, leaves=15, seed=SEED):
    def f(Xt, yt, Xv):
        Xt, Xv = Xt.copy(), Xv.copy()
        for c in CATS: Xt[c] = Xt[c].astype('category'); Xv[c] = pd.Categorical(Xv[c], categories=Xt[c].cat.categories)
        return lgb.LGBMRegressor(n_estimators=n, learning_rate=lr, num_leaves=leaves, min_child_samples=mcs, subsample=0.8, subsample_freq=1,
                                 colsample_bytree=0.5, reg_lambda=1, random_state=seed, verbose=-1).fit(Xt, yt).predict(Xv)
    return f
def mk_cb(depth, n, lr):
    return lambda Xt, yt, Xv: CatBoostRegressor(iterations=n, learning_rate=lr, depth=depth, l2_leaf_reg=10, random_seed=SEED, cat_features=CATS,
                                                verbose=0, allow_writing_files=False).fit(Xt, yt).predict(Xv)
mode = sys.argv[1]
if mode == 'lgb':
    for mcs, lr, n in [(20, 0.02, 3000), (100, 0.02, 3000), (200, 0.01, 4000), (100, 0.01, 2000), (300, 0.01, 4000)]:
        run(f'lgb_mcs{mcs}_lr{lr}_n{n}', mk_lgb(mcs, lr, n))
else:
    run('cb_d6', mk_cb(6, 2000, 0.03))
    run('cb_d4', mk_cb(4, 3000, 0.03))
