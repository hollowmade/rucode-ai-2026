# Попарное сравнение с базой (LightGBM mcs100, lr 0.01, n1000) на одних и тех же фолдах:
# разница MSE на зашумлённых метках = разница MSE на чистых (шум общий и независим от модели).
import sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore'); sys.stdout.reconfigure(encoding='utf-8')
exec(open('d_exp3.py', encoding='utf-8').read().split("mode = sys.argv[1]")[0])
BASE_TEST_MSE = 1.26 ** 2   # 81.99 балла в Контесте
def oof_of(f, cols=None):
    oof = np.zeros(len(y))
    for tr, va in folds:
        Xt, Xv = (X.iloc[tr], X.iloc[va]) if cols is None else (X.iloc[tr][cols], X.iloc[va][cols])
        oof[va] = f(Xt, y[tr], Xv)
    return np.clip(oof, 0, 100)
def mk(mcs=100, n=1000, lr=0.01, mono=None, cols=None, extra=False):
    def f(Xt, yt, Xv):
        Xt, Xv = Xt.copy(), Xv.copy()
        cats = [c for c in CATS if c in Xt]
        for c in cats: Xt[c] = Xt[c].astype('category'); Xv[c] = pd.Categorical(Xv[c], categories=Xt[c].cat.categories)
        kw = dict(n_estimators=n, learning_rate=lr, num_leaves=15, min_child_samples=mcs, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.5 if len(Xt.columns) > 12 else 1.0, reg_lambda=1, random_state=SEED, verbose=-1, extra_trees=extra)
        if mono: kw['monotone_constraints'] = [mono.get(c, 0) for c in Xt.columns]
        return lgb.LGBMRegressor(**kw).fit(Xt, yt).predict(Xv)
    return f
base = oof_of(mk())
def report(name, o):
    d = (o - y) ** 2 - (base - y) ** 2
    est = BASE_TEST_MSE + d.mean()
    print(f'{name:36s} ΔMSE {d.mean():+.3f} ± {d.std() / np.sqrt(len(d)):.3f} -> тест RMSE ~{np.sqrt(max(est, 0)):.2f}, баллы ~{100 * (1 - np.sqrt(max(est, 0)) / 7):.1f}', flush=True)
# важность признаков для отбора
Xc = X.copy()
for c in CATS: Xc[c] = Xc[c].astype('category')
imp = pd.Series(lgb.LGBMRegressor(n_estimators=1000, learning_rate=0.01, num_leaves=15, min_child_samples=100, random_state=SEED, verbose=-1,
                                  importance_type='gain').fit(Xc, y).feature_importances_, index=X.columns).sort_values(ascending=False)
print('топ-20 признаков:', list(imp.index[:20]), flush=True)
for k in [10, 15, 20, 30]:
    report(f'топ-{k} признаков', oof_of(mk(), list(imp.index[:k])))
up = ['life_insurance', 'property_insurance', 'health_insurance', 'travel_insurance', 'car_insurance', 'gadget_insurance', 'cyber_protection',
      'identity_protection', 'insurance_products', 'active_policies', 'password_manager', 'two_factor_auth', 'security_training']
report('монотонность (продукты и защита)', oof_of(mk(mono={c: 1 for c in up})))
report('extra_trees, n2000', oof_of(mk(extra=True, n=2000)))
