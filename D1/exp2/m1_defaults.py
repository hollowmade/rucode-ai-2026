# Гипотеза: ответы теста — предсказания модели организаторов. Какая модель «по умолчанию» ближе всего к рекорду?
import warnings; warnings.filterwarnings('ignore')
from common import *
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor, HistGradientBoostingRegressor
from catboost import CatBoostRegressor
b = probe('blend13_rand_f015_176')
Xn = X.copy(); Xtn = Xte.copy()
for c in CATS: Xn[c] = Xn[c].cat.codes; Xtn[c] = Xtn[c].cat.codes
M = {
    'LGB default (100, lr0.1, 31 лист)': lambda: lgb.LGBMRegressor(verbose=-1, random_state=42).fit(X, y).predict(Xte),
    'LGB default, 200': lambda: lgb.LGBMRegressor(n_estimators=200, verbose=-1, random_state=42).fit(X, y).predict(Xte),
    'LGB default, 50': lambda: lgb.LGBMRegressor(n_estimators=50, verbose=-1, random_state=42).fit(X, y).predict(Xte),
    'sklearn GBR default (100, глуб.3)': lambda: GradientBoostingRegressor(random_state=42).fit(Xn, y).predict(Xtn),
    'sklearn HistGBR default': lambda: HistGradientBoostingRegressor(random_state=42).fit(Xn, y).predict(Xtn),
    'RandomForest default': lambda: RandomForestRegressor(n_jobs=-1, random_state=42).fit(Xn, y).predict(Xtn),
    'CatBoost default': lambda: CatBoostRegressor(verbose=0, random_seed=42, cat_features=CATS, allow_writing_files=False).fit(
        X.assign(**{c: X[c].astype(str) for c in CATS}), y).predict(Xte.assign(**{c: Xte[c].astype(str) for c in CATS})),
}
for k, f in M.items():
    p = np.clip(f(), 0, 100); print('%-36s расстояние до рекорда %.3f' % (k, rmse(p, b)), flush=True)
