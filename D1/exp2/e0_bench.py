# Замер скорости: одна модель 1200 деревьев, CPU vs GPU
import time, xgboost as xgb
from common import *
def t(name, f):
    s = time.time()
    try: p = f(); print('%-28s %.1f c' % (name, time.time() - s), flush=True); return p
    except Exception as e: print(name, 'ошибка:', str(e)[:150], flush=True)
p0 = t('LightGBM CPU', lambda: fit_pred(lgbp(n=1200), X, y, Xte))
p1 = t('LightGBM GPU (OpenCL)', lambda: fit_pred(lgbp(n=1200, device_type='gpu'), X, y, Xte))
if p1 is not None: print('  разница с CPU: %.4f' % rmse(p0, p1))
xp = dict(n_estimators=1200, learning_rate=0.01, max_leaves=15, grow_policy='lossguide', min_child_weight=50, subsample=0.8,
          colsample_bytree=0.5, reg_lambda=1, random_state=42, enable_categorical=True, tree_method='hist')
t('XGBoost CPU', lambda: xgb.XGBRegressor(**xp).fit(X, y).predict(Xte))
t('XGBoost GPU (CUDA)', lambda: xgb.XGBRegressor(**xp, device='cuda').fit(X, y).predict(Xte))
