import sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore'); sys.stdout.reconfigure(encoding='utf-8')
exec(open('d_exp1.py', encoding='utf-8').read().split('res = {}')[0])
o = cv('LightGBM', lgbm)
e = np.abs(o - y)
print('|ошибка| квантили 50/75/90/95/99%:', np.round(np.quantile(e, [.5, .75, .9, .95, .99]), 2), ' доля >10: %.3f' % (e > 10).mean())
print('гистограмма y:', np.histogram(y, bins=[0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100])[0])
big = e > 15
num = X[NUM]
diff = ((num[big].mean() - num[~big].mean()) / num.std()).abs().sort_values(ascending=False)
print('чем строки с большой ошибкой отличаются (в стд):', diff.head(8).round(2).to_dict())
np.save('oof_lgb.npy', o)
