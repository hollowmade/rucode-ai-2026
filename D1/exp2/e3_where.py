# Где GAM-логит выигрывает у LightGBM на CV
from common import *
g = np.load('../oof_exp1.npy')[1]; l = np.clip(np.load('oof_lgb_raw_n1000.npy'), 0, 100); ll = np.load('oof_lgb_logit_n1000.npy')
d = (l - y) ** 2 - (g - y) ** 2   # >0: GAM лучше
print('общий выигрыш GAM %.2f MSE (std средн %.2f)' % (d.mean(), d.std() / np.sqrt(len(d))))
for lo, hi in [(0, 30), (30, 50), (50, 70), (70, 85), (85, 95), (95, 101)]:
    m = (l >= lo) & (l < hi); print('уровень', lo, hi, m.sum(), 'выигрыш GAM %.2f  (g-l) mean %.2f' % (d[m].mean(), (g - l)[m].mean()))
for w in [0, .2, .4, .5, .6, .8, 1]: print('смесь w_gam=%.1f CV %.3f' % (w, rmse(w * g + (1 - w) * l)))
# по признакам: корреляция выигрыша с признаками
num = [c for c in X.columns if c not in CATS]
cs = sorted(((abs(np.corrcoef(X[c].astype(float), d)[0, 1]), c) for c in num if X[c].std() > 0), reverse=True)[:8]
print('признаки, где выигрыш зависит сильнее всего:', ', '.join('%s %.3f' % (c, v) for v, c in cs))
