# Устройство данных B: насколько уверены прогнозы GAM на CV (правило + переворот меток или случайная метка?)
from b_common import *
num = None
def gam(Xa, ya, Xb):
    m = T.make_gam([c for c in Xa.columns if c not in T.CAT_COLS]).fit(Xa, ya); return m.predict_proba(Xb)[:, 1]
P = oof(gam, splits=SPLITS[:1])[0]
print('CV F1 GAM (без очистки) %.4f' % f1_score(y, P >= .5))
bins = [0, .02, .05, .1, .2, .5, .8, .9, .95, .98, 1.0001]
d = pd.DataFrame({'p': P, 'y': y}); d['bin'] = pd.cut(d.p, bins, right=False)
print(d.groupby('bin', observed=True).agg(n=('y', 'size'), доля_1=('y', 'mean')).round(3).to_string())
print('доля прогнозов в (0.05, 0.95): %.3f' % ((P > .05) & (P < .95)).mean())
