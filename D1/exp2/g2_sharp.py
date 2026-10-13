# «Резкие» варианты LightGBM: отклонение от blend5 против направлений, которые в Контесте проиграли
from common import *
b = probe('blend5')
bad = {k: probe(k) - b for k in ['gam_logit', 'lgb_linear_n1200', 'lgb_extra_n2000_5s', 'mlp_w32_5s', 'cb_d6', 'extra_n2000']}
V = [lgbp(mcs=50, n=1200, subsample=1.0, colsample_bytree=1.0), lgbp(mcs=50, n=1200, colsample_bytree=1.0),
     lgbp(mcs=50, n=1200, subsample=1.0), lgbp(mcs=50, n=400, lr=0.03), lgbp(mcs=100, n=800, num_leaves=31),
     lgbp(mcs=50, n=1200, subsample=1.0, colsample_bytree=1.0, max_bin=1023), lgbp(mcs=200, n=1200, num_leaves=31, subsample=1.0, colsample_bytree=1.0)]
o_ref = None
for p in V:
    t = np.clip(fit_pred(p, X, y, Xte), 0, 100); v = t - b
    tag = 'ss%.1f cs%.1f mcs%d n%d lr%.2f nl%d mb%d' % (p['subsample'], p['colsample_bytree'], p['min_child_samples'], p['n_estimators'], p['learning_rate'], p['num_leaves'], p.get('max_bin', 255))
    print('%-45s |v| %.2f  ' % (tag, np.sqrt((v ** 2).mean())) + ' '.join('%s %+.2f' % (k[:8], np.corrcoef(v, d)[0, 1]) for k, d in bad.items()), flush=True)
