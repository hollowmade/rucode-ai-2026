# Больше вариантов LightGBM для смеси: обучение на всём train, проверка направления относительно проигравших моделей
from common import *
b = probe('blend7')
bad = np.mean([(probe(k) - probe('blend5')) / rmse(probe(k), probe('blend5')) for k in
               ['gam_logit', 'lgb_linear_n1200', 'lgb_extra_n2000_5s', 'mlp_w32_5s', 'cb_d6', 'extra_n2000']], 0)
V = {
    'lr005_n2600': lgbp(mcs=50, n=2600, lr=0.005),
    'msg5_n1200': lgbp(mcs=50, n=1200, min_split_gain=5),
    'mb63_n1200': lgbp(mcs=50, n=1200, max_bin=63),
    'l2_10_n1400': lgbp(mcs=50, n=1400, reg_lambda=10),
    'mcs20_n1400': lgbp(mcs=20, n=1400),
    'cs03_n1600': lgbp(mcs=50, n=1600, colsample_bytree=0.3),
    'nl31_n1000': lgbp(mcs=50, n=1000, num_leaves=31),
    'cs08_n1200': lgbp(mcs=50, n=1200, colsample_bytree=0.8),
    'mcs50_n1400': lgbp(mcs=50, n=1400),
    'huber15_n1800': lgbp(mcs=50, n=1800, objective='huber', alpha=15),
}
P = {}
for k, p in V.items():
    P[k] = np.clip(fit_pred(p, X, y, Xte), 0, 100); v = P[k] - b
    print('%-16s |v от blend7| %.2f  corr с «плохим» направлением %+.2f' % (k, rmse(P[k], b), np.corrcoef(v, bad)[0, 1]), flush=True)
np.save('more_test.npy', P, allow_pickle=True)
