# Кандидаты в пробы: обучение на всём train, предсказание теста, сравнение с blend5 и направлением GAM
from common import *
C = {
    'lgb_mcs30_n1400': (lgbp(mcs=30, n=1400), [42]),
    'lgb_extra_n2000': (lgbp(mcs=50, n=2000, extra_trees=True), [42]),
    'lgb_extra_n2000_5s': (lgbp(mcs=50, n=2000, extra_trees=True), [42, 1, 2, 3, 4]),
    'lgb_linear_n1200': (lgbp(mcs=50, n=1200, linear_tree=True, linear_lambda=10), [42]),
}
b, g = probe('blend5'), probe('gam_logit')
P = {}
for k, (p, seeds) in C.items():
    P[k] = np.clip(np.mean([fit_pred({**p, 'random_state': s}, X, y, Xte) for s in seeds], 0), 0, 100)
    v = P[k] - b
    print('%-20s rmse vs blend5 %.3f  corr(v, gam-blend) %+.2f  std %.2f' % (k, rmse(P[k], b), np.corrcoef(v, g - b)[0, 1], P[k].std()), flush=True)
np.save('cand_test.npy', P, allow_pickle=True)
