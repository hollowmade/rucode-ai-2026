# Слабее регуляризация и разная гибкость GAM (без доп. признаков B3_1)
from b2_shapes_lib import *
for k, d, C in [(3, 2, 1), (3, 2, 3), (3, 2, 10), (4, 2, 1), (4, 2, 3), (5, 3, 1), (5, 3, 3), (5, 3, 10), (8, 3, 3), (8, 3, 10)]:
    P = oof(mk(k, d, C, base=True))
    ll = np.mean([log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)) for p in P]); F = f1s(P)
    print('GAM %d узл. ст.%d C%-4g log-loss %.4f  F1 %.4f (%s)' % (k, d, C, ll, F.mean(), ' '.join('%.4f' % v for v in F)), flush=True)
