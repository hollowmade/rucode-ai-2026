# Проба MLP: w=32, drop 0.3, lr 3e-4, bs 512, 80 эпох, 5 сидов, обучение на всём train
from e6_mlp import *
Fa, Fb = feats(X, Xte)
p = np.mean([run(Fa, y, Fb, w=32, drop=0.3, lr=3e-4, bs=512, epochs=80, every=80, seed=s)[80] for s in [42, 1, 2, 3, 4]], 0)
p = np.clip(p, 0, 100); b, g = probe('blend5'), probe('gam_logit')
print('mlp: rmse vs blend5 %.3f corr(v, gam-blend) %+.2f std %.2f' % (rmse(p, b), np.corrcoef(p - b, g - b)[0, 1], p.std()))
save('mlp_w32_5s', p); save('blend5_mlp_80_20', 0.8 * b + 0.2 * p)
print('rmse(0.8b+0.2mlp vs b) %.3f' % rmse(0.8 * b + 0.2 * p, b))
