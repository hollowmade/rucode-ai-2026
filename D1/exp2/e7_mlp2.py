# MLP, второй круг: узкие сети, малый шаг, усреднение по сидам; кривая каждые 2 эпохи
import time
from e6_mlp import *
FF = [feats(X.iloc[a], X.iloc[b]) for a, b in folds]
cfgs = [dict(w=64, drop=0.4, lr=3e-4, bs=512), dict(w=32, drop=0.3, lr=3e-4, bs=512), dict(w=64, drop=0.5, lr=1e-4, bs=512),
        dict(w=128, drop=0.5, lr=1e-4, bs=512, wd=0.1), dict(w=16, drop=0.2, lr=3e-4, bs=512)]
seeds = [42, 1, 2, 3, 4]
for c in cfgs:
    s = time.time(); oo1, oo5 = {}, {}
    for (a, b), (Fa, Fb) in zip(folds, FF):
        runs = [run(Fa, y[a], Fb, epochs=80, every=2, seed=sd, **c) for sd in seeds]
        for ep in runs[0]:
            oo1.setdefault(ep, np.zeros(len(y)))[b] = runs[0][ep]
            oo5.setdefault(ep, np.zeros(len(y)))[b] = np.mean([r[ep] for r in runs], 0)
    s1 = {e: rmse(np.clip(p, 0, 100)) for e, p in oo1.items()}; s5 = {e: rmse(np.clip(p, 0, 100)) for e, p in oo5.items()}
    e1, e5 = min(s1, key=s1.get), min(s5, key=s5.get)
    print('%-50s 1 сид: эп.%d CV %.4f | 5 сидов: эп.%d CV %.4f  (%.0f c)' % (c, e1, s1[e1], e5, s5[e5], time.time() - s), flush=True)
    np.save('oof_mlp_%s.npy' % '_'.join('%s%s' % kv for kv in c.items()), oo5[e5])
