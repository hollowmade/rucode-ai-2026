# MLP на видеокарте: CV-кривая по эпохам для нескольких настроек регуляризации
import sys, time, torch, torch.nn as nn
from sklearn.preprocessing import QuantileTransformer
from common import *
dev = 'cuda'
NUM = [c for c in X.columns if c not in CATS]

def feats(Xa, Xb):
    q = QuantileTransformer(output_distribution='normal', n_quantiles=500, random_state=42).fit(Xa[NUM])
    oh = lambda Z: pd.get_dummies(Z[CATS].astype(str)).reindex(columns=pd.get_dummies(Xa[CATS].astype(str)).columns, fill_value=0)
    f = lambda Z: np.hstack([q.transform(Z[NUM]), oh(Z).values]).astype(np.float32)
    return f(Xa), f(Xb)

def net(d, w, drop, depth):
    L, k = [], d
    for _ in range(depth): L += [nn.Linear(k, w), nn.SiLU(), nn.Dropout(drop)]; k = w
    return nn.Sequential(*L, nn.Linear(k, 1))

def run(Fa, ya, Fb, w=256, drop=0.2, depth=2, wd=1e-2, lr=1e-3, epochs=200, bs=256, seed=42, every=5):
    torch.manual_seed(seed)
    A = torch.tensor(Fa, device=dev); T = torch.tensor((ya - 69) / 24, dtype=torch.float32, device=dev); B = torch.tensor(Fb, device=dev)
    m = net(A.shape[1], w, drop, depth).to(dev); opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
    g = torch.Generator(device=dev).manual_seed(seed); out = {}
    for ep in range(1, epochs + 1):
        m.train(); perm = torch.randperm(len(A), device=dev, generator=g)
        for i in range(0, len(A), bs):
            j = perm[i:i + bs]; loss = ((m(A[j]).squeeze(1) - T[j]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
        if ep % every == 0:
            m.eval()
            with torch.no_grad(): out[ep] = m(B).squeeze(1).cpu().numpy() * 24 + 69
    return out

if __name__ == '__main__':
    FF = [feats(X.iloc[a], X.iloc[b]) for a, b in folds]
    cfgs = [dict(), dict(drop=0.4), dict(wd=0.1), dict(w=64), dict(w=512, drop=0.4), dict(depth=3), dict(lr=3e-4), dict(bs=1024)]
    for c in cfgs:
        s = time.time(); oo = {}
        for (a, b), (Fa, Fb) in zip(folds, FF):
            for ep, p in run(Fa, y[a], Fb, **c).items(): oo.setdefault(ep, np.zeros(len(y)))[b] = p
        sc = {ep: rmse(np.clip(p, 0, 100)) for ep, p in oo.items()}; eb = min(sc, key=sc.get)
        print('%-28s лучшая эпоха %3d CV %.4f | эп.20 %.3f эп.50 %.3f эп.100 %.3f  (%.0f c)' % (c, eb, sc[eb], sc[20], sc[50], sc[100], time.time() - s), flush=True)
