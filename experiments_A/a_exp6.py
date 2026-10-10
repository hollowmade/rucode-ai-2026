# Прокси теста: 10% train, самых похожих на тест (adversarial). Обучение на остальных 90%.
# Сравниваем: база, веса важности, самообучение на прокси-тесте (псевдометки), ансамбль 3 сидов.
from common import *
import torch, torch.nn as nn
torch.set_num_threads(12)
d = np.load(DATA + 'train.npz'); X = d['embeddings']; classes, y = np.unique(d['targets'], return_inverse=True)
s = np.load('adv_score_train.npy'); va = s >= np.quantile(s, 0.9); tr = ~va
mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
Xtr, Xva = torch.tensor((X[tr] - mu) / sd), torch.tensor((X[va] - mu) / sd)
ytr, yva = y[tr], y[va]
EPOCHS = 20

def train_mlp(Xt, yt, seed, sample_w=None):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Dropout(0.2), nn.Linear(2048, 1024), nn.BatchNorm1d(1024), nn.GELU(), nn.Dropout(0.4), nn.Linear(1024, 4))
    cw = torch.tensor(len(yt) / (4 * np.bincount(yt)), dtype=torch.float32)
    sw = torch.ones(len(yt)) if sample_w is None else torch.tensor(sample_w / sample_w.mean(), dtype=torch.float32)
    yt_t = torch.tensor(yt)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=EPOCHS * (len(yt) // 512 + 1))
    lossf = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.05, reduction='none')
    for ep in range(EPOCHS):
        model.train(); perm = torch.randperm(len(yt))
        for i in range(0, len(yt), 512):
            b = perm[i:i + 512]
            opt.zero_grad(); (lossf(model(Xt[b]), yt_t[b]) * sw[b]).mean().backward(); opt.step(); sched.step()
    model.eval()
    with torch.no_grad(): return torch.softmax(model(Xva), 1).numpy()

f = lambda P: f1_score(yva, P.argmax(1), average='macro')
t = time.time(); P0 = train_mlp(Xtr, ytr, SEED); print(f'база:                {f(P0):.4f}  ({time.time()-t:.0f} c)', flush=True)
str_ = s[tr]; w = np.clip(str_ / (1 - str_), 0.05, 20)
P_iw = train_mlp(Xtr, ytr, SEED, w); print(f'веса важности:       {f(P_iw):.4f}', flush=True)
for conf in [0.9, 0.7]:
    sure = P0.max(1) >= conf
    Xpl = torch.cat([Xtr, Xva[torch.tensor(sure)]]); ypl = np.r_[ytr, P0.argmax(1)[sure]]
    P_pl = train_mlp(Xpl, ypl, SEED)
    print(f'самообучение p>={conf}: {f(P_pl):.4f}  (псевдометок {sure.sum()} из {len(yva)}, их точность {(P0.argmax(1)[sure] == yva[sure]).mean():.3f})', flush=True)
P1 = train_mlp(Xtr, ytr, 1); P2 = train_mlp(Xtr, ytr, 2)
print(f'ансамбль 3 сидов:    {f((P0 + P1 + P2) / 3):.4f}  (отдельно {f(P1):.4f}, {f(P2):.4f})', flush=True)
