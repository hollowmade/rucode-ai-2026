# MLP на валидации "как тест" (топ-20% по adversarial score)
# Запуск: python a_exp4.py VARIANT EPOCHS
#   base   — как A1
#   dnorm  — валидация стандартизуется по своим собственным среднему/стд (доменная нормализация)
#   iw     — веса важности p/(1-p) из adversarial score при обучении
from common import *
import torch, torch.nn as nn
VARIANT = sys.argv[1]; EPOCHS = int(sys.argv[2])
torch.manual_seed(SEED); np.random.seed(SEED); torch.set_num_threads(12)
d = np.load(DATA + 'train.npz'); X = d['embeddings']; classes, y = np.unique(d['targets'], return_inverse=True)
s = np.load('adv_score_train.npy'); val = s >= np.quantile(s, 0.8)
Xtr, ytr, Xva, yva, str_ = X[~val], y[~val], X[val], y[val], s[~val]
mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
Xtr_t = torch.tensor((Xtr - mu) / sd)
Xva_t = torch.tensor((Xva - Xva.mean(0)) / (Xva.std(0) + 1e-6) if VARIANT == 'dnorm' else (Xva - mu) / sd)
ytr_t = torch.tensor(ytr)
cw = torch.tensor(len(ytr) / (4 * np.bincount(ytr)), dtype=torch.float32)
iw = torch.tensor(np.clip(str_ / (1 - str_), 0.1, 10) if VARIANT == 'iw' else np.ones(len(ytr)), dtype=torch.float32)
iw = iw / iw.mean()
model = nn.Sequential(nn.Dropout(0.2), nn.Linear(2048, 1024), nn.BatchNorm1d(1024), nn.GELU(), nn.Dropout(0.4), nn.Linear(1024, 4))
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=EPOCHS * (len(ytr) // 512 + 1))
lossf = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.05, reduction='none')
for ep in range(EPOCHS):
    model.train(); perm = torch.randperm(len(ytr))
    for i in range(0, len(ytr), 512):
        b = perm[i:i + 512]
        opt.zero_grad(); (lossf(model(Xtr_t[b]), ytr_t[b]) * iw[b]).mean().backward(); opt.step(); sched.step()
    if (ep + 1) % 5 == 0 or ep + 1 == EPOCHS:
        model.eval()
        with torch.no_grad(): lg = model(Xva_t)
        print(f'  {VARIANT} эпоха {ep + 1}: macro-F1 "как тест" = {f1_score(yva, lg.argmax(1).numpy(), average="macro"):.4f}', flush=True)
np.save(f'logits_adv_{VARIANT}.npy', lg.numpy())
