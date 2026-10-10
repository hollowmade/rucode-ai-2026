# MLP (как A1) с валидацией по непересекающимся кластерам-"дикторам"
# Запуск: python a_exp5.py K EPOCHS [HIDDEN DROPOUT WD INPUT_DROP]
from common import *
import torch, torch.nn as nn
from sklearn.model_selection import GroupShuffleSplit
K, EPOCHS = int(sys.argv[1]), int(sys.argv[2])
HID = int(sys.argv[3]) if len(sys.argv) > 3 else 1024
DROP = float(sys.argv[4]) if len(sys.argv) > 4 else 0.4
WD = float(sys.argv[5]) if len(sys.argv) > 5 else 1e-2
IDROP = float(sys.argv[6]) if len(sys.argv) > 6 else 0.2
torch.manual_seed(SEED); np.random.seed(SEED); torch.set_num_threads(12)
d = np.load(DATA + 'train.npz'); X = d['embeddings']; classes, y = np.unique(d['targets'], return_inverse=True)
g = np.load(f'groups_{K}.npy')
tr, va = next(GroupShuffleSplit(1, test_size=0.2, random_state=SEED).split(X, y, g))
mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
Xtr_t, Xva_t, ytr_t = torch.tensor((X[tr] - mu) / sd), torch.tensor((X[va] - mu) / sd), torch.tensor(y[tr])
yva = y[va]
cw = torch.tensor(len(tr) / (4 * np.bincount(y[tr])), dtype=torch.float32)
layers = [nn.Dropout(IDROP)] + ([nn.Linear(2048, HID), nn.BatchNorm1d(HID), nn.GELU(), nn.Dropout(DROP), nn.Linear(HID, 4)] if HID else [nn.Linear(2048, 4)])
model = nn.Sequential(*layers)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=WD)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=EPOCHS * (len(tr) // 512 + 1))
lossf = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.05)
tag = f'K={K} hid={HID} drop={DROP} wd={WD} idrop={IDROP}'
for ep in range(EPOCHS):
    model.train(); perm = torch.randperm(len(tr))
    for i in range(0, len(tr), 512):
        b = perm[i:i + 512]
        opt.zero_grad(); lossf(model(Xtr_t[b]), ytr_t[b]).backward(); opt.step(); sched.step()
    if (ep + 1) % 5 == 0 or ep + 1 == EPOCHS:
        model.eval()
        with torch.no_grad(): lg = model(Xva_t)
        print(f'  {tag} эпоха {ep + 1}: macro-F1 по кластерам = {f1_score(yva, lg.argmax(1).numpy(), average="macro"):.4f}', flush=True)
