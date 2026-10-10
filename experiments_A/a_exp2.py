# MLP на эмбеддингах: скрытый слой, dropout, взвешенная по классам функция потерь
# Запуск: python a_exp2.py HIDDEN DROPOUT EPOCHS  (например 512 0.3 30)
from common import *
import torch, torch.nn as nn
torch.manual_seed(SEED); np.random.seed(SEED)
torch.set_num_threads(12)
HID = int(sys.argv[1]) if len(sys.argv) > 1 else 512
DROP = float(sys.argv[2]) if len(sys.argv) > 2 else 0.3
EPOCHS = int(sys.argv[3]) if len(sys.argv) > 3 else 30
Xtr, Xva, ytr, yva, classes = load()
mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
Xtr_t = torch.tensor((Xtr - mu) / sd); Xva_t = torch.tensor((Xva - mu) / sd)
ytr_t = torch.tensor(ytr)
w = torch.tensor(len(ytr) / (len(classes) * np.bincount(ytr)), dtype=torch.float32)
layers = [nn.Dropout(0.2)]
if HID > 0:
    layers += [nn.Linear(2048, HID), nn.BatchNorm1d(HID), nn.GELU(), nn.Dropout(DROP), nn.Linear(HID, 4)]
else:
    layers += [nn.Linear(2048, 4)]
model = nn.Sequential(*layers)
print(f'MLP hidden={HID} dropout={DROP}: параметров {sum(p.numel() for p in model.parameters()):,}', flush=True)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=EPOCHS * (len(ytr) // 512 + 1))
lossf = nn.CrossEntropyLoss(weight=w, label_smoothing=0.05)
best = (0, 0)
for ep in range(EPOCHS):
    t = time.time(); model.train()
    perm = torch.randperm(len(ytr))
    for i in range(0, len(ytr), 512):
        b = perm[i:i + 512]
        opt.zero_grad(); loss = lossf(model(Xtr_t[b]), ytr_t[b]); loss.backward(); opt.step(); sched.step()
    model.eval()
    with torch.no_grad(): logits = model(Xva_t)
    s = f1_score(yva, logits.argmax(1).numpy(), average='macro')
    if s > best[0]: best = (s, ep + 1); np.save(f'logits_mlp_{HID}.npy', logits.numpy())
    print(f'  эпоха {ep + 1:2d}: macro-F1 {s:.4f}  ({time.time() - t:.0f} c)', flush=True)
print(f'ЛУЧШЕЕ: {best[0]:.4f} на эпохе {best[1]}')
