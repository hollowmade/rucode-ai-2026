# Варианты ответа по готовым весам A1 без переобучения (проверяются отправкой в Контест)
import sys, os; sys.path.insert(0, '../A1'); sys.stdout.reconfigure(encoding='utf-8')
import numpy as np, torch
from train import make_model
saved = torch.load('../A1/weights/model.pt', weights_only=False); classes = np.array(saved['classes'])
m = make_model(2048, 4); m.load_state_dict(saved['state_dict']); m.eval()
Xte = np.load('../Task_A_MTS/A_public/public_test.npz')['embeddings'].astype(np.float32)
def logits(Z):
    with torch.no_grad(): return m(torch.tensor(Z)).numpy()
L_base = logits((Xte - saved['mu']) / saved['sd'])
L_dn = logits((Xte - Xte.mean(0)) / (Xte.std(0) + 1e-6))
L_mc = logits((Xte - Xte.mean(0)) / saved['sd'])          # только сдвиг среднего, масштаб train
os.makedirs('probe', exist_ok=True)
def save(name, L):
    p = classes[L.argmax(1)]
    np.savez(f'probe/{name}.npz', embeddings=Xte, targets=p)
    u, c = np.unique(p, return_counts=True)
    print(f'{name:22s} отличий от A1: {(p != classes[L_base.argmax(1)]).sum():4d}   доли: ' +
          ', '.join(f'{k} {v / len(p):.2f}' for k, v in zip(u, c)))
save('A1', L_base); save('dnorm', L_dn); save('meancenter', L_mc)
for b in [0.5, 1.0]:
    L = L_base.copy(); L[:, 1] += b; save(f'neutral+{b}', L)
L = L_dn.copy(); L[:, 1] += 0.5; save('dnorm_neutral+0.5', L)
print('сдвиг средних теста от train (в стд):', np.abs((Xte.mean(0) - saved['mu']) / saved['sd']).mean().round(3),
      ' отношение стд test/train:', (Xte.std(0) / saved['sd']).mean().round(3))
