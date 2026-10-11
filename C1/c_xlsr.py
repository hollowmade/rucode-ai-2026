# XLS-R: LR по слоям, проверка leave-one-attack-out + файлы ответов на тест для лучших слоёв
import sys
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
sys.stdout.reconfigure(encoding='utf-8')
F = np.load('cache_xlsr/train_feats.npy').astype(np.float32); meta = pd.read_csv('cache_xlsr/train_meta.csv')
T = np.load('cache_xlsr/public_test_feats.npy').astype(np.float32)
y = (meta.label == 'spoof').values.astype(int); attacks = sorted(meta.attack[meta.attack != '-'].unique())
bona = np.where(y == 0)[0]; bf = np.full(len(y), -1)
for k, (_, te) in enumerate(GroupKFold(6).split(bona, groups=meta.speaker.values[bona])): bf[bona[te]] = k
mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=3000, class_weight='balanced'))
for layer in range(0, F.shape[1], 2):
    aucs = []
    for k, a in enumerate(attacks):
        te = (meta.attack.values == a) | (bf == k)
        aucs.append(roc_auc_score(y[te], mk().fit(F[~te, layer], y[~te]).predict_proba(F[te, layer])[:, 1]))
    s = mk().fit(F[:, layer], y).predict_proba(T[:, layer])[:, 1]
    print(f'слой {layer:2d}: LOAO {np.mean(aucs):.4f} (A04 {aucs[3]:.3f}, A06 {aucs[5]:.3f}); на тесте доля spoof>0.5 = {(s > 0.5).mean():.3f}', flush=True)
    np.save(f'cache_xlsr/test_score_layer{layer}.npy', s)
