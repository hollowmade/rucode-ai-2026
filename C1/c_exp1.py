"""
Эксперимент: какие слои WavLM лучше обобщаются на НЕВИДАННЫЕ атаки.
Проверка leave-one-attack-out: обучение на 5 атаках, тест на 6-й. Настоящие записи делятся
по дикторам (GroupKFold), чтобы голос одного человека не попал и в обучение, и в проверку.
"""
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.stdout.reconfigure(encoding='utf-8')
F = np.load('cache_gpu/train_feats.npy').astype(np.float32)      # [N, 13, 1536]
meta = pd.read_csv('cache_gpu/train_meta.csv')
y = (meta.label == 'spoof').values.astype(int)
attacks = sorted(meta.attack[meta.attack != '-'].unique())
bona = np.where(y == 0)[0]
bona_fold = np.zeros(len(y), int) - 1
for k, (_, te) in enumerate(GroupKFold(len(attacks)).split(bona, groups=meta.speaker.values[bona])):
    bona_fold[bona[te]] = k


def loao(X, C=0.1):
    aucs = []
    for k, a in enumerate(attacks):
        test = (meta.attack.values == a) | (bona_fold == k)
        train = ~test & ~((meta.attack.values != '-') & (meta.attack.values == a))
        m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000, class_weight='balanced'))
        m.fit(X[train], y[train])
        aucs.append(roc_auc_score(y[test], m.predict_proba(X[test])[:, 1]))
    return np.array(aucs)


mode = sys.argv[1] if len(sys.argv) > 1 else 'layers'
if mode == 'layers':
    for layer in range(F.shape[1]):
        a = loao(F[:, layer, :768])   # только mean — быстрее
        print(f'слой {layer:2d}: AUC на невиданной атаке {a.mean():.4f}  по атакам ' + ' '.join(f'{v:.3f}' for v in a), flush=True)
else:
    layers = [int(v) for v in sys.argv[2].split(',')]
    for C in [0.01, 0.1, 1]:
        for part, sl in [('mean', slice(0, 768)), ('mean+std', slice(0, 1536))]:
            X = F[:, layers, sl].reshape(len(F), -1)
            a = loao(X, C)
            print(f'слои {layers} {part} C={C}: AUC {a.mean():.4f}  по атакам ' + ' '.join(f'{v:.3f}' for v in a), flush=True)
