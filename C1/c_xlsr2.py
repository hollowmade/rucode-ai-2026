# XLS-R ранние слои: по отдельности и сочетания; LOAO + файлы ответов
import sys, os
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
sys.stdout.reconfigure(encoding='utf-8')
F = np.load('cache_xlsr/train_feats.npy').astype(np.float32); meta = pd.read_csv('cache_xlsr/train_meta.csv')
T = np.load('cache_xlsr/public_test_feats.npy').astype(np.float32)
idx = pd.read_csv('cache_xlsr/public_test_idx.csv').idx; samp = pd.read_csv('public_sample_submission.csv')
y = (meta.label == 'spoof').values.astype(int); attacks = sorted(meta.attack[meta.attack != '-'].unique())
bona = np.where(y == 0)[0]; bf = np.full(len(y), -1)
for k, (_, te) in enumerate(GroupKFold(6).split(bona, groups=meta.speaker.values[bona])): bf[bona[te]] = k
mk = lambda C: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000, class_weight='balanced'))
for name, layers, C in [('L1_C1', [1], 1.), ('L0-1_C0.1', [0, 1], .1), ('L0-1_C1', [0, 1], 1.)]:
    X, Xt = F[:, layers].reshape(len(F), -1), T[:, layers].reshape(len(T), -1)
    aucs = [roc_auc_score(y[te], mk(C).fit(X[~te], y[~te]).predict_proba(X[te])[:, 1])
            for k, a in enumerate(attacks) for te in [(meta.attack.values == a) | (bf == k)]]
    s = mk(C).fit(X, y).predict_proba(Xt)[:, 1]
    os.makedirs(f'probe/xlsr_{name}', exist_ok=True)
    pd.DataFrame({'idx': idx, 'score': s}).set_index('idx').loc[samp.idx].reset_index().to_csv(f'probe/xlsr_{name}/submission_seed_42.csv', index=False)
    print(f'{name:10s} LOAO {np.mean(aucs):.4f}  тест: доля spoof>0.5 {(s > 0.5).mean():.3f}', flush=True)
