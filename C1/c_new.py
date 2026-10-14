# Новые компоненты для смеси C: LR на кэшированных признаках (pa150), ранговое добавление к финалу 98.62
import os, sys
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
sys.stdout.reconfigure(encoding='utf-8')
from train import keep_pa150

final = pd.read_csv('submission_seed_42.csv')            # финал 98.62: score = Σ w·rank/n / 18
W = 18.0

def component(cache, C, cols=None):
    meta = pd.read_csv(f'{cache}/train_full_meta.csv'); Xtr = np.load(f'{cache}/train_full_feats.npy')
    Xte = np.load(f'{cache}/public_test_feats.npy'); idx = pd.read_csv(f'{cache}/public_test_idx.csv').idx
    if cols is not None: Xtr, Xte = Xtr[:, cols], Xte[:, cols]
    y = (meta.label == 'spoof').astype(int).values; keep = keep_pa150(meta)
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000, class_weight='balanced')).fit(Xtr[keep], y[keep])
    p = pd.Series(clf.predict_proba(Xte)[:, 1], index=idx).reindex(final.idx).values
    assert not np.isnan(p).any()
    return rankdata(p) / len(p)

def save(name, s):
    os.makedirs(f'probe/{name}', exist_ok=True)
    pd.DataFrame({'idx': final.idx, 'score': s}).to_csv(f'probe/{name}/submission_seed_42.csv', index=False)

if __name__ == '__main__':
    from scipy.stats import spearmanr
    for C in [0.001, 0.0003]:
        r = component('cache_phase2', C)
        print('phase2 C=%g: корреляция рангов с финалом %.3f' % (C, spearmanr(r, final.score)[0]))
        for w in [2, 3]:
            save(f'final+phase2_C{C}_x{w}', (W * final.score.values + w * r) / (W + w))
    print('пробы сохранены')
