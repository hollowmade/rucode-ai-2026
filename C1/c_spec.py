# LR на спектральных признаках + смеси с лучшими моделями
import os, sys
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
sys.stdout.reconfigure(encoding='utf-8')
samp = pd.read_csv('public_sample_submission.csv')


def probe(name, cache, train_part, C=0.1):
    F = np.load(f'{cache}/{train_part}_feats.npy'); T = np.load(f'{cache}/public_test_feats.npy')
    y = (pd.read_csv(f'{cache}/{train_part}_meta.csv').label == 'spoof').astype(int).values
    idx = pd.read_csv(f'{cache}/public_test_idx.csv').idx
    s = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000, class_weight='balanced')).fit(F, y).predict_proba(T)[:, 1]
    os.makedirs(f'probe/{name}', exist_ok=True)
    pd.DataFrame({'idx': idx, 'score': s}).set_index('idx').loc[samp.idx].reset_index().to_csv(f'probe/{name}/submission_seed_42.csv', index=False)
    print(name, 'готов', flush=True)


def load(n): return pd.read_csv(f'probe/{n}/submission_seed_42.csv').set_index('idx').score


def blend(name, parts):
    ix = samp.idx
    R = np.array([rankdata(load(n).loc[ix]) / len(ix) for n, _ in parts]); w = np.array([w for _, w in parts], float)
    os.makedirs(f'probe/{name}', exist_ok=True)
    pd.DataFrame({'idx': ix, 'score': (R * w[:, None]).sum(0) / w.sum()}).to_csv(f'probe/{name}/submission_seed_42.csv', index=False)
    print(name, parts, flush=True)


if __name__ == '__main__':
    XLSR = [('full_L1', 2), ('L0_meanstd', 1), ('cnn_meanstd', 1)]
    WH = [('whisper_L0', 2), ('logmel_meanstd', 1)]
    mode = sys.argv[1]
    if mode == 'a':
        probe('spec_full', 'cache_spec', 'train_full')
        probe('spec_v2', 'cache_spec_v2', 'train')
        blend('b_specfull', XLSR + WH + [('spec_full', 1)])
        blend('b_specfull_x2', XLSR + WH + [('spec_full', 2)])
        blend('b_specv2', XLSR + WH + [('spec_v2', 1)])


def probe_sub(name, cache, per_attack, C=0.1):
    """Спектр на весь-train признаках, но подделок только per_attack на каждую атаку (все настоящие)."""
    F = np.load(f'{cache}/train_full_feats.npy'); meta = pd.read_csv(f'{cache}/train_full_meta.csv')
    rng = np.random.default_rng(42); keep = list(np.where(meta.label == 'bonafide')[0])
    for a in sorted(meta.attack[meta.attack != '-'].unique()):
        ids = np.where(meta.attack == a)[0]; keep += list(rng.choice(ids, per_attack, replace=False))
    keep = np.array(sorted(keep)); y = (meta.label.values[keep] == 'spoof').astype(int)
    T = np.load(f'{cache}/public_test_feats.npy'); idx = pd.read_csv(f'{cache}/public_test_idx.csv').idx
    s = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000, class_weight='balanced')).fit(F[keep], y).predict_proba(T)[:, 1]
    os.makedirs(f'probe/{name}', exist_ok=True)
    pd.DataFrame({'idx': idx, 'score': s}).set_index('idx').loc[samp.idx].reset_index().to_csv(f'probe/{name}/submission_seed_42.csv', index=False)
    print(name, f'({len(keep)} записей)', flush=True)


def probe_cols(name, cache, cols, per_attack=150, C=0.001):
    """Спектральная модель на подмножестве признаков cols (индексы в векторе из cache)."""
    F = np.load(f'{cache}/train_full_feats.npy')[:, cols]; meta = pd.read_csv(f'{cache}/train_full_meta.csv')
    rng = np.random.default_rng(42); keep = list(np.where(meta.label == 'bonafide')[0])
    for a in sorted(meta.attack[meta.attack != '-'].unique()):
        ids = np.where(meta.attack == a)[0]; keep += list(rng.choice(ids, per_attack, replace=False))
    keep = np.array(sorted(keep)); y = (meta.label.values[keep] == 'spoof').astype(int)
    T = np.load(f'{cache}/public_test_feats.npy')[:, cols]; idx = pd.read_csv(f'{cache}/public_test_idx.csv').idx
    s = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000, class_weight='balanced')).fit(F[keep], y).predict_proba(T)[:, 1]
    os.makedirs(f'probe/{name}', exist_ok=True)
    pd.DataFrame({'idx': idx, 'score': s}).set_index('idx').loc[samp.idx].reset_index().to_csv(f'probe/{name}/submission_seed_42.csv', index=False)
    print(name, f'({len(cols)} признаков)', flush=True)
