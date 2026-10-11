# LR на признаках свёрточного блока и ранних слоёв (mean / mean+std) -> файлы ответов
import sys, os
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
sys.stdout.reconfigure(encoding='utf-8')
C = 'cache_cnn/'
meta = pd.read_csv(C + 'train_meta.csv'); y = (meta.label == 'spoof').astype(int).values
cnn, hid = np.load(C + 'train_cnn.npy').astype(np.float32), np.load(C + 'train_hid.npy').astype(np.float32)
tcnn, thid = np.load(C + 'public_test_cnn.npy').astype(np.float32), np.load(C + 'public_test_hid.npy').astype(np.float32)
idx = pd.read_csv(C + 'public_test_idx.csv').idx; samp = pd.read_csv('public_sample_submission.csv')
V = {
    'cnn_mean':       (cnn[:, :512], tcnn[:, :512]),
    'cnn_meanstd':    (cnn, tcnn),
    'L1_meanstd':     (hid[:, 1], thid[:, 1]),
    'L0_meanstd':     (hid[:, 0], thid[:, 0]),
    'cnn+L1_meanstd': (np.hstack([cnn, hid[:, 1]]), np.hstack([tcnn, thid[:, 1]])),
}
for name, (X, Xt) in V.items():
    s = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000, class_weight='balanced')).fit(X, y).predict_proba(Xt)[:, 1]
    os.makedirs(f'probe/{name}', exist_ok=True)
    pd.DataFrame({'idx': idx, 'score': s}).set_index('idx').loc[samp.idx].reset_index().to_csv(f'probe/{name}/submission_seed_42.csv', index=False)
    print(f'{name:16s} доля spoof>0.5 на тесте {(s > 0.5).mean():.3f}', flush=True)
