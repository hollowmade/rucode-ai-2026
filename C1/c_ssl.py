"""
LR (C=0.1) по слоям признаков другого претрейна -> файлы ответов probe/<модель>_L<слой>.
    python c_ssl.py whisper 0,1,2,4,6
    python c_ssl.py mms 0,1,2
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.stdout.reconfigure(encoding='utf-8')
name, layers = sys.argv[1], [int(v) for v in sys.argv[2].split(',')]
c = f'cache_{name}/'
F = np.load(c + 'train_feats.npy').astype(np.float32)
T = np.load(c + 'public_test_feats.npy').astype(np.float32)
y = (pd.read_csv(c + 'train_meta.csv').label == 'spoof').astype(int).values
idx = pd.read_csv(c + 'public_test_idx.csv').idx
samp = pd.read_csv('public_sample_submission.csv')
for layer in layers:
    m = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000, class_weight='balanced'))
    s = m.fit(F[:, layer], y).predict_proba(T[:, layer])[:, 1]
    out = f'probe/{name}_L{layer}'
    os.makedirs(out, exist_ok=True)
    pd.DataFrame({'idx': idx, 'score': s}).set_index('idx').loc[samp.idx].reset_index().to_csv(f'{out}/submission_seed_42.csv', index=False)
    print(f'{name} слой {layer:2d}: готов', flush=True)
