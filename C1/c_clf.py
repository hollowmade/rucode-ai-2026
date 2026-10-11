# Другие классификаторы на слое 1 XLS-R (среднее), подвыборка 6780 записей
import sys, os
import numpy as np, pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
sys.stdout.reconfigure(encoding='utf-8')
F = np.load('cache_xlsr/train_feats.npy').astype(np.float32)[:, 1]; meta = pd.read_csv('cache_xlsr/train_meta.csv')
T = np.load('cache_xlsr/public_test_feats.npy').astype(np.float32)[:, 1]
y = (meta.label == 'spoof').astype(int).values
idx = pd.read_csv('cache_xlsr/public_test_idx.csv').idx; samp = pd.read_csv('public_sample_submission.csv')
for name, m in [('L1_LDA', make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto'))),
                ('L1_SVM', make_pipeline(StandardScaler(), LinearSVC(C=0.001, class_weight='balanced', max_iter=20000)))]:
    m.fit(F, y)
    s = m.decision_function(T)
    os.makedirs(f'probe/{name}', exist_ok=True)
    pd.DataFrame({'idx': idx, 'score': s}).set_index('idx').loc[samp.idx].reset_index().to_csv(f'probe/{name}/submission_seed_42.csv', index=False)
    print(name, 'готов, доля > 0:', round(float((s > 0).mean()), 3), flush=True)
