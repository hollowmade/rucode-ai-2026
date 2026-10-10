# Adversarial validation: для каждой реплики train — насколько она похожа на тест.
# Топ-20% самых "тестовых" реплик train -> валидация, похожая на тест.
from common import *
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
d = np.load(DATA + 'train.npz'); X = d['embeddings']; y = d['targets']
Xte = np.load(DATA + 'public_test.npz')['embeddings']
mu, sd = X.mean(0), X.std(0) + 1e-6
pca = PCA(256, random_state=SEED).fit((X[::4] - mu) / sd)
Z, Zte = pca.transform((X - mu) / sd), pca.transform((Xte - mu) / sd)
Za = np.vstack([Z, Zte]); ya = np.r_[np.zeros(len(Z)), np.ones(len(Zte))]
p = np.zeros(len(Za))
for tr, va in StratifiedKFold(5, shuffle=True, random_state=SEED).split(Za, ya):
    p[va] = LogisticRegression(max_iter=1000, C=1, class_weight='balanced').fit(Za[tr], ya[tr]).predict_proba(Za[va])[:, 1]
print(f'adversarial AUC (PCA256): {roc_auc_score(ya, p):.3f}')
s = p[:len(Z)]
np.save('adv_score_train.npy', s)
val = s >= np.quantile(s, 0.8)
print('валидация "как тест": классы', dict(zip(*np.unique(y[val], return_counts=True))))
print('остальное:            классы', dict(zip(*np.unique(y[~val], return_counts=True))))
