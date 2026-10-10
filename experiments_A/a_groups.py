# Псевдо-дикторы: кластеры эмбеддингов (PCA128 + KMeans). Валидация по непересекающимся кластерам.
from common import *
from sklearn.decomposition import PCA
from sklearn.cluster import MiniBatchKMeans
from sklearn.model_selection import GroupShuffleSplit
d = np.load(DATA + 'train.npz'); X = d['embeddings']; classes, y = np.unique(d['targets'], return_inverse=True)
Xte = np.load(DATA + 'public_test.npz')['embeddings']
mu, sd = X.mean(0), X.std(0) + 1e-6
pca = PCA(128, random_state=SEED).fit((X[::4] - mu) / sd)
Z, Zte = pca.transform((X - mu) / sd), pca.transform((Xte - mu) / sd)
for K in [200, 1000]:
    km = MiniBatchKMeans(K, random_state=SEED, batch_size=4096, n_init=3).fit(Z)
    g = km.labels_; gte = km.predict(Zte)
    # насколько кластер "чистый" по классу: если кластеры = дикторы, а не эмоции, чистота низкая
    purity = sum(np.bincount(y[g == c]).max() for c in range(K)) / len(y)
    dist_tr = np.linalg.norm(Z - km.cluster_centers_[g], axis=1).mean()
    dist_te = np.linalg.norm(Zte - km.cluster_centers_[gte], axis=1).mean()
    print(f'K={K}: чистота по классу {purity:.3f}; расстояние до центра train {dist_tr:.2f}, test {dist_te:.2f}', flush=True)
    np.save(f'groups_{K}.npy', g)
