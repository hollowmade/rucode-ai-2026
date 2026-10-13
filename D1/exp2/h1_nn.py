# Коррелирует ли шум у похожих клиентов: остатки OOF у ближайших соседей
from common import *
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
o = np.clip(np.load('oof_lgb_raw_n1000.npy'), 0, 100); r = y - o
num = [c for c in X.columns if c not in CATS]
def nn_corr(cols, k=5, w=None):
    Z = StandardScaler().fit_transform(X[cols].astype(float)) * (1 if w is None else w)
    nb = NearestNeighbors(n_neighbors=k + 1).fit(Z); _, I = nb.kneighbors(Z)
    rn = r[I[:, 1:]].mean(1); return np.corrcoef(r, rn)[0, 1]
top = ['insurance_products', 'cyber_protection', 'digital_behavior_score', 'two_factor_auth', 'password_manager', 'internet_activity',
       'mobile_app_usage', 'security_training', 'identity_protection', 'active_policies', 'online_payments_ratio', 'marketing_response']
print('соседи по топ-12 признакам: corr(r, средн. r соседей) %.4f' % nn_corr(top))
print('соседи по всем числовым:     %.4f' % nn_corr(num))
rng = np.random.default_rng(0); r_perm = r.copy()
print('для сравнения — случайные «соседи»: %.4f' % np.corrcoef(r, rng.permutation(r))[0, 1])
# групповые сдвиги по категориям
for c in CATS + ['children', 'insurance_products', 'active_policies', 'bank_products']:
    g = pd.Series(r).groupby(X[c].astype(str).values); s = g.agg(['mean', 'count'])
    chi = ((s['mean'] ** 2) * s['count']).sum() / r.var(); print('%-20s групп %2d  хи2 %.1f (ожид. ~%d)' % (c, len(s), chi, len(s) - 1))
