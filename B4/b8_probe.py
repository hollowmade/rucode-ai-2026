# Пробы B: новый GAM на всём train -> публичный тест
import json, os
from b5_inter import *
def full_gam(pairs, C=3.0):
    med = tr.credit_score.median()
    Xa = T.preprocess(tr, med).drop(columns=BASE); Xb = T.preprocess(te, med).drop(columns=BASE)
    A, B = design_i(Xa, Xb, forms, pairs); s = StandardScaler().fit(A)
    return LogisticRegression(C=C, max_iter=5000).fit(s.transform(A), y).predict_proba(s.transform(B))[:, 1]
def save(name, p, thr=0.5):
    os.makedirs(f'probe/{name}', exist_ok=True)
    pd.DataFrame({'customer_id': te.customer_id, 'accepted': (p >= thr).astype(int)}).to_csv(f'probe/{name}/submission_seed_42.csv', index=False)
    b = pd.read_csv('../B3_1/submission_seed_42.csv').accepted.values
    print(f'{name}: доля 1 {(p >= thr).mean():.3f}, отличается от B3_1 в {((p >= thr).astype(int) != b).sum()} строках')
if __name__ == '__main__':
    for f, n in [('pairs.json', 'gam_forms_p8'), ('pairs20.json', 'gam_forms_p15')]:
        save(n, full_gam([tuple(p) for p in json.load(open(f))]))
