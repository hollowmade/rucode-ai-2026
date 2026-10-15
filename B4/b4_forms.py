# Подбор формы вклада каждого числового признака в логит: drop / lin / log / quad / spline(3,2). Жадный покоординатный спуск по CV log-loss
import json
from b_common import *
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import SplineTransformer, StandardScaler, OneHotEncoder
from sklearn.metrics import log_loss
BASE = ['income_per_family_member', 'loan_to_income', 'financial_activity', 'age_to_income']

def basis(x_tr, x_te, form):
    if form == 'drop': return np.zeros((len(x_tr), 0)), np.zeros((len(x_te), 0))
    if form == 'log': x_tr, x_te = np.log1p(np.maximum(x_tr, 0)), np.log1p(np.maximum(x_te, 0))
    mu, sd = x_tr.mean(), x_tr.std() + 1e-9; a, b = (x_tr - mu) / sd, (x_te - mu) / sd
    if form in ('lin', 'log'): return a[:, None], b[:, None]
    if form == 'quad': return np.c_[a, a ** 2], np.c_[b, b ** 2]
    s = SplineTransformer(n_knots=3, degree=2, knots='quantile').fit(a[:, None]); return s.transform(a[:, None]), s.transform(b[:, None])

def design(Xa, Xb, forms):
    A, B = [], []
    for c, f in forms.items():
        u, v = basis(Xa[c].values.astype(float), Xb[c].values.astype(float), f); A.append(u); B.append(v)
    oh = OneHotEncoder(handle_unknown='ignore', sparse_output=False).fit(Xa[T.CAT_COLS])
    A.append(oh.transform(Xa[T.CAT_COLS])); B.append(oh.transform(Xb[T.CAT_COLS]))
    return np.hstack(A), np.hstack(B)

# Фиксированные фолды с готовым препроцессингом (одно разбиение для поиска)
PRE = {}
def folds_data(si):
    if si not in PRE:
        PRE[si] = []
        for a, b in SPLITS[si]:
            med = tr.iloc[a].credit_score.median()
            PRE[si].append((T.preprocess(tr.iloc[a], med).drop(columns=BASE), T.preprocess(tr.iloc[b], med).drop(columns=BASE), a, b))
    return PRE[si]

def cv_ll(forms, C=3.0, splits=(0,), ret=False):
    lls, Ps = [], []
    for si in splits:
        p = np.zeros(len(y))
        for Xa, Xb, a, b in folds_data(si):
            A, B = design(Xa, Xb, forms); s = StandardScaler().fit(A)
            p[b] = LogisticRegression(C=C, max_iter=5000).fit(s.transform(A), y[a]).predict_proba(s.transform(B))[:, 1]
        lls.append(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))); Ps.append(p)
    return (np.mean(lls), Ps) if ret else np.mean(lls)

if __name__ == '__main__':
    num = [c for c in folds_data(0)[0][0].columns if c not in T.CAT_COLS]
    forms = {c: 'spline' for c in num}
    best = cv_ll(forms); print('старт (все сплайны) %.5f' % best, flush=True)
    for it in range(2):
        for c in num:
            if c.endswith('_na'): opts = ['drop', 'lin']
            else: opts = ['drop', 'lin', 'log', 'quad', 'spline']
            res = {}
            for o in opts:
                f2 = dict(forms); f2[c] = o; res[o] = cv_ll(f2)
            o = min(res, key=res.get)
            if res[o] < best - 1e-5: forms[c] = o; best = res[o]
            print('  %-34s -> %-6s %.5f   (%s)' % (c, forms[c], best, ' '.join('%s:%.4f' % kv for kv in res.items())), flush=True)
        print('проход %d: %.5f' % (it + 1, best), flush=True)
    json.dump(forms, open('forms.json', 'w'), ensure_ascii=False, indent=1)
    ll, P = cv_ll(forms, splits=(0, 1, 2), ret=True); F = f1s(P)
    print('ИТОГ 3×5 CV: log-loss %.4f  F1 %.4f (%s)' % (ll, F.mean(), ' '.join('%.4f' % v for v in F)))
