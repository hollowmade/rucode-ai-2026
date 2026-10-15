# Жадный поиск попарных взаимодействий (произведение стандартизированных признаков) поверх подобранных форм
import json, itertools
from b4_forms import *
forms = json.load(open('forms.json', encoding='utf-8'))
NUMI = ['age', 'monthly_income', 'children', 'years_with_bank', 'number_of_bank_products', 'credit_score', 'online_payments_share',
        'mobile_app_usage', 'smartphone_price', 'smartphone_age_months', 'marketing_contacts_last_year', 'previous_campaign_response',
        'previous_insurance', 'insurance_claims', 'owns_car', 'has_credit']
_design = design
def design_i(Xa, Xb, forms, pairs):
    A, B = _design(Xa, Xb, forms)
    for c1, c2 in pairs:
        u = []
        for X in (Xa, Xb):
            z1 = (X[c1].values - Xa[c1].mean()) / (Xa[c1].std() + 1e-9); z2 = (X[c2].values - Xa[c2].mean()) / (Xa[c2].std() + 1e-9); u.append(z1 * z2)
        A = np.c_[A, u[0]]; B = np.c_[B, u[1]]
    return A, B
def cv_ll_i(pairs, C=3.0, splits=(0,), ret=False):
    lls, Ps = [], []
    for si in splits:
        p = np.zeros(len(y))
        for Xa, Xb, a, b in folds_data(si):
            A, B = design_i(Xa, Xb, forms, pairs); s = StandardScaler().fit(A)
            p[b] = LogisticRegression(C=C, max_iter=5000).fit(s.transform(A), y[a]).predict_proba(s.transform(B))[:, 1]
        lls.append(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))); Ps.append(p)
    return (np.mean(lls), Ps) if ret else np.mean(lls)
if __name__ == '__main__':
    pairs = []; best = cv_ll_i(pairs); print('старт %.5f' % best, flush=True)
    cand = list(itertools.combinations(NUMI, 2))
    for step in range(8):
        res = {pc: cv_ll_i(pairs + [pc]) for pc in cand if pc not in pairs}
        pc = min(res, key=res.get); top = sorted(res.items(), key=lambda kv: kv[1])[:3]
        print('шаг %d: лучшие %s' % (step + 1, ', '.join('%s×%s %.5f' % (a, b, v) for (a, b), v in top)), flush=True)
        if res[pc] > best - 2e-4: print('прирост мал — стоп'); break
        pairs.append(pc); best = res[pc]
    json.dump(pairs, open('pairs.json', 'w'))
    ll, P = cv_ll_i(pairs, splits=(0, 1, 2), ret=True); F = f1s(P)
    print('ИТОГ 3×5 CV: взаимодействий %d, log-loss %.4f  F1 %.4f (%s)' % (len(pairs), ll, F.mean(), ' '.join('%.4f' % v for v in F)))
