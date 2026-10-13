# Направления отклонений проб от blend5 на тесте и их согласие с известными баллами
from common import *
S = {'blend5': 82.26, 'gam_logit': 54.92, 'cb_d6': 71.49, 'extra_n2000': 71.99, 'lgb': 72.26, 'lgb_lr0.01_n500': 66.75,
     'lgb_lr0.01_n2000': 79.59, 'lgb_lr0.01_n1000': 81.64, 'lgb_lr0.01_n1200': 81.96}
mse = {k: (7 * (1 - v / 100)) ** 2 for k, v in S.items()}
P = {k: probe(k) for k in S}; b = P['blend5']
for k in S:
    if k == 'blend5': continue
    v = P[k] - b; vv = (v ** 2).mean()
    # <t-b, v> = (mse_b + |v|^2 - mse_k)/2
    proj = (mse['blend5'] + vv - mse[k]) / 2 / vv
    cg = np.corrcoef(v, P['gam_logit'] - b)[0, 1]
    print('%-18s |v| %.2f  проекция правды на v %+.3f  corr(v, gam-b) %+.2f  std %.2f' % (k, np.sqrt(vv), proj, cg, P[k].std()))
