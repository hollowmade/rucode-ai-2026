import sys, os, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore'); sys.stdout.reconfigure(encoding='utf-8')
exec(open('d_exp1.py', encoding='utf-8').read().split('res = {}')[0])
te = pd.read_csv('hard_test.csv'); Xte = prep(te)
for name, f, tf in [('lgb', lgbm, False), ('gam_logit', gam(4), True)]:
    p = f(X, logit(y) if tf else y, Xte); p = np.clip(expit(p) if tf else p, 0, 100)
    os.makedirs(f'probe/{name}', exist_ok=True)
    pd.DataFrame({'customer_id': te.customer_id, 'protection_score': np.round(p, 4)}).to_csv(f'probe/{name}/submission_seed_42.csv', index=False)
    print(name, 'готов, среднее %.2f' % p.mean(), flush=True)
