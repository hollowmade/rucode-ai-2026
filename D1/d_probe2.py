import sys, os, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore'); sys.stdout.reconfigure(encoding='utf-8')
exec(open('d_exp3.py', encoding='utf-8').read().split("mode = sys.argv[1]")[0])
te = pd.read_csv('hard_test.csv'); Xte = prep(te)
def save(name, p):
    os.makedirs(f'probe/{name}', exist_ok=True)
    pd.DataFrame({'customer_id': te.customer_id, 'protection_score': np.round(np.clip(p, 0, 100), 4)}).to_csv(f'probe/{name}/submission_seed_42.csv', index=False)
    print(name, 'готов', flush=True); return np.clip(p, 0, 100)
P = {}
P['lgb_n2000'] = save('lgb_lr0.01_n2000', mk_lgb(100, 0.01, 2000)(X, y, Xte))
P['lgb_n1000'] = save('lgb_lr0.01_n1000', mk_lgb(100, 0.01, 1000)(X, y, Xte))
P['lgb_5seeds'] = save('lgb_n2000_5seeds', np.mean([mk_lgb(100, 0.01, 2000, seed=s)(X, y, Xte) for s in [42, 1, 2, 3, 4]], 0))
np.save('probe/test_preds.npy', np.vstack(list(P.values())))
