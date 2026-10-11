import sys, os, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore'); sys.stdout.reconfigure(encoding='utf-8')
src = open('d_exp4.py', encoding='utf-8').read()
exec(src.split("for k in [10, 15, 20, 30]:")[0])
top20 = list(imp.index[:20])
report('топ-20 + extra_trees n2000', oof_of(mk(extra=True, n=2000), top20))
report('топ-20 + extra_trees n3000', oof_of(mk(extra=True, n=3000), top20))
te = pd.read_csv('hard_test.csv'); Xte = prep(te)
def save(name, f, cols=None):
    Xt, Xv = (X, Xte) if cols is None else (X[cols], Xte[cols])
    p = np.clip(f(Xt, y, Xv), 0, 100); os.makedirs(f'probe/{name}', exist_ok=True)
    pd.DataFrame({'customer_id': te.customer_id, 'protection_score': np.round(p, 4)}).to_csv(f'probe/{name}/submission_seed_42.csv', index=False)
    print(name, 'готов', flush=True)
save('top20', mk(), top20)
save('extra_n2000', mk(extra=True, n=2000))
save('top20_extra_n2000', mk(extra=True, n=2000), top20)
pd.Series(top20).to_csv('top20.csv', index=False)
