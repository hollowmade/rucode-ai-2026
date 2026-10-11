import sys, os, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore'); sys.stdout.reconfigure(encoding='utf-8')
exec(open('d_probe2.py', encoding='utf-8').read().split("P = {}")[0])
save('lgb_lr0.01_n700', mk_lgb(100, 0.01, 700)(X, y, Xte))
save('lgb_lr0.01_n500', mk_lgb(100, 0.01, 500)(X, y, Xte))
save('lgb_n1000_5seeds', np.mean([mk_lgb(100, 0.01, 1000, seed=s)(X, y, Xte) for s in [42, 1, 2, 3, 4]], 0))
