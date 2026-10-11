import sys, os, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore'); sys.stdout.reconfigure(encoding='utf-8')
exec(open('d_probe2.py', encoding='utf-8').read().split("P = {}")[0])
save('cb_d6', mk_cb(6, 2000, 0.03)(X, y, Xte))
