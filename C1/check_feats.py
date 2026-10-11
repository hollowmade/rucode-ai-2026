# Проверка: train.py считает признаки бит-в-бит как в кэшах экспериментов (первые 20 записей)
import glob, sys
import numpy as np, pandas as pd
import train as T
sys.stdout.reconfigure(encoding='utf-8')
m = T.load_xlsr()
meta = pd.read_csv('train_data/targets.txt', sep=' ', header=None, names=['speaker', 'file', 'x', 'attack', 'label'])
rng = np.random.default_rng(42); ref = np.load('cache_xlsr/train_full_feats.npy')
print('слой 1 (train):', all(np.array_equal(T.feat_L1(T.run(m, T.prepare(T.path_of(f), rng)), 9), ref[i, 1]) for i, f in enumerate(meta.file[:20])))
sel = pd.read_csv('cache_cnn/train_meta.csv'); rng = np.random.default_rng(42)
h, c = np.load('cache_cnn/train_hid.npy'), np.load('cache_cnn/train_cnn.npy'); r0 = r1 = True
for i, f in enumerate(sel.file[:20]):
    a, b = T.feat_L0_cnn(T.run(m, T.prepare(T.path_of(f), rng))); r0 &= np.array_equal(a, h[i, 0]); r1 &= np.array_equal(b, c[i])
print('слой 0 / cnn (train):', r0, r1)
p = sorted(glob.glob('public_test/*.wav'))[:20]
tx, th, tc = np.load('cache_xlsr/public_test_feats.npy'), np.load('cache_cnn/public_test_hid.npy'), np.load('cache_cnn/public_test_cnn.npy')
o = [T.run(m, T.prepare(q)) for q in p]
print('тест: слой 1', all(np.array_equal(T.feat_L1(x, 25), tx[i, 1]) for i, x in enumerate(o)),
      ' слой 0', all(np.array_equal(T.feat_L0_cnn(x)[0], th[i, 0]) for i, x in enumerate(o)),
      ' cnn', all(np.array_equal(T.feat_L0_cnn(x)[1], tc[i]) for i, x in enumerate(o)))
