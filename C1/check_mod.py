# Проверка: train.py считает модуляционный спектр бит-в-бит как кэш пробы (cache_mod), плюс старые признаки прохода 1
import glob, sys
import numpy as np, pandas as pd
import train as T
sys.stdout.reconfigure(encoding='utf-8')
ex = T.Extractor()
meta = pd.read_csv('train_data/targets.txt', sep=' ', header=None, names=['speaker', 'file', 'x', 'attack', 'label'])
ref = {'xlsr_L1': np.load('cache_xlsr/train_full_feats.npy')[:, 1], 'spec_pa150': np.load('cache_spec/train_full_feats.npy'),
       'phase_pa150': np.load('cache_phase/train_full_feats.npy'), 'mod_pa150': np.load('cache_mod/train_full_feats.npy')}
rng, ok = np.random.default_rng(42), {k: True for k in ref}
for i, f in enumerate(meta.file[:20]):
    for k, v in ex.full_pass(T.prepare(T.path_of(f), rng), 9).items():
        ok[k] &= np.array_equal(v, ref[k][i])
print('проход 1 (train):', ok)
p = sorted(glob.glob('public_test/*.wav'))[:20]
ref = np.load('cache_mod/public_test_feats.npy'); okt = True
for i, q in enumerate(p):
    okt &= np.array_equal(ex.test_pass(T.prepare(q))['mod_pa150'], ref[i])
print('тест, mod_pa150:', okt)
