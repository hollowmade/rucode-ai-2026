# Проверка: train.py считает все 8 видов признаков бит-в-бит как в кэшах экспериментов (первые 20 записей)
import glob, sys
import numpy as np, pandas as pd
import train as T
sys.stdout.reconfigure(encoding='utf-8')
ex = T.Extractor()
meta = pd.read_csv('train_data/targets.txt', sep=' ', header=None, names=['speaker', 'file', 'x', 'attack', 'label'])
ref = {'xlsr_L1': np.load('cache_xlsr/train_full_feats.npy')[:, 1], 'spec_pa150': np.load('cache_spec/train_full_feats.npy'),
       'phase_pa150': np.load('cache_phase/train_full_feats.npy')}
rng, ok = np.random.default_rng(42), {k: True for k in ref}
for i, f in enumerate(meta.file[:20]):
    for k, v in ex.full_pass(T.prepare(T.path_of(f), rng), 9).items():
        ok[k] &= np.array_equal(v, ref[k][i])
print('проход 1 (весь train):', ok)
sel = T.subset_700(meta)
assert (sel.file.values == pd.read_csv('cache_cnn/train_meta.csv').file.values).all()
ref = {'xlsr_L0': np.load('cache_cnn/train_hid.npy')[:, 0], 'xlsr_cnn': np.load('cache_cnn/train_cnn.npy'),
       'whisper_L0': np.load('cache_whisper/train_feats.npy')[:, 0], 'logmel': np.load('cache_whisper_ms/train_feats.npy')[:, 0, 1536:1696],
       'spec': np.load('cache_spec/train_feats.npy')}
rng, ok = np.random.default_rng(42), {k: True for k in ref}
for i, f in enumerate(sel.file[:20]):
    for k, v in ex.sub_pass(T.prepare(T.path_of(f), rng)).items():
        ok[k] &= np.array_equal(v, ref[k][i])
print('проход 2 (подвыборка):', ok)
p = sorted(glob.glob('public_test/*.wav'))[:20]
ref = {'xlsr_L1': np.load('cache_xlsr/public_test_feats.npy')[:, 1], 'xlsr_L0': np.load('cache_cnn/public_test_hid.npy')[:, 0],
       'xlsr_cnn': np.load('cache_cnn/public_test_cnn.npy'), 'whisper_L0': np.load('cache_whisper/public_test_feats.npy')[:, 0],
       'logmel': np.load('cache_whisper_ms/public_test_feats.npy')[:, 0, 1536:1696], 'spec': np.load('cache_spec/public_test_feats.npy'),
       'spec_pa150': np.load('cache_spec/public_test_feats.npy'), 'phase_pa150': np.load('cache_phase/public_test_feats.npy')}
ok = {k: True for k in ref}
for i, q in enumerate(p):
    for k, v in ex.test_pass(T.prepare(q)).items():
        ok[k] &= np.array_equal(v, ref[k][i])
print('тест:', ok)
