"""
Признаки XLS-R 300M (многоязычный аудио-претрейн, 128 языков — тест, скорее всего,
на русском, а WavLM обучена только на английском). Тишина в начале и конце обрезается,
среднее по времени для каждого из 25 слоёв.

    python features_xlsr.py test public_test
    python features_xlsr.py train
    python features_xlsr.py train_full   # весь train (25 380), только слои 0..8
"""
import glob, os, sys, time
import numpy as np, pandas as pd, soundfile as sf, torch
from transformers import Wav2Vec2Model
from finetune import trim_silence, CROP_LENGTHS, SR

SEED = 42
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
CACHE = 'cache_xlsr'


def main():
    os.makedirs(CACHE, exist_ok=True)
    model = Wav2Vec2Model.from_pretrained('facebook/wav2vec2-xls-r-300m').to(DEVICE).eval().half()
    rng, keep = None, slice(None)
    if sys.argv[1] == 'train_full':
        sel = pd.read_csv(os.path.join('train_data', 'targets.txt'), sep=' ', header=None,
                          names=['speaker', 'file', 'x', 'attack', 'label'])
        paths = [os.path.join('train_data', 'flac', f + '.flac') for f in sel.file]
        rng, keep, name = np.random.default_rng(SEED), slice(0, 9), 'train_full'
        sel.to_csv(f'{CACHE}/train_full_meta.csv', index=False)
    elif sys.argv[1] == 'train':
        sel = pd.read_csv('cache_gpu/train_meta.csv')      # та же подвыборка, что для WavLM
        paths = [os.path.join('train_data', 'flac', f + '.flac') for f in sel.file]
        rng = np.random.default_rng(SEED)
        name = 'train'
        sel.to_csv(f'{CACHE}/train_meta.csv', index=False)
    else:
        paths = sorted(glob.glob(os.path.join(sys.argv[2], '*.wav')))
        name = sys.argv[2]
        pd.DataFrame({'idx': [os.path.basename(p) for p in paths]}).to_csv(f'{CACHE}/{name}_idx.csv', index=False)
    feats, t0 = [], time.time()
    for i, p in enumerate(paths):
        x, _ = sf.read(p, dtype='float32')
        x = trim_silence(x)
        if rng is not None:
            n = int(rng.choice(CROP_LENGTHS) * SR)
            if len(x) > n:
                s = rng.integers(0, len(x) - n + 1); x = x[s:s + n]
        x = (x - x.mean()) / (x.std() + 1e-7)
        with torch.no_grad():
            hs = model(torch.tensor(x)[None].to(DEVICE).half(), output_hidden_states=True).hidden_states
        feats.append(torch.stack(hs[keep])[:, 0].mean(1).float().cpu().numpy().astype(np.float16))
        if (i + 1) % 1000 == 0:
            el = time.time() - t0
            print(f"  {i + 1}/{len(paths)} ({el / 60:.1f} мин, осталось ~{el / (i + 1) * (len(paths) - i - 1) / 60:.0f} мин)", flush=True)
    np.save(f'{CACHE}/{name}_feats.npy', np.stack(feats))
    print("Готово", flush=True)


if __name__ == '__main__':
    main()
