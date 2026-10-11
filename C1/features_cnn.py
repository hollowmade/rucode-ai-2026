"""
Признаки XLS-R ещё раньше слоя 0: выход свёрточного блока (extract_features, 512) и слои 0–2;
по времени — среднее и стандартное отклонение. Обрезка тишины и кропы как в train.py.
    python features_cnn.py test public_test
    python features_cnn.py train
"""
import glob, os, sys, time
import numpy as np, pandas as pd, soundfile as sf, torch
from transformers import Wav2Vec2Model
from train import trim_silence, CROP_LENGTHS, SR, SEED
DEVICE = 'cuda'
CACHE = 'cache_cnn'


def main():
    os.makedirs(CACHE, exist_ok=True)
    model = Wav2Vec2Model.from_pretrained('facebook/wav2vec2-xls-r-300m').to(DEVICE).eval().half()
    rng = None
    if sys.argv[1] == 'train':
        sel = pd.read_csv('cache_gpu/train_meta.csv')
        paths = [os.path.join('train_data', 'flac', f + '.flac') for f in sel.file]
        rng, name = np.random.default_rng(SEED), 'train'
        sel.to_csv(f'{CACHE}/train_meta.csv', index=False)
    else:
        paths = sorted(glob.glob(os.path.join(sys.argv[2], '*.wav'))); name = sys.argv[2]
        pd.DataFrame({'idx': [os.path.basename(p) for p in paths]}).to_csv(f'{CACHE}/{name}_idx.csv', index=False)
    cnn, hid, t0 = [], [], time.time()
    for i, p in enumerate(paths):
        x, _ = sf.read(p, dtype='float32')
        x = trim_silence(x)
        if rng is not None:
            n = int(rng.choice(CROP_LENGTHS) * SR)
            if len(x) > n:
                s = rng.integers(0, len(x) - n + 1); x = x[s:s + n]
        x = (x - x.mean()) / (x.std() + 1e-7)
        with torch.no_grad():
            out = model(torch.tensor(x)[None].to(DEVICE).half(), output_hidden_states=True)
        e = out.extract_features[0].float()
        cnn.append(torch.cat([e.mean(0), e.std(0)]).cpu().numpy().astype(np.float16))
        h = torch.stack(out.hidden_states[:3])[:, 0].float()
        hid.append(torch.cat([h.mean(1), h.std(1)], 1).cpu().numpy().astype(np.float16))
        if (i + 1) % 2000 == 0:
            print(f'  {i + 1}/{len(paths)} ({(time.time() - t0) / 60:.1f} мин)', flush=True)
    np.save(f'{CACHE}/{name}_cnn.npy', np.stack(cnn)); np.save(f'{CACHE}/{name}_hid.npy', np.stack(hid))
    print('Готово', flush=True)


if __name__ == '__main__':
    main()
