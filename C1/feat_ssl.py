"""
Признаки разных общих аудио-претрейнов для задачи C: среднее по времени каждого слоя.
Обрезка тишины и кропы — как в train.py; подвыборка train — как у экспериментов с XLS-R.

    python feat_ssl.py mms test       # facebook/mms-300m (1400 языков)
    python feat_ssl.py mms train
    python feat_ssl.py whisper test   # энкодер openai/whisper-small (многоязычный ASR)
    python feat_ssl.py whisper train
Результат: cache_<имя>/{train,public_test}_feats.npy  [N, слои, размерность] в float16.
"""
import glob
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

from train import SEED, path_of, prepare

DEVICE = 'cuda'
MODELS = {'whisper_ms': 'openai/whisper-small', 'mms': 'facebook/mms-300m', 'whisper': 'openai/whisper-small', 'hubert': 'facebook/hubert-large-ll60k',
          'w2v2': 'facebook/wav2vec2-large-lv60'}


def load(name):
    if name in ('whisper', 'whisper_ms'):
        from transformers import WhisperFeatureExtractor, WhisperModel
        fe = WhisperFeatureExtractor.from_pretrained(MODELS[name])
        enc = WhisperModel.from_pretrained(MODELS[name]).encoder.to(DEVICE).eval().half()

        def run(x):
            n_frames = max(1, int(len(x) / 16000 * 50))   # энкодер Whisper: 50 кадров в секунду
            mel = fe(x, sampling_rate=16000, return_tensors='pt').input_features.to(DEVICE).half()
            hs = enc(mel, output_hidden_states=True).hidden_states
            if name == 'whisper_ms':   # слой 0 mean+std и лог-мел спектрограмма mean+std
                h0 = hs[0][0, :n_frames].float(); m = mel[0, :, :2 * n_frames].float().T
                return torch.cat([h0.mean(0), h0.std(0), m.mean(0), m.std(0)])[None]
            return torch.stack(hs)[:, 0, :n_frames].float().mean(1)
        return run
    from transformers import AutoModel
    model = AutoModel.from_pretrained(MODELS[name]).to(DEVICE).eval().half()

    def run(x):
        hs = model(torch.tensor(x)[None].to(DEVICE).half(), output_hidden_states=True).hidden_states
        return torch.stack(hs)[:, 0].float().mean(1)
    return run


def main():
    name, part = sys.argv[1], sys.argv[2]
    cache = f'cache_{name}'
    os.makedirs(cache, exist_ok=True)
    run = load(name)
    if part == 'train':
        sel = pd.read_csv('cache_cnn/train_meta.csv')   # та же подвыборка 6780, что для XLS-R
        paths, rng = [path_of(f) for f in sel.file], np.random.default_rng(SEED)
        sel.to_csv(f'{cache}/train_meta.csv', index=False)
    else:
        paths, rng = sorted(glob.glob('public_test/*.wav')), None
        pd.DataFrame({'idx': [os.path.basename(p) for p in paths]}).to_csv(f'{cache}/public_test_idx.csv', index=False)
    feats, t0 = [], time.time()
    for i, p in enumerate(paths):
        with torch.no_grad():
            feats.append(run(prepare(p, rng)).cpu().numpy().astype(np.float16))
        if (i + 1) % 1000 == 0:
            el = time.time() - t0
            print(f'  {i + 1}/{len(paths)} ({el / 60:.1f} мин, осталось ~{el / (i + 1) * (len(paths) - i - 1) / 60:.0f} мин)', flush=True)
    out = 'train' if part == 'train' else 'public_test'
    np.save(f'{cache}/{out}_feats.npy', np.stack(feats))
    print(f'Готово: {cache}/{out}_feats.npy {np.stack(feats).shape}', flush=True)


if __name__ == '__main__':
    main()
