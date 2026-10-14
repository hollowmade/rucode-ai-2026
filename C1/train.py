"""
Задача C (MTS, анти-фейк) — смесь 8 линейных моделей на разных видах признаков.

Главные выводы, к которым привели ~60 проверенных гипотез (подробности — README):
  * синтез выдают НИЗКОУРОВНЕВЫЕ акустические признаки: спектр (особенно 4–8 кГц) и фаза;
    поздние слои нейросетей кодируют язык и смысл и на тесте с другим доменом
    (другой язык и условия записи) работают наоборот;
  * модели обобщаются на новые синтезаторы тем лучше, чем меньше «зубрят» 6 атак train:
    сильная регуляризация (C до 0.001) и мало подделок в обучении (150 на атаку);
  * в смеси важна непохожесть компонентов: фаза одна даёт 0.65, но в смеси +0.6.

Компоненты (все — StandardScaler + LogisticRegression(class_weight='balanced')):
  имя            признаки                                          обучение            C      вес
  xlsr_L1        XLS-R-300m, слой 1, среднее                       весь train          0.1    2
  xlsr_L0        XLS-R-300m, слой 0, среднее + std                 подвыборка 700/атака 0.1   1
  xlsr_cnn       XLS-R-300m, свёрточный блок, среднее + std        подвыборка 700/атака 0.1   1
  whisper_L0     энкодер Whisper-small, вход (слой 0), среднее     подвыборка 700/атака 0.1   2
  logmel         лог-мел спектрограмма Whisper, среднее + std      подвыборка 700/атака 0.01  1
  spec           STFT-спектр 257 полос: mean/std/перц./std разн.    подвыборка 700/атака 0.001 4
  spec_pa150     то же                                              150 подделок/атака   0.01  4
  phase_pa150    фаза: мгн. частота и групповая задержка            150 подделок/атака   0.001 3
  mod_pa150      модуляционный спектр: 20 мел-полос × 8 полос        150 подделок/атака   0.001 2
                 частот модуляции 0.5–25 Гц (насколько «живо» меняется громкость)
Итоговый score — взвешенное среднее рангов (predict.py). XLS-R и Whisper — общие претрейны
(не анти-спуфинг), заморожены, fp16 на GPU. Тишина в начале и конце обрезается, записи train
режутся на случайные куски 2–4.5 с (как в тесте). Обучение — только на train этой задачи.

Публичный тест (ROC-AUC): XLS-R слой 1 — 0.9268 ... смесь без фазы — 0.9801, + фаза — 0.9862,
+ модуляционный спектр (финальная, 9 моделей) — 0.9879. Модуляционный спектр сам по себе слабый (0.6167),
но почти не похож на остальные модели и поднимает смесь.

Запуск (рядом папка train_data/ с flac/ и targets.txt из train.zip):
    python train.py      # -> weights/blend9.joblib (около 50 мин на GPU)
Предсказание — predict.py.
"""
import os
import random
import time

import joblib
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import Wav2Vec2Model, WhisperFeatureExtractor, WhisperModel

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
os.environ["PYTHONHASHSEED"] = str(SEED)

XLSR_NAME, WHISPER_NAME = 'facebook/wav2vec2-xls-r-300m', 'openai/whisper-small'
TRAIN_DIR = 'train_data'
SR = 16000
CROP_LENGTHS = [2.0, 3.0, 3.5, 4.0, 4.5]   # длительности записей в тестовом наборе
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
# имя -> (набор обучения, C, вес в смеси)
COMPONENTS = {'xlsr_L1': ('full', 0.1, 2), 'xlsr_L0': ('sub700', 0.1, 1), 'xlsr_cnn': ('sub700', 0.1, 1),
              'whisper_L0': ('sub700', 0.1, 2), 'logmel': ('sub700', 0.01, 1), 'spec': ('sub700', 0.001, 4),
              'spec_pa150': ('pa150', 0.01, 4), 'phase_pa150': ('pa150', 0.001, 3), 'mod_pa150': ('pa150', 0.001, 2)}
FULL_FEATS = ['xlsr_L1', 'spec_pa150', 'phase_pa150', 'mod_pa150']       # считаются на проходе по всему train
SUB_FEATS = ['xlsr_L0', 'xlsr_cnn', 'whisper_L0', 'logmel', 'spec']


# ---------- аудио ----------
def trim_silence(x, frame=400, rel_db=-35):
    """Обрезает тишину в начале и конце: кадры 25 мс тише -35 дБ от самого громкого."""
    n = len(x) // frame
    if n < 3:
        return x
    e = 10 * np.log10((x[:n * frame].reshape(n, frame) ** 2).mean(1) + 1e-10)
    voiced = np.where(e > e.max() + rel_db)[0]
    if len(voiced) == 0:
        return x
    return x[voiced[0] * frame:(voiced[-1] + 1) * frame]


def prepare(path, rng=None):
    x, _ = sf.read(path, dtype='float32')
    x = trim_silence(x)
    if rng is not None:
        n = int(rng.choice(CROP_LENGTHS) * SR)
        if len(x) > n:
            s = rng.integers(0, len(x) - n + 1); x = x[s:s + n]
    return (x - x.mean()) / (x.std() + 1e-7)


def path_of(f):
    return os.path.join(TRAIN_DIR, 'flac', f + '.flac')


# ---------- извлекатели признаков ----------
MOD_EDGES = [0.5, 1, 2, 4, 6, 8, 12, 16, 25]           # Гц, полосы частот модуляции


def mel_fb(n_fft, n_mels, sr=SR):
    """Треугольные фильтры по мел-шкале [n_mels, n_fft/2+1]."""
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    imel = lambda m: 700 * (10 ** (m / 2595) - 1)
    pts = imel(np.linspace(mel(0), mel(sr / 2), n_mels + 2))
    freqs = np.linspace(0, sr / 2, n_fft // 2 + 1)
    fb = np.zeros((n_mels, len(freqs)), np.float32)
    for i in range(n_mels):
        l, c, r = pts[i], pts[i + 1], pts[i + 2]
        fb[i] = np.clip(np.minimum((freqs - l) / (c - l), (r - freqs) / (r - c)), 0, None)
    return torch.tensor(fb, device=DEVICE)


class Extractor:
    def __init__(self):
        half = DEVICE == 'cuda'
        self.xlsr = Wav2Vec2Model.from_pretrained(XLSR_NAME).to(DEVICE).eval()
        self.wfe = WhisperFeatureExtractor.from_pretrained(WHISPER_NAME)
        self.whisper = WhisperModel.from_pretrained(WHISPER_NAME).encoder.to(DEVICE).eval()
        if half:
            self.xlsr, self.whisper = self.xlsr.half(), self.whisper.half()
        self.dtype = torch.float16 if half else torch.float32
        self.win400 = torch.hann_window(400).to(DEVICE)
        self.expected = (2 * np.pi * 160 * torch.arange(257, device=DEVICE) / 512)[:, None]
        self.fb = mel_fb(512, 20)

    @torch.no_grad()
    def xlsr_out(self, x):
        return self.xlsr(torch.tensor(x)[None].to(DEVICE).to(self.dtype), output_hidden_states=True)

    @staticmethod
    def xlsr_L1(out, n_layers):
        """Среднее слоя 1; усреднение — по стопке первых n_layers слоёв, как в экспериментах
        (на train стопка из 9 слоёв, на тесте из 25 — от этого зависит последний бит в fp16)."""
        return torch.stack(out.hidden_states[:n_layers])[:, 0].mean(1).float().cpu().numpy().astype(np.float16)[1]

    @staticmethod
    def xlsr_L0_cnn(out):
        e = out.extract_features[0].float()
        h = torch.stack(out.hidden_states[:3])[:, 0].float()
        cnn = torch.cat([e.mean(0), e.std(0)]).cpu().numpy().astype(np.float16)
        L0 = torch.cat([h.mean(1), h.std(1)], 1).cpu().numpy().astype(np.float16)[0]
        return L0, cnn

    @torch.no_grad()
    def whisper_feats(self, x):
        n_frames = max(1, int(len(x) / 16000 * 50))
        mel = self.wfe(x, sampling_rate=16000, return_tensors='pt').input_features.to(DEVICE).to(self.dtype)
        hs = self.whisper(mel, output_hidden_states=True).hidden_states
        L0 = torch.stack(hs)[:, 0, :n_frames].float().mean(1).cpu().numpy().astype(np.float16)[0]
        h0 = hs[0][0, :n_frames].float(); m = mel[0, :, :2 * n_frames].float().T
        ms = torch.cat([h0.mean(0), h0.std(0), m.mean(0), m.std(0)])[None].cpu().numpy().astype(np.float16)[0]
        return L0, ms[1536:1696]

    def spec(self, x):
        X = torch.stft(torch.tensor(x).to(DEVICE), n_fft=512, hop_length=160, win_length=400, window=self.win400, return_complex=True)
        S = torch.log(X.abs() ** 2 + 1e-10)
        q = torch.quantile(S, torch.tensor([0.1, 0.5, 0.9], device=DEVICE), dim=1)
        d = S[:, 1:] - S[:, :-1]
        return torch.cat([S.mean(1), S.std(1), q.reshape(-1), d.std(1)]).cpu().numpy().astype(np.float32), X

    def phase(self, X):
        wrap = lambda p: torch.remainder(p + np.pi, 2 * np.pi) - np.pi
        ph = torch.angle(X)
        inst = wrap(ph[:, 1:] - ph[:, :-1] - self.expected)
        gd = wrap(ph[1:, :] - ph[:-1, :])
        w = (X.abs() > 1e-4).float()
        inst_w, gd_w = w[:, 1:] * w[:, :-1], w[1:, :] * w[:-1, :]

        def ms(v, m):
            n = m.sum(1).clamp(min=1)
            mean = (v.abs() * m).sum(1) / n
            std = torch.sqrt(((v - (v * m).sum(1, keepdim=True) / n[:, None]) ** 2 * m).sum(1) / n)
            return mean, std
        a, b = ms(inst, inst_w); c, d = ms(gd, gd_w)
        return torch.cat([a, b, c, d]).cpu().numpy().astype(np.float32)

    def mod(self, x):
        """Модуляционный спектр: лог-энергия 20 мел-полос во времени -> БПФ по времени -> мощность
        в 8 полосах частот модуляции 0.5–25 Гц (20 × 8 = 160 чисел)."""
        X = torch.stft(torch.tensor(x).to(DEVICE), n_fft=512, hop_length=160, win_length=400, window=self.win400, return_complex=True)
        E = torch.log(self.fb @ (X.abs() ** 2) + 1e-8)
        E = E - E.mean(1, keepdim=True)
        n = max(E.shape[1], 256)
        M = torch.fft.rfft(E, n=n, dim=1).abs() ** 2
        f = torch.fft.rfftfreq(n, 1 / (SR / 160)).to(DEVICE)
        bands = [torch.log(M[:, (f >= lo) & (f < hi)].mean(1) + 1e-8) for lo, hi in zip(MOD_EDGES[:-1], MOD_EDGES[1:])]
        return torch.cat(bands).cpu().numpy().astype(np.float32)

    def full_pass(self, x, n_layers):
        f = {'xlsr_L1': self.xlsr_L1(self.xlsr_out(x), n_layers)}
        f['spec_pa150'], X = self.spec(x)
        f['phase_pa150'] = self.phase(X)
        f['mod_pa150'] = self.mod(x)
        return f

    def sub_pass(self, x):
        f = {}
        f['xlsr_L0'], f['xlsr_cnn'] = self.xlsr_L0_cnn(self.xlsr_out(x))
        f['whisper_L0'], f['logmel'] = self.whisper_feats(x)
        f['spec'], _ = self.spec(x)
        return f

    def test_pass(self, x):
        """Все признаки для одной тестовой записи (без кропа)."""
        out = self.xlsr_out(x)
        f = {'xlsr_L1': self.xlsr_L1(out, 25)}
        f['xlsr_L0'], f['xlsr_cnn'] = self.xlsr_L0_cnn(out)
        f['whisper_L0'], f['logmel'] = self.whisper_feats(x)
        f['spec'], X = self.spec(x)
        f['spec_pa150'], f['phase_pa150'] = f['spec'], self.phase(X)
        f['mod_pa150'] = self.mod(x)
        return f


# ---------- обучение ----------
def subset_700(meta):
    rng = np.random.default_rng(SEED)
    parts = [meta[meta.label == 'bonafide']]
    for a in sorted(meta.attack[meta.attack != '-'].unique()):
        sub = meta[meta.attack == a]
        parts.append(sub.iloc[rng.choice(len(sub), 700, replace=False)])
    return pd.concat(parts).reset_index(drop=True)


def keep_pa150(meta):
    rng = np.random.default_rng(SEED)
    keep = list(np.where(meta.label == 'bonafide')[0])
    for a in sorted(meta.attack[meta.attack != '-'].unique()):
        keep += list(rng.choice(np.where(meta.attack == a)[0], 150, replace=False))
    return np.array(sorted(keep))


def log(i, n, t0, what):
    if (i + 1) % 2000 == 0:
        el = time.time() - t0
        print(f"  {what}: {i + 1}/{n} ({el / 60:.1f} мин, осталось ~{el / (i + 1) * (n - i - 1) / 60:.0f} мин)", flush=True)


def main():
    meta = pd.read_csv(os.path.join(TRAIN_DIR, 'targets.txt'), sep=' ', header=None,
                       names=['speaker', 'file', 'x', 'attack', 'label'])
    ex = Extractor()
    print(f"Проход 1: весь train ({len(meta)} записей), устройство {DEVICE}", flush=True)
    rng, t0, full = np.random.default_rng(SEED), time.time(), {k: [] for k in FULL_FEATS}
    for i, f in enumerate(meta.file):
        for k, v in ex.full_pass(prepare(path_of(f), rng), 9).items():
            full[k].append(v)
        log(i, len(meta), t0, 'проход 1')
    sel = subset_700(meta)
    print(f"Проход 2: подвыборка ({len(sel)} записей)", flush=True)
    rng, t0, sub = np.random.default_rng(SEED), time.time(), {k: [] for k in SUB_FEATS}
    for i, f in enumerate(sel.file):
        for k, v in ex.sub_pass(prepare(path_of(f), rng)).items():
            sub[k].append(v)
        log(i, len(sel), t0, 'проход 2')

    y_full = (meta.label == 'spoof').astype(int).values
    y_sub = (sel.label == 'spoof').astype(int).values
    keep = keep_pa150(meta)
    clfs = {}
    for name, (part, C, _) in COMPONENTS.items():
        if part == 'full':
            X, y = np.stack(full[name]), y_full
        elif part == 'pa150':
            X, y = np.stack(full[name])[keep], y_full[keep]
        else:
            X, y = np.stack(sub[name]), y_sub
        clfs[name] = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000, class_weight='balanced')) \
            .fit(X.astype(np.float32), y)
        print(f"  {name}: обучено на {len(y)} записях", flush=True)
    os.makedirs('weights', exist_ok=True)
    joblib.dump({'clfs': clfs, 'weights': {k: w for k, (_, _, w) in COMPONENTS.items()}}, 'weights/blend9.joblib')
    print("Готово: weights/blend9.joblib. Теперь: python predict.py public_test", flush=True)


if __name__ == '__main__':
    main()
