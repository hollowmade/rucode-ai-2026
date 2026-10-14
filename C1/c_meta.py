# Технические свойства файлов теста (без меток): формат, длительность, уровень, тишина, верх спектра
import glob, os, sys
import numpy as np, pandas as pd, soundfile as sf
from collections import Counter
sys.stdout.reconfigure(encoding='utf-8')
rows = []
for p in sorted(glob.glob(sys.argv[1] + '/*.wav') + glob.glob(sys.argv[1] + '/*.flac'))[:int(sys.argv[2]) if len(sys.argv) > 2 else None]:
    info = sf.info(p); x, sr = sf.read(p, dtype='float64')
    if x.ndim > 1: x = x[:, 0]
    X = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2; f = np.fft.rfftfreq(len(x), 1 / sr)
    tot = X.sum() + 1e-20
    fr = np.abs(x[:len(x) // 400 * 400].reshape(-1, 400)).mean(1)
    rows.append(dict(idx=os.path.basename(p), sr=sr, subtype=info.subtype, ch=info.channels, dur=len(x) / sr,
                     peak=np.abs(x).max(), rms=np.sqrt((x ** 2).mean()), dc=x.mean(),
                     hf_7k=X[f > 7000].sum() / tot, hf_7_8k_db=10 * np.log10(X[(f > 7500)].mean() + 1e-30) - 10 * np.log10(X[(f > 1000) & (f < 4000)].mean() + 1e-30),
                     floor_db=20 * np.log10(np.percentile(fr, 5) + 1e-12), uniq=len(np.unique(x[:4000])),
                     zeros=(x == 0).mean()))
d = pd.DataFrame(rows); d.to_csv(sys.argv[3] if len(sys.argv) > 3 else 'meta_tmp.csv', index=False)
print(len(d), 'файлов'); print('sr:', Counter(d.sr), ' subtype:', Counter(d.subtype), ' каналы:', Counter(d.ch))
print('длительности (топ):', Counter(d.dur.round(3)).most_common(8))
print(d[['peak', 'rms', 'dc', 'hf_7k', 'hf_7_8k_db', 'floor_db', 'uniq', 'zeros']].describe(percentiles=[.05, .25, .5, .75, .95]).round(4).to_string())
