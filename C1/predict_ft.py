"""
Задача C — предсказание дообученной WavLM по сохранённым весам, без обучения.

    python predict_ft.py public_test
Результат: submission_seed_42.csv (idx, score), score — вероятность, что запись поддельная.
"""
import glob
import os
import sys

import pandas as pd
import torch

from finetune import DEVICE, SEED, WEIGHTS, SpoofNet, score


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else 'public_test'
    paths = sorted(glob.glob(os.path.join(folder, '*.wav')))
    model = SpoofNet().to(DEVICE)
    model.load_state_dict(torch.load(WEIGHTS, map_location=DEVICE))
    s = score(model, paths)
    out = f'submission_seed_{SEED}.csv'
    pd.DataFrame({'idx': [os.path.basename(p) for p in paths], 'score': s}).to_csv(out, index=False)
    print(f"Готово: {out} ({len(paths)} записей, средний score {s.mean():.3f}, доля > 0.5: {(s > 0.5).mean():.3f})")


if __name__ == '__main__':
    main()
