"""
Задача A (MTS) — предсказание ансамблем по сохранённым весам, без обучения.

Запуск (сначала python train.py --stages 4):
    python predict.py public_test.npz stage1   # ансамбль этапа 1
    python predict.py public_test.npz stage2   # ансамбль этапа 2 (с самообучением)
    python predict.py public_test.npz stage3   # ансамбль этапа 3
    python predict.py public_test.npz stage4   # ансамбль этапа 4 (финальный)
Результат: submission_seed_42.npz с полями embeddings и targets.
"""
import glob
import sys

import numpy as np
import torch

from train import SEED, WEIGHTS_DIR, make_model, predict_proba


def main():
    test_path = sys.argv[1] if len(sys.argv) > 1 else 'public_test.npz'
    stage = sys.argv[2] if len(sys.argv) > 2 else 'stage4'
    X = np.load(test_path)['embeddings'].astype(np.float32)

    models = []
    for path in sorted(glob.glob(f'{WEIGHTS_DIR}/{stage}_seed*.pt')):
        saved = torch.load(path, weights_only=False)
        model = make_model(X.shape[1], len(saved['classes']))
        model.load_state_dict(saved['state_dict'])
        models.append(model)
    classes = np.array(saved['classes'])

    P = predict_proba(models, (X - saved['mu']) / saved['sd'])
    preds = classes[P.argmax(1)]
    filename = f'submission_seed_{SEED}.npz'
    np.savez(filename, embeddings=X, targets=preds)
    u, c = np.unique(preds, return_counts=True)
    print(f"Готово: {filename} ({len(preds)} строк, моделей в ансамбле: {len(models)}), "
          f"классы: {dict(zip(u.tolist(), c.tolist()))}")


if __name__ == '__main__':
    main()
