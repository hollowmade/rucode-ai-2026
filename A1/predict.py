"""
Задача A (MTS) — предсказание по сохранённым весам, без обучения.

Запуск (сначала один раз python train.py):
    python predict.py public_test.npz
Результат: submission_seed_42.npz с полями embeddings и targets.
"""
import sys

import numpy as np
import torch

from train import SEED, WEIGHTS_PATH, make_model, predict_idx


def main():
    test_path = sys.argv[1] if len(sys.argv) > 1 else 'public_test.npz'
    X = np.load(test_path)['embeddings'].astype(np.float32)

    saved = torch.load(WEIGHTS_PATH, weights_only=False)
    classes = np.array(saved['classes'])
    model = make_model(X.shape[1], len(classes))
    model.load_state_dict(saved['state_dict'])

    preds = classes[predict_idx(model, saved['mu'], saved['sd'], X)]
    filename = f'submission_seed_{SEED}.npz'
    np.savez(filename, embeddings=X, targets=preds)
    u, c = np.unique(preds, return_counts=True)
    print(f"Готово: {filename} ({len(preds)} строк), классы: {dict(zip(u.tolist(), c.tolist()))}")


if __name__ == '__main__':
    main()
