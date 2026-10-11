"""
Задача A (MTS) — предсказание ансамблем по сохранённым весам, без обучения.

Запуск (сначала python train.py):
    python predict.py public_test.npz --arch wide                     # финальная модель (3 сети)
    python predict.py private_test.npz --weights-dir weights_private  # финал на закрытом тесте
    python predict.py public_test.npz --stage 3                       # ансамбль другого этапа
    python predict.py public_test.npz                                 # все сети этапа, что есть в weights/
Результат: submission_seed_42.npz с полями embeddings и targets.
"""
import argparse
import os

import numpy as np
import torch

from train import ARCHS, N_STAGES, SEED, SEEDS, WEIGHTS_DIR, load_model, predict_proba, weight_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('test_path', nargs='?', default='public_test.npz')
    parser.add_argument('--weights-dir', default=WEIGHTS_DIR)
    parser.add_argument('--stage', type=int, default=N_STAGES)
    parser.add_argument('--arch', choices=list(ARCHS), help='взять только сети одной формы')
    args = parser.parse_args()

    X = np.load(args.test_path)['embeddings'].astype(np.float32)
    archs = [args.arch] if args.arch else list(ARCHS)
    paths = [weight_path(args.weights_dir, args.stage, a, s) for a in archs for s in SEEDS]
    paths = [p for p in paths if os.path.exists(p)]
    if not paths:
        raise SystemExit(f"Нет весов этапа {args.stage} в {args.weights_dir}/ — сначала python train.py")

    saved = torch.load(paths[0], weights_only=False)
    classes = np.array(saved['classes'])
    models = [load_model(p, X.shape[1], len(classes)) for p in paths]

    P = predict_proba(models, (X - saved['mu']) / saved['sd'])
    preds = classes[P.argmax(1)]
    filename = f'submission_seed_{SEED}.npz'
    np.savez(filename, embeddings=X, targets=preds)
    u, c = np.unique(preds, return_counts=True)
    print(f"Готово: {filename} ({len(preds)} строк, моделей в ансамбле: {len(models)}), "
          f"классы: {dict(zip(u.tolist(), c.tolist()))}")


if __name__ == '__main__':
    main()
