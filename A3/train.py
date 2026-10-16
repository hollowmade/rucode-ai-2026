"""Train the final reproducible 50/50 MTS emotion-classification ensemble.

Put train.npz and public_test.npz next to this file, then run:
    python train.py

The script trains the four-stage base ensemble, persists the logistic teacher,
and trains the two required deep soft-pseudo-label student ensembles.
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import base_train
from model_utils import (
    MLP_WEIGHT,
    SEED,
    load_base_models,
    make_student,
    set_seed,
    student_probabilities,
    train_student,
)

FINAL_PRIOR_STRENGTH = 1.05


def run_base_training(pseudo_tests, base_weights):
    """Run the original four self-training stages as one dependency of the final model."""
    original_argv = sys.argv
    sys.argv = [
        'base_train.py', '--pseudo-tests', *pseudo_tests,
        '--weights-dir', str(base_weights),
    ]
    try:
        base_train.main()
    finally:
        sys.argv = original_argv


def train_or_load_students(directory, prefix, x_train, y_train, x_pool, teacher, classes, confidence_weighted):
    directory.mkdir(parents=True, exist_ok=True)
    models = []
    for seed in base_train.SEEDS:
        path = directory / f'{prefix}_seed{seed}.pt'
        if path.exists():
            checkpoint = torch.load(path, weights_only=False)
            model = make_student(x_train.shape[1], len(classes))
            model.load_state_dict(checkpoint['state_dict'])
            print(f'  {prefix}, seed {seed}: loaded saved student', flush=True)
        else:
            print(f'  {prefix}, seed {seed}: training', flush=True)
            model = train_student(x_train, y_train, x_pool, teacher, seed, confidence_weighted)
            torch.save({'state_dict': model.state_dict(), 'classes': classes.tolist()}, path)
        models.append(model)
    return models


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pseudo-tests', nargs='+', default=['public_test.npz'])
    parser.add_argument('--weights-dir', type=Path, default=Path('weights'))
    args = parser.parse_args()

    set_seed(SEED)
    torch.set_num_threads(4)
    args.weights_dir.mkdir(parents=True, exist_ok=True)
    base_weights = args.weights_dir / 'base'
    run_base_training(args.pseudo_tests, base_weights)

    train = np.load('train.npz')
    x_train_raw = train['embeddings'].astype(np.float32)
    classes, y_train = np.unique(train['targets'], return_inverse=True)
    x_pool_raw = np.vstack([np.load(path)['embeddings'].astype(np.float32) for path in args.pseudo_tests])

    print('Training and saving the logistic teacher component...', flush=True)
    scaler = StandardScaler()
    x_train_linear = scaler.fit_transform(x_train_raw)
    x_pool_linear = scaler.transform(x_pool_raw)
    linear = LogisticRegression(max_iter=500, class_weight='balanced', random_state=SEED, solver='lbfgs')
    linear.fit(x_train_linear, y_train)
    p_linear = linear.predict_proba(x_pool_linear)
    joblib.dump({'scaler': scaler, 'model': linear, 'classes': classes}, args.weights_dir / 'teacher_logreg.joblib')

    first = torch.load(base_train.weight_path(base_weights, base_train.N_STAGES, 'wide', base_train.SEEDS[0]), weights_only=False)
    mean, std = first['mu'], first['sd']
    print('Loading final base ensemble for soft pseudo-labels...', flush=True)
    p_mlp = base_train.predict_proba(
        load_base_models(base_weights, x_pool_raw.shape[1], len(classes)), (x_pool_raw - mean) / std
    )
    teacher = MLP_WEIGHT * p_mlp + (1 - MLP_WEIGHT) * p_linear
    x_train = (x_train_raw - mean) / std
    x_pool = (x_pool_raw - mean) / std

    print('Training standard deep soft-pseudo-label students...', flush=True)
    train_or_load_students(
        args.weights_dir / 'deep_soft', 'deep_soft_student', x_train, y_train, x_pool, teacher, classes, False
    )
    print('Training confidence-weighted deep students...', flush=True)
    train_or_load_students(
        args.weights_dir / 'confidence', 'confidence_weighted_deep',
        x_train, y_train, x_pool, teacher, classes, True,
    )

    metadata = {
        'seed': SEED,
        'student_seeds': base_train.SEEDS,
        'base_blend_weight': 0.5,
        'teacher_mlp_weight': MLP_WEIGHT,
        'pseudo_tests': args.pseudo_tests,
        'classes': classes.tolist(),
        'train_class_prior': (np.bincount(y_train, minlength=len(classes)) / len(y_train)).tolist(),
        'prior_strength': FINAL_PRIOR_STRENGTH,
    }
    (args.weights_dir / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print('Training complete. Run: python predict.py public_test.npz', flush=True)


if __name__ == '__main__':
    main()
