"""Create a submission using saved final weights only; this script never trains."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import torch

import base_train
from model_utils import (
    BASE_BLEND_WEIGHT,
    MLP_WEIGHT,
    SEED,
    load_base_models,
    load_student_ensemble,
    student_probabilities,
)

PRIOR_STRENGTH = 1.05


def prior_adjusted_labels(probabilities, target_mix):
    """Match the final class mix with additive log-probability offsets."""
    logits = np.log(probabilities.clip(1e-12, 1))
    offsets = np.zeros(probabilities.shape[1])
    for _ in range(500):
        labels = (logits + offsets).argmax(axis=1)
        counts = np.bincount(labels, minlength=len(offsets))
        if np.max(np.abs(counts - target_mix)) <= 2:
            break
        offsets += 0.08 * np.log((target_mix + 0.5) / (counts + 0.5))
    return (logits + offsets).argmax(axis=1), offsets


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('test_path', nargs='?', default='public_test.npz')
    parser.add_argument('--weights-dir', type=Path, default=Path('weights'))
    parser.add_argument('--output', type=Path, default=Path(f'submission_seed_{SEED}.npz'))
    parser.add_argument('--prior-strength', type=float, default=PRIOR_STRENGTH)
    args = parser.parse_args()

    torch.set_num_threads(4)
    test = np.load(args.test_path)
    embeddings = test['embeddings']
    x_test = embeddings.astype(np.float32)

    teacher_path = args.weights_dir / 'teacher_logreg.joblib'
    if not teacher_path.exists():
        raise SystemExit(f'Missing {teacher_path}; run train.py first.')
    teacher_checkpoint = joblib.load(teacher_path)
    classes = np.asarray(teacher_checkpoint['classes'])
    p_linear = teacher_checkpoint['model'].predict_proba(teacher_checkpoint['scaler'].transform(x_test))

    base_weights = args.weights_dir / 'base'
    first_path = Path(base_train.weight_path(base_weights, base_train.N_STAGES, 'wide', base_train.SEEDS[0]))
    if not first_path.exists():
        raise SystemExit(f'Missing {first_path}; run train.py first.')
    first = torch.load(first_path, weights_only=False)
    mean, std = first['mu'], first['sd']
    x_test_normalized = (x_test - mean) / std
    p_mlp = base_train.predict_proba(
        load_base_models(base_weights, x_test.shape[1], len(classes)), x_test_normalized
    )
    teacher = MLP_WEIGHT * p_mlp + (1 - MLP_WEIGHT) * p_linear

    standard_students = load_student_ensemble(
        args.weights_dir / 'deep_soft', 'deep_soft_student', x_test.shape[1], len(classes)
    )
    confidence_students = load_student_ensemble(
        args.weights_dir / 'confidence', 'confidence_weighted_deep', x_test.shape[1], len(classes)
    )
    p_standard = student_probabilities(standard_students, x_test_normalized)
    p_confidence = student_probabilities(confidence_students, x_test_normalized)
    best_known = BASE_BLEND_WEIGHT * teacher + (1 - BASE_BLEND_WEIGHT) * p_standard
    probabilities = BASE_BLEND_WEIGHT * best_known + (1 - BASE_BLEND_WEIGHT) * p_confidence

    metadata_path = args.weights_dir / 'metadata.json'
    if not metadata_path.exists():
        raise SystemExit(f'Missing {metadata_path}; run train.py first.')
    metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
    saved_classes = np.asarray(metadata['classes'])
    train_prior = np.asarray(metadata['train_class_prior'], dtype=float)
    if not np.array_equal(classes, saved_classes) or train_prior.shape != (len(classes),):
        raise SystemExit('Class-prior metadata does not match the saved model.')
    current_mix = np.bincount(probabilities.argmax(axis=1), minlength=len(classes))
    target_mix = np.rint(
        (1 - args.prior_strength) * current_mix + args.prior_strength * train_prior * len(x_test)
    ).astype(int)
    target_mix[0] += len(x_test) - target_mix.sum()
    label_indices, offsets = prior_adjusted_labels(probabilities, target_mix)
    targets = classes[label_indices]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, embeddings=embeddings, targets=targets)
    labels, counts = np.unique(targets, return_counts=True)
    print(f'Saved {args.output} ({len(targets)} rows); classes: {dict(zip(labels.tolist(), counts.tolist()))}')
    print(f'Prior strength: {args.prior_strength}; offsets: {offsets.round(5).tolist()}')


if __name__ == '__main__':
    main()
