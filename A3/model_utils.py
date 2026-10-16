"""Shared model code for the reproducible final MTS solution."""
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as functional

from base_train import ARCHS, N_STAGES, SEEDS, load_model, predict_proba, weight_path

SEED = 42
EPOCHS = 20
BATCH_SIZE = 512
MLP_WEIGHT = 0.8
BASE_BLEND_WEIGHT = 0.5


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)


def make_student(n_features, n_classes):
    return nn.Sequential(
        nn.Dropout(0.2),
        nn.Linear(n_features, 1024), nn.BatchNorm1d(1024), nn.GELU(), nn.Dropout(0.4),
        nn.Linear(1024, 512), nn.BatchNorm1d(512), nn.GELU(), nn.Dropout(0.4),
        nn.Linear(512, n_classes),
    )


def load_base_models(weights_dir, n_features, n_classes):
    return [
        load_model(weight_path(weights_dir, N_STAGES, arch, seed), n_features, n_classes)
        for arch in ARCHS
        for seed in SEEDS
    ]


def student_probabilities(models, x):
    x_tensor = torch.tensor(x)
    probabilities = []
    for model in models:
        model.eval()
        with torch.no_grad():
            probabilities.append(torch.softmax(model(x_tensor), 1).numpy())
    return np.mean(probabilities, axis=0)


def train_student(x_source, y_source, x_target, target_probabilities, seed, confidence_weighted):
    """Fit one deep student from labelled source and soft target pseudo-labels."""
    set_seed(seed)
    model = make_student(x_source.shape[1], 4)
    class_weights = torch.tensor(
        len(y_source) / (4 * np.bincount(y_source, minlength=4)), dtype=torch.float32
    )
    if confidence_weighted:
        target_weights = target_probabilities.max(axis=1)
        target_weights = target_weights / target_weights.mean()
    else:
        target_weights = np.ones(len(target_probabilities), dtype=np.float32)
    target_weights = torch.tensor(target_weights, dtype=torch.float32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.03)
    inputs = torch.tensor(np.vstack([x_source, x_target]))
    source_y = torch.tensor(y_source)
    target_p = torch.tensor(target_probabilities, dtype=torch.float32)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=2e-3, total_steps=EPOCHS * (len(inputs) // BATCH_SIZE + 1)
    )
    for epoch in range(EPOCHS):
        model.train()
        order = torch.randperm(len(inputs))
        for start in range(0, len(inputs), BATCH_SIZE):
            index = order[start:start + BATCH_SIZE]
            logits = model(inputs[index])
            source_rows = index < len(source_y)
            loss = torch.tensor(0.0)
            if source_rows.any():
                source_index = index[source_rows]
                loss = functional.cross_entropy(
                    logits[source_rows], source_y[source_index], weight=class_weights, label_smoothing=0.05
                )
            if (~source_rows).any():
                target_index = index[~source_rows] - len(source_y)
                per_row = -(target_p[target_index] * functional.log_softmax(logits[~source_rows], dim=1)).sum(1)
                loss = loss + (target_weights[target_index] * per_row).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
        if (epoch + 1) % 5 == 0:
            print(f'  seed {seed}: epoch {epoch + 1}/{EPOCHS}', flush=True)
    return model


def load_student_ensemble(directory, prefix, n_features, n_classes):
    models = []
    for seed in SEEDS:
        checkpoint = torch.load(directory / f'{prefix}_seed{seed}.pt', weights_only=False)
        model = make_student(n_features, n_classes)
        model.load_state_dict(checkpoint['state_dict'])
        models.append(model)
    return models
