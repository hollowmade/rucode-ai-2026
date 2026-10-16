# MTS Voice Emotion Classification

Reproducible final solution for task A. It predicts one of `angry`,
`neutral`, `positive`, or `sad` from an audio embedding. The public-test
submission produced by the included weights corresponds to the checked public
score of `78.57` macro-F1.

## Contents

- `train.py` trains the complete final ensemble and writes all required weights.
- `predict.py` loads saved weights only and writes a submission without training.
- `weights/` contains the trained weights used for the checked public submission.
- `requirements.txt` pins the required package versions.

The random seed of the final run is `42`; it is present in the submission name.
The ensemble member seeds are `42`, `1`, and `2`.

## Environment

Use Python 3.13 and install the pinned packages:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For a CPU-only Linux environment where PyTorch requires its separate wheel
index, install PyTorch as follows before the remaining dependencies:

```bash
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## Data layout

Place `train.npz` and `public_test.npz` next to `train.py` and `predict.py`.
Both files must preserve the field names supplied by the organizers:
`embeddings` and, for the training set, `targets`.

The organizers' datasets are not duplicated in this archive. The included
weights are sufficient for inference; `train.npz` is needed only when training
the ensemble again from scratch.

## Training

```bash
python train.py
```

This command is the complete final training pipeline. It trains a four-stage
domain-adapted MLP ensemble, a class-balanced logistic-regression teacher, and
two ensembles of soft-pseudo-label students. It saves every weight in
`weights/`. Re-running the command reuses any completed saved weights.

## Prediction

```bash
python predict.py public_test.npz 
```

`predict.py` performs inference only. The output is an NPZ file with the
original `embeddings` and predicted `targets`, matching the required format.

## Closed test

When the closed test is named `private_test.npz`, retrain on the allowed
unlabelled pool and then generate its answer as follows:

```bash
python train.py --pseudo-tests public_test.npz private_test.npz --weights-dir weights_private
python predict.py private_test.npz --weights-dir weights_private 
```

The second command loads the saved weights and does not train a model.

## Final model

The final probabilities are

```text
0.25 * logistic-regression teacher
+ 0.25 * standard soft-pseudo-label student ensemble
+ 0.50 * confidence-weighted soft-pseudo-label student ensemble
```

The logistic teacher itself mixes `80%` MLP probability with `20%` logistic
regression probability before the student models are trained. The final hard
labels use a fixed `1.05` class-prior correction, whose class proportions are
saved in `weights/metadata.json`; therefore prediction needs no training data.
Class weighting, domain-adaptation weights, fixed seeds, and the saved
preprocessing statistics are all part of the training/inference code.
