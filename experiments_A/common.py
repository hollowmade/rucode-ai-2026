# Общая загрузка для экспериментов задачи A: фиксированное разбиение 80/20 (seed 42)
import sys, time
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, classification_report
sys.stdout.reconfigure(encoding='utf-8')
DATA = '../Task_A_MTS/A_public/'
SEED = 42

def load():
    d = np.load(DATA + 'train.npz')
    X, y = d['embeddings'], d['targets']
    classes = np.unique(y)
    yi = np.searchsorted(classes, y)
    Xtr, Xva, ytr, yva = train_test_split(X, yi, test_size=0.2, stratify=yi, random_state=SEED)
    return Xtr, Xva, ytr, yva, classes

def report(name, yva, pred, t0=None):
    s = f1_score(yva, pred, average='macro')
    print(f'{name:40s} macro-F1 = {s:.4f}' + (f'  ({time.time() - t0:.0f} c)' if t0 else ''), flush=True)
    return s
