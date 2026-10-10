# Почему holdout 0.864, а Контест 0.7555?
# 1) EM-оценка долей классов в тесте (Saerens et al., 2002) по вероятностям A1
# 2) Adversarial validation: насколько хорошо отличается train от public_test
import sys; sys.path.insert(0, '../A1')
from common import *
import torch
from train import make_model
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score
saved = torch.load('../A1/weights/model.pt', weights_only=False)
classes = np.array(saved['classes'])
m = make_model(2048, 4); m.load_state_dict(saved['state_dict']); m.eval()
Xte = np.load(DATA + 'public_test.npz')['embeddings'].astype(np.float32)
with torch.no_grad(): P = torch.softmax(m(torch.tensor((Xte - saved['mu']) / saved['sd'])), 1).numpy()
print('предсказанные доли A1:', dict(zip(classes, np.bincount(P.argmax(1), minlength=4) / len(P))))
# модель обучалась с весами классов -> её "внутренний" априор равномерный
pi = np.full(4, .25)
for _ in range(200):
    post = P * pi / .25; post /= post.sum(1, keepdims=True); pi = post.mean(0)
print('EM-оценка долей классов в тесте:', dict(zip(classes, pi.round(3))))
print('доли после коррекции:', dict(zip(classes, np.bincount(post.argmax(1), minlength=4) / len(P))))
np.save('test_probs_A1.npy', P)
# adversarial: 6600 train vs 6600 test, логрегрессия на стандартизованных
Xtr = np.load(DATA + 'train.npz')['embeddings'][np.random.default_rng(0).choice(131000, 6600, replace=False)]
Xa = np.vstack([Xtr, Xte]); ya = np.r_[np.zeros(6600), np.ones(6600)]
Xa = (Xa - Xa.mean(0)) / (Xa.std(0) + 1e-6)
p = cross_val_predict(LogisticRegression(max_iter=300, C=0.1), Xa, ya, cv=3, method='predict_proba')[:, 1]
print(f'adversarial AUC (0.5 = неразличимы): {roc_auc_score(ya, p):.3f}')
