# Другие модели (SVM, MLP) на тех же признаках + разброс CV по разным разбиениям
import sys, os, warnings
sys.path.insert(0, '../B2'); os.chdir('../B2')
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, QuantileTransformer
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from train import preprocess, make_gam, CAT_COLS
warnings.filterwarnings('ignore')
train = pd.read_csv('train.csv'); y = train.accepted.values

def prep(num):
    return ColumnTransformer([('num', QuantileTransformer(output_distribution='normal', random_state=42), num),
                              ('oh', OneHotEncoder(handle_unknown='ignore'), CAT_COLS)])
MODELS = {
    'GAM': lambda num: make_gam(num),
    'SVM rbf C=1': lambda num: make_pipeline(prep(num), SVC(C=1, probability=True, random_state=42)),
    'SVM linear': lambda num: make_pipeline(prep(num), SVC(kernel='linear', C=0.1, probability=True, random_state=42)),
    'MLP 32': lambda num: make_pipeline(prep(num), MLPClassifier((32,), alpha=1.0, max_iter=2000, random_state=42)),
}
def cv(make, seed):
    oof = np.zeros(len(y))
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=seed).split(train, y):
        med = train.iloc[tr].credit_score.median()
        Xtr, Xva = preprocess(train.iloc[tr], med), preprocess(train.iloc[va], med)
        num = [c for c in Xtr.columns if c not in CAT_COLS]
        oof[va] = make(num).fit(Xtr, y[tr]).predict_proba(Xva)[:, 1]
    return oof
oofs = {}
for n, m in MODELS.items():
    oofs[n] = cv(m, 42); print(f'{n:14s} {f1_score(y, oofs[n] >= .5):.4f}', flush=True)
for a in ['SVM rbf C=1', 'MLP 32']:
    print(f'GAM + {a}: {f1_score(y, (oofs["GAM"] + oofs[a]) / 2 >= .5):.4f}')
s = [f1_score(y, cv(MODELS['GAM'], sd) >= .5) for sd in [1, 2, 3, 4, 5, 6]]
print(f'GAM на 6 разных разбиениях: {np.round(s, 4)}  среднее {np.mean(s):.4f}  разброс ±{np.std(s):.4f}')
