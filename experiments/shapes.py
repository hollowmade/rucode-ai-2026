# 3) Форма зависимостей: кривые EBM по каждому признаку -> ищем резкие пороги
import sys, os, warnings
sys.path.insert(0, '../B2'); os.chdir('../B2')
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from interpret.glassbox import ExplainableBoostingClassifier
from train import preprocess
warnings.filterwarnings('ignore')
train = pd.read_csv('train.csv'); y = train.accepted.values
X = preprocess(train, train.credit_score.median())
m = ExplainableBoostingClassifier(interactions=0, random_state=42, n_jobs=-1).fit(X, y)
imp = pd.Series(m.term_importances(), index=m.term_names_).sort_values(ascending=False)
print(imp.round(3).to_string())
num = [t for t in imp.index[:16] if m.feature_types_in_[m.feature_names_in_.index(t)] == 'continuous']
fig, axes = plt.subplots(4, 4, figsize=(18, 14)); axes = axes.ravel()
for ax, t in zip(axes, num):
    i = m.term_names_.index(t)
    edges = np.asarray(m.bins_[m.feature_names_in_.index(t)][0]); sc = m.term_scores_[i][1:-1]
    xs = np.concatenate([[X[t].min()], edges, [X[t].max()]])
    ax.step(xs[:len(sc)], sc, where='post'); ax.set_title(f'{t} ({imp[t]:.2f})'); ax.axhline(0, c='gray', lw=.5)
    if X[t].max() > 1e5: ax.set_xscale('symlog')
plt.tight_layout(); plt.savefig('../experiments/shapes.png', dpi=70)
