# Вклады признаков (SHAP) у финальной модели: какие признаки важны и какой формы зависимость
from common import *
m = lgb.Booster(model_file='../weights/lgb_mcs100_n1200_seed42.txt')
C = m.predict(X, pred_contrib=True); names = list(X.columns) + ['bias']
imp = np.abs(C).mean(0); order = np.argsort(-imp)
print('bias %.2f' % C[0, -1])
for i in order[:30]:
    if names[i] == 'bias': continue
    x = X[names[i]]; c = C[:, i]
    if names[i] in CATS:
        s = pd.Series(c).groupby(x.astype(str).values).mean().round(2).to_dict()
    else:
        try: q = pd.qcut(x.astype(float), 6, duplicates='drop'); s = pd.Series(c).groupby(q.values, observed=True).mean().round(2).tolist()
        except Exception: s = ''
    print('%-24s |SHAP| %.2f  %s' % (names[i], imp[i], s))
