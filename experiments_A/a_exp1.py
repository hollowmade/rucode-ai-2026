# Базовое решение (логистическая регрессия) на отложенной выборке
from common import *
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
Xtr, Xva, ytr, yva, classes = load()
print('классы:', classes.tolist(), ' train', Xtr.shape, ' valid', Xva.shape, flush=True)
t = time.time()
m = LogisticRegression(max_iter=1000, random_state=SEED, n_jobs=-1, class_weight='balanced').fit(Xtr, ytr)
report('LogReg balanced (как в базовом)', yva, m.predict(Xva), t)
print(classification_report(yva, m.predict(Xva), target_names=classes, digits=4))
t = time.time()
sc = StandardScaler().fit(Xtr)
m = LogisticRegression(max_iter=1000, random_state=SEED, n_jobs=-1, class_weight='balanced').fit(sc.transform(Xtr), ytr)
report('LogReg balanced + StandardScaler', yva, m.predict(sc.transform(Xva)), t)
