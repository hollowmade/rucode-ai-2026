# Сравнение формы вкладов признаков в логит: линейные, сплайны разной гибкости; метрика — log-loss и F1 по 3×5 CV
from b_common import *
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler
from sklearn.metrics import log_loss
def mk(knots, degree, C, base=False):
    def f(Xa, ya, Xb):
        num = [c for c in Xa.columns if c not in T.CAT_COLS]
        if base: num = [c for c in num if c not in ('income_per_family_member', 'loan_to_income', 'financial_activity', 'age_to_income')]
        spl = StandardScaler() if knots == 0 else make_pipeline(StandardScaler(), SplineTransformer(n_knots=knots, degree=degree, knots='quantile'))
        ct = ColumnTransformer([('s', spl, num), ('o', OneHotEncoder(handle_unknown='ignore'), T.CAT_COLS)])
        m = make_pipeline(ct, StandardScaler(with_mean=False), LogisticRegression(C=C, max_iter=5000)).fit(Xa, ya)
        return m.predict_proba(Xb)[:, 1]
    return f
