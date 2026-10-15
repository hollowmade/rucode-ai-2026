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
for name, f in [('линейная LR', mk(0, 0, 1.0)), ('GAM 3 узла ст.2 C0.3 (как B3_1)', mk(3, 2, 0.3)),
                ('GAM 3 узла ст.2 без доп.признаков', mk(3, 2, 0.3, base=True)),
                ('GAM 5 узлов ст.3 C0.1', mk(5, 3, 0.1)), ('GAM 5 узлов ст.3 C0.03', mk(5, 3, 0.03)),
                ('GAM 8 узлов ст.3 C0.03', mk(8, 3, 0.03)), ('GAM 8 узлов ст.3 C0.01', mk(8, 3, 0.01))]:
    P = oof(f)
    ll = np.mean([log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)) for p in P]); F = f1s(P)
    print('%-36s log-loss %.4f  F1 %.4f (%s)' % (name, ll, F.mean(), ' '.join('%.4f' % v for v in F)), flush=True)
