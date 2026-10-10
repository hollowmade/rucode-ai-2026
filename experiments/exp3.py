# Простые формы: сплайны с 3 узлами, линейная модель с логарифмами и age^2, L1-отбор
import sys; sys.argv = ['x', '../Task_B_Sber/train.csv']
exec(open('exp1.py', encoding='utf-8').read().split('res = {}')[0])
X['age2'] = (X['age'] - 40) ** 2
LOGS = ['log_monthly_income', 'log_average_monthly_balance', 'log_smartphone_price', 'log_city_population', 'log_loan_amount']
RAW_LOGGED = ['monthly_income', 'average_monthly_balance', 'smartphone_price', 'city_population', 'loan_amount']
LIN = [c for c in NUM if c not in RAW_LOGGED] + ['age2']

def lin(C, cols, penalty='l2'):
    def fp(Xtr, ytr, Xva):
        ct = ColumnTransformer([('num', StandardScaler(), cols), ('oh', OneHotEncoder(handle_unknown='ignore'), CATS)])
        m = make_pipeline(ct, LogisticRegression(C=C, penalty=penalty, solver='liblinear' if penalty == 'l1' else 'lbfgs', max_iter=5000))
        return m.fit(Xtr, ytr).predict_proba(Xva)[:, 1]
    return fp
for C in [0.3, 1, 3]:
    report(f'GAM knots=3 C={C}', cv(gam(C, 3)))
for C in [0.1, 1, 10]:
    report(f'LR log+age2 C={C}', cv(lin(C, LIN)))
for C in [0.1, 0.3, 1]:
    report(f'LR log+age2 L1 C={C}', cv(lin(C, LIN, 'l1')))
# коэффициенты L1 на всех данных: какие признаки реально нужны
ct = ColumnTransformer([('num', StandardScaler(), LIN), ('oh', OneHotEncoder(handle_unknown='ignore'), CATS)])
m = make_pipeline(ct, LogisticRegression(C=0.3, penalty='l1', solver='liblinear')).fit(X, y)
coef = pd.Series(m[-1].coef_[0], index=m[0].get_feature_names_out()).sort_values()
print(coef.round(2).to_string())
