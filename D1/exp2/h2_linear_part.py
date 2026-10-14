# Из чего состоит «добавка», которую гладкие модели выучивают сверх LightGBM: линейная регрессия разницы на признаки
from common import *
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
num = [c for c in X.columns if c not in CATS]
Z = StandardScaler().fit(X[num].astype(float)); Ztr = Z.transform(X[num].astype(float)); Zte = Z.transform(Xte[num].astype(float))
o_l = np.clip(np.load('oof_lgb_raw_n1000.npy'), 0, 100); o_lin = np.clip(np.load('oof_lgb_linear.npy'), 0, 100); o_g = np.load('../oof_exp1.npy')[1]
b = probe('blend13_rand_f015_176')
res = {}
for name, D, V in [('linear', o_lin - o_l, probe('lgb_linear_n1200') - b), ('gam', o_g - o_l, probe('gam_logit') - b)]:
    m = RidgeCV(alphas=np.logspace(-2, 3, 11)).fit(Ztr, D)
    r2tr = 1 - ((D - m.predict(Ztr)) ** 2).mean() / D.var()
    pv = m.predict(Zte); r2te = 1 - ((V - pv) ** 2).mean() / V.var()
    co = pd.Series(m.coef_, index=num); top = co.abs().sort_values(ascending=False).head(10)
    print(f'{name}: R2 линейной части на train {r2tr:.2f}, та же формула на тесте объясняет {r2te:.2f} отклонения')
    print('   ', ', '.join('%s %+.2f' % (k, co[k]) for k in top.index))
    res[name] = co
print('согласие коэффициентов linear vs gam: corr %.2f' % np.corrcoef(res['linear'], res['gam'])[0, 1])
