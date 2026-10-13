# Чем объясняется разница «гибкая модель − наша смесь» (на train OOF): деревце на разнице
from common import *
o_lin = cv(lambda a, ya, bb: fit_pred(lgbp(mcs=50, n=1200, linear_tree=True, linear_lambda=10), a, ya, bb))
o_l = np.load('oof_lgb_raw_n1000.npy'); g = np.load('../oof_exp1.npy')[1]
for name, v in [('linear-lgb', o_lin - o_l), ('gam-lgb', g - o_l)]:
    m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=7, min_child_samples=100, verbose=-1).fit(X, v)
    C = m.predict(X, pred_contrib=True); imp = np.abs(C[:, :-1]).mean(0); o = np.argsort(-imp)[:10]
    print(name, 'std %.2f' % v.std(), ' | '.join('%s %.2f' % (X.columns[i], imp[i]) for i in o))
    # форма по главному признаку
    for i in o[:3]:
        c = X.columns[i]; x = X[c].astype(float)
        try: q = pd.qcut(x, 6, duplicates='drop'); print('   ', c, pd.Series(v).groupby(q.values, observed=True).mean().round(2).tolist())
        except Exception: print('   ', c, pd.Series(v).groupby(x.values).mean().round(2).to_dict())
np.save('oof_lgb_linear.npy', o_lin)
