# Форма вклада главных непрерывных признаков (SHAP финальной модели) с мелким шагом: ищем ступеньки
from common import *
m = lgb.Booster(model_file='../weights/lgb_mcs100_n1200_seed42.txt')
C = m.predict(X, pred_contrib=True); cols = list(X.columns)
for f in ['digital_behavior_score', 'internet_activity', 'mobile_app_usage', 'online_payments_ratio', 'marketing_response',
          'years_with_company', 'financial_literacy', 'regional_risk', 'occupation_risk']:
    x = X[f].astype(float).values; c = C[:, cols.index(f)]
    q = pd.qcut(x, 20, duplicates='drop'); s = pd.Series(c).groupby(q, observed=True).mean()
    edges = [iv.right for iv in s.index]
    print('%-24s' % f, ' '.join('%.0f:%+.1f' % (e, v) for e, v in zip(edges, s.values)))
    # уникальные значения лучших сплитов
    md = m.dump_model(); thr = []
    def walk(n):
        if 'split_feature' in n:
            if cols[n['split_feature']] == f: thr.append((n['threshold'], n['split_gain']))
            walk(n['left_child']); walk(n['right_child'])
    for t in md['tree_info']: walk(t['tree_structure'])
    th = pd.DataFrame(thr, columns=['t', 'g']); th['t'] = th.t.round(0); top = th.groupby('t').g.sum().sort_values(ascending=False).head(6)
    print('   сильнейшие пороги:', ', '.join('%.0f (%.0f)' % (k, v) for k, v in top.items()))
