# Форма сплайна (степень, узлы) и смесь лучшего GAM с CatBoost
import sys; sys.argv = ['x', '../Task_B_Sber/train.csv']
src = open('exp1.py', encoding='utf-8').read().split('res = {}')[0]
src = src.replace("SplineTransformer(n_knots=knots, degree=3,", "SplineTransformer(n_knots=knots, degree=DEG,")
exec(src)
cb_oof = np.load('oof_exp1.npy')[5]
best = (0, None)
for DEG in [1, 2, 3]:
    for knots in [2, 3]:
        for C in [0.3, 1]:
            o = report(f'GAM deg={DEG} knots={knots} C={C}', cv(gam(C, knots)))
            s = max(f1_score(y, o >= t) for t in np.arange(.2, .8, .01))
            if s > best[0]: best = (s, o)
for w in [0.5, 0.7, 0.85]:
    report(f'blend GAM*{w}+CB', w * best[1] + (1 - w) * cb_oof)
