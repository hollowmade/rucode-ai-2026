# Сборка списка моделей финальной смеси D2 (ровно состав пробы blend13_rand_f015_176, 84.54)
import json, sys
sys.path.insert(0, '..')
from common import lgbp
from train import CONFIGS, params as old_params
members = []
# 1) 5 вариантов старого финала (D1, 82.26); у двух — среднее по 5 сидам
for mcs, n, seeds in CONFIGS:
    members.append({'name': f'd1_mcs{mcs}_n{n}', 'models': [old_params(mcs, n, s) for s in seeds]})
# 2) 2 варианта из blend7
members.append({'name': 'mcs30_n1400', 'models': [lgbp(mcs=30, n=1400)]})
members.append({'name': 'ss1_cs05_n1200', 'models': [lgbp(mcs=50, n=1200, subsample=1.0)]})
# 3) 6 вариантов из blend13
for name, p in [('msg5_n1200', lgbp(mcs=50, n=1200, min_split_gain=5)), ('mb63_n1200', lgbp(mcs=50, n=1200, max_bin=63)),
                ('l2_10_n1400', lgbp(mcs=50, n=1400, reg_lambda=10)), ('mcs20_n1400', lgbp(mcs=20, n=1400)),
                ('cs08_n1200', lgbp(mcs=50, n=1200, colsample_bytree=0.8)), ('mcs50_n1400', lgbp(mcs=50, n=1400))]:
    members.append({'name': name, 'models': [p]})
# 4) 176 случайных вариантов (из 240), прошедших отбор
k = 0
for f in ['rand_cfg.json', 'rand2_cfg.json']:
    for p, c in json.load(open(f)):
        if c <= 0.15: members.append({'name': f'rand{k:03d}', 'models': [p]}); k += 1
print('вариантов', len(members), 'случайных', k, 'моделей', sum(len(m['models']) for m in members))
json.dump(members, open('../../D2/configs.json', 'w'), indent=1)
