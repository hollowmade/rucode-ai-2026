# Продолжение жадного поиска взаимодействий от pairs.json (до 20)
import json, itertools
from b5_inter import *
pairs = [tuple(p) for p in json.load(open('pairs.json'))]; best = cv_ll_i(pairs); print('старт (%d пар) %.5f' % (len(pairs), best), flush=True)
cand = list(itertools.combinations(NUMI, 2))
while len(pairs) < 20:
    res = {pc: cv_ll_i(pairs + [pc]) for pc in cand if pc not in pairs}
    pc = min(res, key=res.get)
    print('шаг %d: %s×%s %.5f' % (len(pairs) + 1, pc[0], pc[1], res[pc]), flush=True)
    if res[pc] > best - 1e-4: print('прирост мал — стоп', flush=True); break
    pairs.append(pc); best = res[pc]
    json.dump(pairs, open('pairs20.json', 'w'))
ll, P = cv_ll_i(pairs, splits=(0, 1, 2), ret=True); F = f1s(P)
print('ИТОГ 3×5 CV: взаимодействий %d, log-loss %.4f  F1 %.4f (%s)' % (len(pairs), ll, F.mean(), ' '.join('%.4f' % v for v in F)), flush=True)
