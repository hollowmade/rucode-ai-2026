# Логит-шкала vs сырая шкала для настроенного LightGBM
from common import *
raw = np.clip(fit_pred(lgbp(), X, y, Xte), 0, 100)
lg = expit(fit_pred(lgbp(), X, logit(y), Xte))
b, g = probe('blend5'), probe('gam_logit')
print('raw vs blend5 %.3f | logit vs blend5 %.3f | logit vs raw %.3f | logit vs gam %.3f' % (rmse(raw, b), rmse(lg, b), rmse(lg, raw), rmse(lg, g)))
for lo, hi in [(0, 30), (30, 50), (50, 70), (70, 85), (85, 95), (95, 101)]:
    m = (b >= lo) & (b < hi); print(lo, hi, m.sum(), 'logit-raw %.2f   gam-raw %.2f' % ((lg - raw)[m].mean(), (g - raw)[m].mean()))
# CV: та же пара на одинаковых фолдах
o_raw = cv(lambda a, ya, bb: fit_pred(lgbp(), a, ya, bb))
o_lg = expit(cv(lambda a, ya, bb: fit_pred(lgbp(), a, logit(ya), bb)))
o_g = np.load('../oof_exp1.npy')[1]
print('CV raw %.3f logit %.3f gam_logit %.3f' % (rmse(np.clip(o_raw, 0, 100)), rmse(o_lg), rmse(o_g)))
np.save('oof_lgb_raw_n1000.npy', o_raw); np.save('oof_lgb_logit_n1000.npy', o_lg)
