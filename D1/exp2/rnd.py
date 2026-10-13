# Общий генератор случайных параметров и «плохое направление» для отбора
from common import *
def bad_dir():
    b5 = probe('blend5')
    return np.mean([(probe(k) - b5) / rmse(probe(k), b5) for k in
                    ['gam_logit', 'lgb_linear_n1200', 'lgb_extra_n2000_5s', 'mlp_w32_5s', 'cb_d6', 'extra_n2000']], 0)
def rand_lgb(rng):
    return lgbp(mcs=int(rng.choice([20, 30, 50, 75, 100])), n=int(rng.choice([1000, 1100, 1200, 1300, 1400, 1600])), seed=int(rng.integers(1, 10 ** 6)),
                num_leaves=int(rng.choice([11, 15, 19, 23])), colsample_bytree=float(rng.choice([0.4, 0.5, 0.6, 0.7, 0.8])),
                subsample=float(rng.choice([0.7, 0.8, 0.9, 1.0])), reg_lambda=float(rng.choice([0, 1, 5, 10])),
                min_split_gain=float(rng.choice([0, 2, 5])), max_bin=int(rng.choice([63, 127, 255])))
