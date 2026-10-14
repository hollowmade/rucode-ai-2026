# Сигмоида от линейной комбинации признаков: logit(y/100) = X·b + шум. CV и пробы (медиана и среднее)
from common import *
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.preprocessing import StandardScaler
num = [c for c in X.columns if c not in CATS]
def design(Xa, Xb):
    s = StandardScaler().fit(Xa[num].astype(float)); return s.transform(Xa[num].astype(float)), s.transform(Xb[num].astype(float))
L = np.log(y / (100 - y))     # y в (3, 99.8) — без обрезки
# CV: остаток в логит-шкале и RMSE в шкале 0–100 для медианы и среднего
o_z = np.zeros(len(y)); sig = []
for a, b in folds:
    A, B = design(X.iloc[a], X.iloc[b]); m = LinearRegression().fit(A, L[a]); o_z[b] = m.predict(B)
    sig.append(np.std(L[a] - m.predict(A)))
s = np.mean(sig); gh = np.polynomial.hermite_e.hermegauss(40)
mean_of = lambda z, s: 100 * (gh[1][None, :] / gh[1].sum() / 1 * (1 / (1 + np.exp(-(z[:, None] + s * gh[0][None, :]))))).sum(1) / 1
print('остаток в логит-шкале (CV) %.4f, шум по train %.4f' % (np.std(L - o_z), s))
print('CV RMSE 0–100: медиана 100·sigmoid(z) %.4f | среднее E[100·sigmoid(z+шум)] %.4f' % (rmse(expit(o_z)), rmse(mean_of(o_z, s))))
# Полное обучение и пробы
A, B = design(X, Xte); m = LinearRegression().fit(A, L); zt = m.predict(Xte if False else B); s_full = np.std(L - m.predict(A))
pm, pe = expit(zt), mean_of(zt, s_full)
b = probe('blend13_rand_f015_176')
print('σ шума (full) %.4f | vs рекорд: медиана %.3f, среднее %.3f' % (s_full, rmse(pm, b), rmse(pe, b)))
save('siglin_median', pm); save('siglin_mean', pe)
np.save('siglin_oof_z.npy', o_z)
