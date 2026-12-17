"""
Самопроверка dscn_core.py на синтетических данных (данные CICIDS2017 не нужны, несколько секунд).
Проверяет: (1) однослойная DeepSCN совпадает с SCN узел в узел; (2) каждый добавленный узел удовлетворяет ограничению;
(3) ошибка на обучении не растёт, в том числе при переходе к новому слою (статья, формула (12)); (4) вход слоя k -
выходы слоя k-1, decision() воспроизводит выход сети на обучении и для части узлов (L в середине слоя);
(5) beta_for(L) = МНК по первым L узлам; (6) точность на простой задаче, ослабленное ограничение (constraint="sum"), mu="global", lambdas_deep;
(7) экономный режим dtype=float32 согласован с обычным; (8) кривая по валидации и закрытие слоя без допустимых узлов;
(9) rank_ratio совпадает с рангом по SVD; (10) повтор эксперимента из статьи (раздел III): аппроксимация функции,
SCN с L = 200 и DeepSCN 4 x 50 (с mu="layer" и mu="global") - ошибка на test и степень дефицита ранга (рис. 2 и 3 статьи; печатается, не проверяется).
Запуск: python dscn_selfcheck.py
"""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scn_core import SCN
from dscn_core import DeepSCN, rank_ratio
from scipy.special import expit

ok_all = True
def check(name, cond, info=""):
    global ok_all
    ok_all &= bool(cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {info}")

rng = np.random.default_rng(0)
K, d, n = 4, 10, 3000
centers = rng.normal(size=(K, d)) * 1.2
y = rng.integers(0, K, n)
X = 1 / (1 + np.exp(-(centers[y] + rng.normal(size=(n, d)))))   # значения в (0,1)
T = np.eye(K)[y]
Xtr, Ttr, ytr, Xte, yte = X[:2000], T[:2000], y[:2000], X[2000:], y[2000:]

# (1) один слой = SCN (тот же сид: те же кандидаты, те же узлы, те же веса)
scn = SCN(L_max=30, T_max=50, seed=5).fit(Xtr, Ttr)
one = DeepSCN(layers=[30], T_max=50, seed=5).fit(Xtr, Ttr)
check("один слой = SCN: те же веса узлов", one.L == scn.L and np.array_equal(one.Ws[0], scn.W[:, :scn.L]) and np.array_equal(one.bs[0], scn.b[:scn.L]))
check("один слой = SCN: те же выходы", np.abs(one.decision(Xte) - scn.decision(Xte)).max() < 1e-12,
      f"(макс. расхождение {np.abs(one.decision(Xte) - scn.decision(Xte)).max():.1e})")

# основная модель для проверок (2)-(5): 3 слоя по 15 узлов
mdl = DeepSCN(layers=[15, 15, 15], T_max=60, seed=3).fit(Xtr, Ttr)
hist = mdl.history

# (2) ограничение: xi_q >= 0 для каждого выхода у каждого принятого узла
check("ограничение выполнено для каждого узла", all(h["xi_min"] >= 0 for h in hist), f"(мин. xi {min(h['xi_min'] for h in hist):.2e})")

# (3) ошибка не растёт, в том числе на первом узле нового слоя
rm = [h["rmse"] for h in hist]
check("ошибка на обучении не растёт", all(b <= a + 1e-9 for a, b in zip(rm, rm[1:])), f"({rm[0]:.3f} -> {rm[-1]:.3f})")
firsts = [i for i, h in enumerate(hist) if h["j"] == 1 and h["layer"] > 1]
check("первый узел нового слоя не увеличивает ошибку (формула (12))", all(rm[i] <= rm[i - 1] + 1e-9 for i in firsts),
      f"(слоёв {len(mdl.sizes)}, узлов {mdl.sizes})")

# (4) каскад: вход слоя 2 - выходы слоя 1; decision = выход на обучении; часть узлов
H1 = expit(Xtr @ mdl.Ws[0] + mdl.bs[0])
H2 = expit(H1 @ mdl.Ws[1] + mdl.bs[1])
s1, s2 = mdl.sizes[0], mdl.sizes[0] + mdl.sizes[1]
check("вход слоя 2 = выходы слоя 1", np.allclose(H1, mdl.Hs[:, :s1], atol=1e-12) and np.allclose(H2, mdl.Hs[:, s1:s2], atol=1e-12))
check("decision() = H @ beta на обучении", np.abs(mdl.decision(Xtr) - mdl.Hs[:, :mdl.L] @ mdl.beta).max() < 1e-9)
Lp = s1 + 7                                                          # середина второго слоя
manual = mdl.Hs[:, :Lp] @ mdl.beta_for(Lp)
check("decision(L) для L в середине слоя", mdl.architecture(Lp) == [s1, 7] and np.abs(mdl.decision(Xtr, L=Lp) - manual).max() < 1e-9,
      f"(архитектура {mdl.architecture(Lp)})")

# (5) beta_for(L) = МНК по первым L узлам (узлы разных слоёв). Сравниваются выходы сети, а не коэффициенты: столбцы
#     почти коллинеарны, и коэффициенты решения с малой регуляризацией (solver=gram) могут отличаться при том же выходе
chk = np.linalg.lstsq(mdl.Hs[:, :Lp], Ttr, rcond=None)[0]
dev = np.abs(mdl.Hs[:, :Lp] @ (mdl.beta_for(Lp) - chk)).max()
check("beta_for(L) = МНК по первым L узлам (выходы)", dev < 1e-3, f"({dev:.2e})")

# (6) точность; ослабленное ограничение
acc = (mdl.predict(Xte) == yte).mean()
check("точность на отложенной части > 0.85", acc > 0.85, f"(acc={acc:.3f}, L={mdl.L})")
msum = DeepSCN(layers=[15, 15, 15], T_max=60, seed=3, constraint="sum").fit(Xtr, Ttr)
acc_s = (msum.predict(Xte) == yte).mean()
check("constraint=sum: сумма xi >= 0 у каждого узла, точность > 0.85",
      all(h["xi_sum"] >= 0 for h in msum.history) and acc_s > 0.85, f"(acc={acc_s:.3f})")
mglob = DeepSCN(layers=[15, 15, 15], T_max=60, seed=3, mu="global").fit(Xtr, Ttr)
check("mu=global: ограничение выполнено, точность > 0.85", all(h["xi_min"] >= 0 for h in mglob.history) and (mglob.predict(Xte) == yte).mean() > 0.85,
      f"(acc={(mglob.predict(Xte) == yte).mean():.3f})")
mld = DeepSCN(layers=[10, 10], T_max=60, seed=3, lambdas=[0.5, 1], lambdas_deep=[2, 4]).fit(Xtr, Ttr)
lam1 = {h["lam"] for h in mld.history if h["layer"] == 1}; lam2 = {h["lam"] for h in mld.history if h["layer"] == 2}
check("lambdas_deep: слой 1 - из lambdas, слой 2 - из lambdas_deep", lam1 <= {0.5, 1} and lam2 <= {2, 4} and len(lam2) > 0, f"(слой 1: {sorted(lam1)}, слой 2: {sorted(lam2)})")

# (7) экономный режим
m32 = DeepSCN(layers=[15, 15, 15], T_max=60, seed=3, dtype="float32").fit(Xtr.astype(np.float32), Ttr)
acc32 = (m32.predict(Xte) == yte).mean(); rm32 = [h["rmse"] for h in m32.history]
check("dtype=float32: ошибка не растёт, точность > 0.85", all(b <= a + 1e-6 for a, b in zip(rm32, rm32[1:])) and acc32 > 0.85, f"(acc={acc32:.3f})")

# (8) кривая по валидации; слой без допустимых узлов закрывается, начинается следующий
cv = DeepSCN(layers=[10, 10], T_max=40, seed=7).fit(Xtr, Ttr, X_val=Xte, eval_fn=lambda s: {"acc": float((s.argmax(1) == yte).mean())}, eval_every=5)
check("кривая: чекпойнты L=5,10,15,20, номер слоя", [c["L"] for c in cv.curve] == [5, 10, 15, 20] and [c["layer"] for c in cv.curve] == [1, 1, 2, 2])
acc_curve, acc_dec = cv.curve[-1]["acc"], float((cv.predict(Xte) == yte).mean())
check("кривая: точность в последнем чекпойнте = predict()", abs(acc_curve - acc_dec) < 1e-3, f"({acc_curve:.4f} / {acc_dec:.4f})")
hard = DeepSCN(layers=[40, 5], T_max=3, lambdas=[0.5, 1], r_list=[0.9, 0.99, 0.999], seed=0).fit(Xtr, Ttr)   # мало кандидатов: слой 1 закроется раньше
check("слой без допустимого узла закрывается, строится следующий", hard.sizes[0] < 40 and len(hard.sizes) == 2,
      f"(узлов по слоям {hard.sizes}; {hard.layer_stop[0]}; итог: {hard.stop_reason})")

# (9) rank_ratio по матрице Грама = ранг по SVD с тем же порогом
L = mdl.L; s = np.linalg.svd(mdl.Hs[:, :L], compute_uv=False)
rk_svd = int((s > s.max() * np.sqrt(L * np.finfo(float).eps)).sum())
check("rank_ratio = ранг по SVD", abs(rank_ratio(mdl.G, L) * L - rk_svd) <= 1, f"({rank_ratio(mdl.G, L) * L:.0f} / {rk_svd})")

# (10) эксперимент из статьи (раздел III): f(x) на [0, 1], 1000 точек train и 1000 test, сигмоида, R = {1 - 10^-k}, k = 1..7
f = lambda x: 0.2 * np.exp(-(10 * x - 4) ** 2) + 0.5 * np.exp(-(80 * x - 40) ** 2) + 0.3 * np.exp(-(80 * x - 20) ** 2)
R = [1 - 10.0 ** -k for k in range(1, 8)]
# p считается двумя способами: rank_ratio (по матрице Грама, порог s_max * sqrt(L * eps), так считается в 13_dscn_experiments.py)
# и по SVD с порогом numpy/MATLAB по умолчанию (s_max * max(N, L) * eps; так, видимо, считалось в статье)
print("\nЭксперимент из статьи (раздел III): RMSE на test при L = 50, 100, 200 узлах; p = rank(H)/L при L = 100 и 200")
print("(p_G - по матрице Грама, p_svd - по SVD с порогом по умолчанию; L_fin - число узлов, на котором обучение остановилось;")
print(" Deep/glob - DeepSCN с mu=\"global\": mu считается по номеру узла в сети, как в SCN)")
print(" сид | модель    | L_fin | RMSE(50) RMSE(100) RMSE(200) | p_G(100) p_G(200) | p_svd(100) p_svd(200)")
for seed in range(3):
    g = np.random.default_rng(100 + seed)
    xtr, xte = g.random((1000, 1)), g.random((1000, 1))
    ttr = f(xtr)
    for name, model in (("SCN", SCN(L_max=200, T_max=50, r_list=R, seed=seed)), ("DeepSCN", DeepSCN(layers=[50] * 4, T_max=50, r_list=R, seed=seed)),
                        ("Deep/glob", DeepSCN(layers=[50] * 4, T_max=50, r_list=R, mu="global", seed=seed))):
        model.fit(xtr, ttr)
        rm_ = [np.sqrt(np.mean((model.decision(xte, L=k) - f(xte)) ** 2)) if k <= model.L else np.nan for k in (50, 100, 200)]
        pg = [rank_ratio(model.G, k) if k <= model.L else np.nan for k in (100, 200)]
        ps = [np.linalg.matrix_rank(model.Hs[:, :k]) / k if k <= model.L else np.nan for k in (100, 200)]
        print(f" {seed:3d} | {name:9s} | {model.L:5d} |   {rm_[0]:.4f}    {rm_[1]:.4f}    {rm_[2]:.4f} |"
              f"    {pg[0]:.3f}    {pg[1]:.3f} |      {ps[0]:.3f}      {ps[1]:.3f}")
print("\nИТОГ:", "всё в порядке" if ok_all else "ЕСТЬ ОШИБКИ")
sys.exit(0 if ok_all else 1)
