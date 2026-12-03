"""
Самопроверка scn_core.py на синтетических данных (данные CICIDS2017 не нужны, ~1 минута).
Проверяет: (1) векторизованный xi совпадает с прямой формулой; (2) решатели gram и lstsq дают близкие результаты;
(3) ошибка на обучении убывает; (4) точность на простой задаче; (5) экономный режим (блоки в float64, dtype=float32)
согласован с обычным; (6) кривая по валидации строится.
Запуск: python scn_selfcheck.py
"""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scn_core import SCN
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

# (1) xi: векторизованный расчёт против прямой формулы
E = Ttr - Ttr.mean(0); Xd = Xtr.astype(float)
lam, r, Lnext = 5.0, 0.9, 3
mu = (1 - r) / (Lnext + 1)
WT = lam * (2 * rng.random((d, 40)) - 1); bT = lam * (2 * rng.random(40) - 1)
H = expit(Xd @ WT + bT)
num_vec = (E.T @ H) ** 2 / np.einsum("nt,nt->t", H, H)
xi_vec = num_vec - ((1 - r - mu) * np.einsum("nm,nm->m", E, E))[:, None]
xi_loop = np.zeros((K, 40))
for t in range(40):
    g = H[:, t]
    for q in range(K):
        e = E[:, q]
        xi_loop[q, t] = (e @ g) ** 2 / (g @ g) - (1 - r - mu) * (e @ e)
check("xi векторизованный = прямая формула", np.allclose(xi_vec, xi_loop, rtol=1e-9, atol=1e-9),
      f"(макс. расхождение {np.abs(xi_vec - xi_loop).max():.2e})")

# (2),(3),(4) два решателя
res = {}
for solver in ("gram", "lstsq"):
    mdl = SCN(L_max=40, T_max=60, solver=solver, seed=3).fit(Xtr, Ttr)
    res[solver] = mdl
    rm = [h["rmse"] for h in mdl.history]
    acc = (mdl.predict(Xte) == yte).mean()
    check(f"{solver}: ошибка на обучении убывает", all(b <= a + 1e-9 for a, b in zip(rm, rm[1:])), f"({rm[0]:.3f} -> {rm[-1]:.3f})")
    check(f"{solver}: точность на отложенной части > 0.85", acc > 0.85, f"(acc={acc:.3f}, L={mdl.L})")
sg, sl = res["gram"].decision(Xte), res["lstsq"].decision(Xte)
check("gram и lstsq: близкие выходы (одинаковые узлы, сид 3)", np.abs(sg - sl).max() < 1e-3, f"(макс. расхождение {np.abs(sg - sl).max():.2e})")
chk = np.linalg.lstsq(res["gram"].Hs[:, :10], Ttr, rcond=None)[0]
check("beta_for(L) = МНК по первым L узлам", np.abs(res["gram"].beta_for(10) - chk).max() < 1e-4, f"({np.abs(res['gram'].beta_for(10) - chk).max():.2e})")

# (5) экономный режим: блочные суммы = обычные; dtype=float32 обучается
m = res["gram"]; h64 = m.Hs[:, 4].copy(); beta = m.beta_for(10)
g_norm, E_norm = m._gram_column(4, h64), m._residual(10, beta)
m.low_mem = True
import scn_core; old = scn_core.ROW_CHUNK; scn_core.ROW_CHUNK = 300
g_blk, E_blk = m._gram_column(4, h64), m._residual(10, beta)
scn_core.ROW_CHUNK = old; m.low_mem = False
check("блочные суммы (экономный режим) = обычные", np.allclose(g_norm, g_blk, rtol=1e-10, atol=1e-10) and np.allclose(E_norm, E_blk, rtol=1e-10, atol=1e-10))
m32 = SCN(L_max=40, T_max=60, solver="gram", seed=3, dtype="float32").fit(Xtr.astype(np.float32), Ttr)
acc32 = (m32.predict(Xte) == yte).mean(); rm32 = [h["rmse"] for h in m32.history]
check("dtype=float32: ошибка убывает, точность > 0.85", all(b <= a + 1e-6 for a, b in zip(rm32, rm32[1:])) and acc32 > 0.85, f"(acc={acc32:.3f})")

# (6) кривая по валидации
curve = SCN(L_max=20, T_max=40, seed=7).fit(Xtr, Ttr, X_val=Xte, eval_fn=lambda s: {"acc": float((s.argmax(1) == yte).mean())}, eval_every=5)
check("кривая по валидации: 4 чекпойнта (L=5,10,15,20)", [c["L"] for c in curve.curve] == [5, 10, 15, 20])
print("\nИТОГ:", "всё в порядке" if ok_all else "ЕСТЬ ОШИБКИ")
sys.exit(0 if ok_all else 1)
