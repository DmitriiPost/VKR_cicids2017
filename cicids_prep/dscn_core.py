"""
dscn_core.py: Deep Stochastic Configuration Network (Wang & Li, «Deep Stochastic Configuration Networks with Universal
Approximation Property», IJCNN 2018; ранняя версия arXiv:1702.05639).

Модель: n скрытых слоёв; вход k-го слоя - выходы (k-1)-го слоя (x^(0) = x), и ВСЕ узлы всех слоёв напрямую связаны
с выходом (статья, формула (3)):

    f(x) = sum_k sum_j beta_j^(k) * sigmoid(w_j^T x^(k-1) + b_j),     x^(k) = [phi_k,1(x^(k-1)), ..., phi_k,L_k(x^(k-1))].

Узлы добавляются по одному в текущий слой (Алгоритм 1). Кандидат (w, b) для j-го узла слоя допустим, если
(формулы (5), (6), (15))

    xi_q = (e_q^T h)^2 / (h^T h) - (1 - r - mu_j) * e_q^T e_q  >= 0  для КАЖДОГО выхода q,     mu_j = (1 - r) / (j + 1),

где e_q - невязка всей сети (узлы всех слоёв) по выходу q, h - выход кандидата на входе текущего слоя, j - номер узла
внутри слоя (при mu="global" вместо j берётся номер узла во всей сети, как в SCN). При constraint="sum" достаточно sum_q xi_q >= 0 (ослабленное условие, статья, раздел II.B). Из допустимых
кандидатов берётся кандидат с максимальной суммой xi_q. После каждого узла выходные веса ВСЕХ узлов всех слоёв
пересчитываются глобальным МНК (формула (8), шаг 22 Алгоритма 1).

Слой закрывается, когда в нём layers[n] узлов или когда допустимый узел не найден; тогда начинается следующий слой,
вход которого - выходы закрытого слоя, а невязка остаётся прежней (E_0^(n+1) = E_Ln^(n)). Если не найден первый узел
нового слоя, обучение останавливается.

Поиск узла повторяет scn_core.SCN._search; решатели МНК, экономный режим dtype="float32" и beta_for наследуются из
scn_core.SCN. При layers=[L] сеть совпадает с SCN(L_max=L) узел в узел (проверка в dscn_selfcheck.py).

Подробное описание (со ссылками на статью и строки кода): DSCN_IMPLEMENTATION.md.
"""
import time
import numpy as np
from scipy.special import expit
from scn_core import SCN, DEFAULT_LAMBDAS, DEFAULT_R

VAL_CHUNK = 100_000          # размер блока строк при расчёте активаций на val


def rank_ratio(G, L):
    """Степень дефицита ранга p = rank(H) / L (статья, раздел III.B) для первых L узлов по матрице Грама G = H^T H.
    Ранг - число собственных чисел G больше lam_max * L * eps, то есть сингулярных чисел H больше s_max * sqrt(L * eps):
    точнее по матрице Грама ранг не определить."""
    if L == 0:
        return float("nan")
    ev = np.linalg.eigvalsh(G[:L, :L])
    return int((ev > ev.max() * L * np.finfo(np.float64).eps).sum()) / L


class DeepSCN(SCN):
    def __init__(self, layers=(175, 175, 175, 175), T_max=100, lambdas=DEFAULT_LAMBDAS, r_list=DEFAULT_R,
                 constraint="each", mu="layer", lambdas_deep=None, solver="gram", ridge=1e-8, seed=0, block=50, dtype="float64",
                 tol=0.0):
        assert constraint in ("each", "sum") and mu in ("layer", "global") and len(layers) >= 1 and all(int(x) > 0 for x in layers)
        super().__init__(L_max=sum(int(x) for x in layers), T_max=T_max, lambdas=lambdas, r_list=r_list, solver=solver,
                         ridge=ridge, seed=seed, block=block, dtype=dtype)
        self.layer_max = [int(x) for x in layers]   # L_max^(n) по слоям
        self.constraint, self.mu, self.tol = constraint, mu, float(tol)
        # набор lambda для слоёв k > 1 (статья, заключение: диапазоны можно менять по слоям); None - тот же, что для слоя 1
        self.lambdas_deep = None if lambdas_deep is None else [float(x) for x in lambdas_deep]
        self.sizes = []            # фактическое число узлов в слоях
        self.Ws, self.bs = [], []  # по слою: W (d_k, L_k), b (L_k,); d_1 = d, d_k = L_(k-1)
        self.layer_stop = []       # по слою: почему слой закрыт

    # ---------------------------------------------------------------- поиск узла
    def _search(self, X, E, j, lambdas=None):
        """X - вход текущего слоя (N, d_k); E - невязка (N, m); j - индекс для mu_j (с 1): номер узла в слое или в сети;
        lambdas - набор lambda для этого слоя (None - self.lambdas)."""
        d = X.shape[1]
        ee = np.einsum("nm,nm->m", E, E)                      # ||e_q||^2, (m,)
        T = self.T_max
        for lam in (self.lambdas if lambdas is None else lambdas):
            WT = lam * (2 * self.rng.random((d, T)) - 1)
            bT = lam * (2 * self.rng.random(T) - 1)
            num = np.empty((E.shape[1], T))
            for s in range(0, T, self.block):                 # блоками по столбцам: ограничиваем память
                e = min(T, s + self.block)
                Hb = expit(X @ WT[:, s:e].astype(X.dtype) + bT[s:e].astype(X.dtype))
                if Hb.dtype != np.float64:
                    Hb = Hb.astype(np.float64)
                hh = np.einsum("nt,nt->t", Hb, Hb)
                with np.errstate(divide="ignore", invalid="ignore"):   # h = 0 (насыщение): xi = nan, кандидат недопустим
                    num[:, s:e] = (E.T @ Hb) ** 2 / hh
            for r in self.r_list:
                mu = (1.0 - r) / (j + 1)
                xi = num - ((1.0 - r - mu) * ee)[:, None]    # (m, T)
                xs = xi.sum(axis=0)
                ok = xi.min(axis=0) >= 0 if self.constraint == "each" else xs >= 0
                if ok.any():
                    s_ = np.where(ok, xs, -np.inf)
                    t = int(np.argmax(s_))
                    w, b = WT[:, t].copy(), float(bT[t])
                    h = expit(X @ w.astype(X.dtype) + X.dtype.type(b))
                    return w, b, h, {"lam": lam, "r": r, "n_ok": int(ok.sum()), "xi_sum": float(s_[t]),
                                     "xi_min": float(xi[:, t].min())}
        return None

    # ---------------------------------------------------------------- обучение
    def fit(self, X, T, X_val=None, eval_fn=None, eval_every=10, time_budget=None, verbose=0):
        """X: (N,d) в [0,1]; T: (N,m) one-hot. eval_fn(scores_val) -> dict метрик (кривая по числу узлов).
        time_budget: максимум секунд на поиск+пересчёт (без оценки на val); None - без ограничения."""
        X = np.ascontiguousarray(X, dtype=self.dtype)
        self.T = np.asarray(T, dtype=np.float64)
        N = X.shape[0]
        m, Lm = self.T.shape[1], self.L_max
        self.Hs = np.zeros((N, Lm), dtype=self.dtype)        # активации всех узлов всех слоёв (столбцы по порядку)
        self.G = np.zeros((Lm, Lm)); self.c = np.zeros((Lm, m))
        self.sizes, self.Ws, self.bs, self.layer_stop = [], [], [], []
        beta = np.zeros((0, m)); E = self.T.copy(); L = 0     # E_0^(1) = T
        store_val = X_val is not None and len(X_val) * Lm * 4 <= 1.5e9
        Hval = np.zeros((len(X_val), Lm), dtype=np.float32) if store_val else None
        t_total = time.perf_counter()
        Xin, Vin = X, X_val                                    # вход текущего слоя на train и на val
        for n, Ln_max in enumerate(self.layer_max):
            if n > 0:                                          # вход нового слоя - выходы предыдущего: x^(n) = Phi(x^(n-1))
                s0 = L - self.sizes[-1]
                Xin = np.ascontiguousarray(self.Hs[:, s0:L])
                Vin = np.ascontiguousarray(Hval[:, s0:L]) if store_val else None
            W = np.zeros((Xin.shape[1], Ln_max)); bl = np.zeros(Ln_max)
            lams = self.lambdas_deep if (n > 0 and self.lambdas_deep is not None) else self.lambdas
            j, stop = 0, ""
            while j < Ln_max:
                t0 = time.perf_counter()
                res = self._search(Xin, E, j + 1 if self.mu == "layer" else L + 1, lams)
                t1 = time.perf_counter()
                if res is None:
                    self.t_search += t1 - t0
                    stop = "поиск не нашёл допустимый узел"
                    break
                w, b, h, info = res
                W[:, j] = w; bl[j] = b; self.Hs[:, L] = h
                if self.solver == "gram":
                    h64 = self.Hs[:, L].astype(np.float64)
                    g = self._gram_column(L, h64)
                    self.G[:L, L] = g; self.G[L, :L] = g; self.G[L, L] = h64 @ h64
                    self.c[L, :] = h64 @ self.T
                    L += 1
                    beta = self._solve_gram(L)
                else:
                    L += 1
                    beta = np.linalg.lstsq(self.Hs[:, :L], self.T, rcond=None)[0]
                E = self._residual(L, beta)                    # невязка всей сети (все слои)
                t2 = time.perf_counter()
                j += 1
                self.t_search += t1 - t0; self.t_update += t2 - t1
                rmse = float(np.sqrt(np.sum(E ** 2) / N))
                self.history.append({"L": L, "layer": n + 1, "j": j, "t_search": t1 - t0, "t_update": t2 - t1,
                                     "rmse": rmse, **info})
                self.L = L; self.beta = beta
                self._commit_layer(n, W, bl, j)
                if X_val is not None:
                    te = time.perf_counter()
                    if store_val:
                        for s in range(0, len(Vin), VAL_CHUNK):
                            Hval[s:s + VAL_CHUNK, L - 1] = expit(np.asarray(Vin[s:s + VAL_CHUNK], dtype=np.float64) @ w + b)
                    if eval_fn is not None and (L % eval_every == 0 or L == Lm):
                        self.curve.append(self._checkpoint(L, beta, rmse, n + 1, Hval if store_val else None, X_val, eval_fn))
                    self.t_eval += time.perf_counter() - te
                if verbose and L % verbose == 0:
                    print(f"  L={L:4d} (слой {n + 1}, узел {j:3d}) rmse={rmse:.4f} search={self.t_search:7.1f}s "
                          f"update={self.t_update:6.1f}s", flush=True)
                if time_budget is not None and self.t_search + self.t_update > time_budget:
                    stop = self.stop_reason = f"остановлено по бюджету {time_budget:g} с"
                    break
                if self.tol > 0 and rmse <= self.tol:
                    stop = self.stop_reason = f"ошибка на обучении <= {self.tol:g}"
                    break
            if j == 0:                                         # не найден первый узел слоя: строить дальше нечего
                self.stop_reason = self.stop_reason or (f"поиск не нашёл первый узел слоя {n + 1}" if n > 0 else stop)
                break
            self.layer_stop.append(stop or "достигнут L_max слоя")
            if self.stop_reason:                               # бюджет времени или tol
                break
        if not self.stop_reason:
            self.stop_reason = "построены все слои"
        if X_val is not None and eval_fn is not None and L > 0 and (not self.curve or self.curve[-1]["L"] != L):
            te = time.perf_counter()
            self.curve.append(self._checkpoint(L, beta, self.history[-1]["rmse"], len(self.sizes),
                                               Hval if store_val else None, X_val, eval_fn))
            self.t_eval += time.perf_counter() - te
        self.t_wall = time.perf_counter() - t_total
        return self

    def _commit_layer(self, n, W, b, j):
        """Сохраняет первые j узлов слоя n (слой может закрыться в любой момент)."""
        if len(self.sizes) == n:
            self.sizes.append(0); self.Ws.append(None); self.bs.append(None)
        self.sizes[n] = j; self.Ws[n] = W[:, :j]; self.bs[n] = b[:j]

    def _checkpoint(self, L, beta, rmse, layer, Hval, X_val, eval_fn):
        scores = Hval[:, :L] @ beta.astype(np.float32) if Hval is not None else self.decision(X_val, L, beta)
        rank = rank_ratio(self.G, L) if self.solver == "gram" else float("nan")
        return {"L": L, "layer": layer, "train_time": self.t_search + self.t_update, "rmse": rmse, "rank_ratio": rank,
                **eval_fn(scores)}

    # ---------------------------------------------------------------- архитектура и предсказание
    def architecture(self, L=None):
        """Число узлов по слоям у модели из первых L узлов, например [175, 175, 42]."""
        L = self.L if L is None else L
        out = []
        for s in self.sizes:
            if L <= 0:
                break
            out.append(min(s, L)); L -= s
        return out

    def decision(self, X, L=None, beta=None, chunk=50000):
        """Выход сети из первых L узлов: слои считаются по очереди, выходы всех узлов идут в линейный слой."""
        L = self.L if L is None else L
        beta = self.beta if (beta is None and L == self.L) else (self.beta_for(L) if beta is None else beta)
        arch = self.architecture(L)
        out = np.empty((len(X), beta.shape[1]), dtype=np.float64)
        for s in range(0, len(X), chunk):
            A, hs = np.asarray(X[s:s + chunk], dtype=np.float64), []
            for k, nk in enumerate(arch):
                A = expit(A @ self.Ws[k][:, :nk] + self.bs[k][:nk])   # x^(k) = Phi(x^(k-1))
                hs.append(A)
            out[s:s + chunk] = np.hstack(hs) @ beta
        return out
