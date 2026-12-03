"""
scn_core.py: Stochastic Configuration Network (Wang & Li, 2017), вариант SC-III.

Модель: f(x) = sum_j beta_j * sigmoid(w_j^T x + b_j). Узлы добавляются по одному. Для нового узла случайно
генерируются кандидаты (w, b); допустимыми считаются те, для которых по КАЖДОМУ выходу q выполняется неравенство
(статья, формула (28))

    xi_q = (e_q^T g)^2 / (g^T g) - (1 - r - mu_L) * e_q^T e_q  >= 0,     mu_L = (1 - r) / (L + 1),

где e_q - текущая невязка по выходу q, g - выход кандидата на обучающих данных, L - номер добавляемого узла.
Из допустимых выбирается кандидат с максимальной суммой xi_q. После каждого узла выходные веса пересчитываются
глобально по всей обучающей выборке методом наименьших квадратов (SC-III).

Подробное сравнение со статьёй и кодом из архива (с номерами строк): processed/SCN_IMPLEMENTATION.md.

Режимы хранения:
  dtype="float64" (по умолчанию): обучающие данные и матрица активаций H хранятся в float64.
  dtype="float32": X и H хранятся в float32 (вдвое меньше памяти), а все суммы (матрица Грама, невязка) считаются
                   блоками в float64. Нужен для запуска на полной выборке; работает только с solver="gram".
"""
import time
import numpy as np
from scipy import linalg
from scipy.special import expit

DEFAULT_LAMBDAS = (1, 5, 15, 30, 50, 100, 150, 200)
DEFAULT_R = (0.9, 0.99, 0.999, 0.9999, 0.99999, 0.999999, 0.9999999, 0.99999999, 0.999999999)
ROW_CHUNK = 100_000          # размер блока строк в экономном режиме


class SCN:
    def __init__(self, L_max=200, T_max=100, lambdas=DEFAULT_LAMBDAS, r_list=DEFAULT_R, solver="gram",
                 ridge=1e-8, seed=0, block=50, dtype="float64"):
        assert solver in ("gram", "lstsq") and dtype in ("float64", "float32")
        assert not (dtype == "float32" and solver != "gram"), "dtype=float32 работает только с solver=gram"
        self.L_max, self.T_max = int(L_max), int(T_max)
        self.lambdas, self.r_list = [float(x) for x in lambdas], [float(x) for x in r_list]
        self.solver, self.ridge, self.block, self.dtype = solver, ridge, int(block), np.dtype(dtype)
        self.low_mem = (dtype == "float32")
        self.rng = np.random.default_rng(seed)
        self.L = 0
        self.history = []          # по узлу: время поиска и пересчёта, использованные lambda и r, число допустимых кандидатов
        self.curve = []            # чекпойнты оценки на val
        self.stop_reason = ""
        self.t_search = self.t_update = self.t_eval = 0.0

    # ---------------------------------------------------------------- поиск узла
    def _search(self, X, E, L_next):
        d = X.shape[1]
        ee = np.einsum("nm,nm->m", E, E)                      # ||e_q||^2, (m,)
        T = self.T_max
        for lam in self.lambdas:
            WT = lam * (2 * self.rng.random((d, T)) - 1)
            bT = lam * (2 * self.rng.random(T) - 1)
            num = np.empty((E.shape[1], T))
            for s in range(0, T, self.block):                 # блоками по столбцам: ограничиваем память
                e = min(T, s + self.block)
                Hb = expit(X @ WT[:, s:e].astype(X.dtype) + bT[s:e].astype(X.dtype))
                if Hb.dtype != np.float64:
                    Hb = Hb.astype(np.float64)
                hh = np.einsum("nt,nt->t", Hb, Hb)
                num[:, s:e] = (E.T @ Hb) ** 2 / hh
            for r in self.r_list:
                mu = (1.0 - r) / (L_next + 1)
                xi = num - ((1.0 - r - mu) * ee)[:, None]    # (m, T)
                ok = xi.min(axis=0) >= 0
                if ok.any():
                    s_ = np.where(ok, xi.sum(axis=0), -np.inf)
                    t = int(np.argmax(s_))
                    w, b = WT[:, t].copy(), float(bT[t])
                    h = expit(X @ w.astype(X.dtype) + X.dtype.type(b))
                    return w, b, h, {"lam": lam, "r": r, "n_ok": int(ok.sum()), "xi_sum": float(s_[t])}
        return None

    # ---------------------------------------------------------------- веса
    def _solve_gram(self, L):
        A = self.G[:L, :L].copy()
        A[np.diag_indices(L)] += self.ridge * np.trace(A) / L
        try:
            return linalg.solve(A, self.c[:L], assume_a="pos")
        except (linalg.LinAlgError, ValueError):
            return np.linalg.lstsq(A, self.c[:L], rcond=None)[0]

    def beta_for(self, L):
        """Выходные веса для первых L узлов (то же решение, что получалось бы после L-го узла)."""
        if self.solver == "gram":
            return self._solve_gram(L)
        return np.linalg.lstsq(self.Hs[:, :L], self.T, rcond=None)[0]

    def _gram_column(self, L, h64):
        """g = H[:, :L]^T h; в экономном режиме блоками в float64."""
        if not self.low_mem:
            return self.Hs[:, :L].T @ h64
        g = np.zeros(L)
        for s in range(0, len(h64), ROW_CHUNK):
            g += self.Hs[s:s + ROW_CHUNK, :L].astype(np.float64).T @ h64[s:s + ROW_CHUNK]
        return g

    def _residual(self, L, beta):
        if not self.low_mem:
            return self.T - self.Hs[:, :L] @ beta
        E = np.empty_like(self.T)
        for s in range(0, len(E), ROW_CHUNK):
            E[s:s + ROW_CHUNK] = self.T[s:s + ROW_CHUNK] - self.Hs[s:s + ROW_CHUNK, :L].astype(np.float64) @ beta
        return E

    # ---------------------------------------------------------------- обучение
    def fit(self, X, T, X_val=None, eval_fn=None, eval_every=10, time_budget=None, verbose=0):
        """X: (N,d) в [0,1]; T: (N,m) one-hot. eval_fn(scores_val) -> dict метрик (кривая по числу узлов).
        time_budget: максимум секунд на поиск+пересчёт (без оценки на val); None - без ограничения."""
        X = np.ascontiguousarray(X, dtype=self.dtype)
        self.T = np.asarray(T, dtype=np.float64)
        N, d = X.shape
        m, Lm = self.T.shape[1], self.L_max
        self.W = np.zeros((d, Lm)); self.b = np.zeros(Lm)
        self.Hs = np.zeros((N, Lm), dtype=self.dtype)
        self.G = np.zeros((Lm, Lm)); self.c = np.zeros((Lm, m))
        beta = np.zeros((0, m)); E = self.T.copy(); L = 0
        # кеш активаций на val (быстрее), если помещается в ~1.5 ГБ; иначе активации пересчитываются в чекпойнтах
        store_val = X_val is not None and len(X_val) * Lm * 4 <= 1.5e9
        Hval = np.zeros((len(X_val), Lm), dtype=np.float32) if store_val else None
        t_total = time.perf_counter()
        while L < Lm:
            t0 = time.perf_counter()
            res = self._search(X, E, L + 1)
            t1 = time.perf_counter()
            if res is None:
                self.stop_reason = "поиск не нашёл допустимый узел"
                self.t_search += t1 - t0
                break
            w, b, h, info = res
            self.W[:, L] = w; self.b[L] = b; self.Hs[:, L] = h
            if self.solver == "gram":
                h64 = self.Hs[:, L].astype(np.float64)       # ровно то, что хранится (согласованно с невязкой)
                g = self._gram_column(L, h64)
                self.G[:L, L] = g; self.G[L, :L] = g; self.G[L, L] = h64 @ h64
                self.c[L, :] = h64 @ self.T
                L += 1
                beta = self._solve_gram(L)
            else:
                L += 1
                beta = np.linalg.lstsq(self.Hs[:, :L], self.T, rcond=None)[0]
            E = self._residual(L, beta)
            t2 = time.perf_counter()
            self.t_search += t1 - t0; self.t_update += t2 - t1
            rmse = float(np.sqrt(np.sum(E ** 2) / N))
            self.history.append({"L": L, "t_search": t1 - t0, "t_update": t2 - t1, "rmse": rmse, **info})
            self.L = L; self.beta = beta
            if X_val is not None:
                te = time.perf_counter()
                if store_val:
                    for s in range(0, len(X_val), 100000):
                        Hval[s:s + 100000, L - 1] = expit(np.asarray(X_val[s:s + 100000], dtype=np.float64) @ w + b)
                if eval_fn is not None and (L % eval_every == 0 or L == Lm):
                    scores = Hval[:, :L] @ beta.astype(np.float32) if store_val else self.decision(X_val, L, beta)
                    self.curve.append({"L": L, "train_time": self.t_search + self.t_update, "rmse": rmse, **eval_fn(scores)})
                self.t_eval += time.perf_counter() - te
            if verbose and L % verbose == 0:
                print(f"  L={L:4d} rmse={rmse:.4f} search={self.t_search:7.1f}s update={self.t_update:6.1f}s", flush=True)
            if time_budget is not None and self.t_search + self.t_update > time_budget:
                self.stop_reason = f"остановлено по бюджету {time_budget:g} с"
                break
        if not self.stop_reason:
            self.stop_reason = "достигнут L_max"
        if X_val is not None and eval_fn is not None and L > 0 and (not self.curve or self.curve[-1]["L"] != L):
            te = time.perf_counter()
            scores = Hval[:, :L] @ beta.astype(np.float32) if store_val else self.decision(X_val, L, beta)
            self.curve.append({"L": L, "train_time": self.t_search + self.t_update, "rmse": self.history[-1]["rmse"], **eval_fn(scores)})
            self.t_eval += time.perf_counter() - te
        self.t_wall = time.perf_counter() - t_total
        return self

    # ---------------------------------------------------------------- предсказание
    def decision(self, X, L=None, beta=None, chunk=50000):
        L = self.L if L is None else L
        beta = self.beta if (beta is None and L == self.L) else (self.beta_for(L) if beta is None else beta)
        out = np.empty((len(X), beta.shape[1]), dtype=np.float64)
        W, b = self.W[:, :L], self.b[:L]
        for s in range(0, len(X), chunk):
            out[s:s + chunk] = expit(np.asarray(X[s:s + chunk], dtype=np.float64) @ W + b) @ beta
        return out

    def predict(self, X, L=None, beta=None):
        return self.decision(X, L, beta).argmax(axis=1)
