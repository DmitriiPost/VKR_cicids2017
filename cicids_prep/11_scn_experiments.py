"""
Этап 11. Эксперименты с SCN (SC-III, scn_core.py).

Для каждого сида: данные (exp_data.DataProvider) -> обучение SCN до --L-max узлов (кривая по val каждые --eval-every
узлов) -> выбор L* по макро-F1 на val (классы с >= --min-support потоков в val; при равенстве меньший L) ->
оценка на test при итоговом L и при L*. Время считается отдельно: поиск узлов, пересчёт весов, оценка на val.

Результаты (в --outdir):
  scn_<tag>.csv            по строке на сид: метрики test (итоговый L и L*), L*, время обучения и по шагам
  scn_<tag>_perclass.csv   P/R/F1 по классам на test (kind = final | bestval)
  scn_<tag>_curve.csv      кривая по val: L, время обучения, ошибка на обучении, accuracy и macro-F1 на val
  scn_<tag>_nodes.csv      по узлу: время поиска и пересчёта, использованные lambda и r, число допустимых кандидатов

Запуск (основной набор: дубликаты по признакам модели, без Destination Port, 15 классов):
  python 11_scn_experiments.py --clean data/processed-dedup-on/clean.parquet --protocol time \
      --split data/processed-dedup-on/split_time.parquet --tag time_cap20000 --cap 20000 \
      --outdir data/processed-dedup-on/checks
  python 11_scn_experiments.py --clean data/processed-dedup-on/clean.parquet --protocol random --dedup-on model \
      --tag random_cap20000 --cap 20000 --outdir data/processed-dedup-on/checks

Запуск без ограничения на класс («на полную»): --cap 0 --dtype float32 (экономный режим, нужен 1 сид и достаточно памяти):
  python 11_scn_experiments.py --clean data/processed-dedup-on/clean.parquet --protocol time \
      --split data/processed-dedup-on/split_time.parquet --tag time_full --cap 0 --dtype float32 --seeds 0 \
      --outdir data/processed-dedup-on/checks
"""
import argparse, os, platform, sys, time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from scn_core import SCN, DEFAULT_LAMBDAS, DEFAULT_R
from exp_data import DataProvider, load_module


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", required=True)
    ap.add_argument("--protocol", choices=["time", "random"], required=True,
                    help="time = C (stratified temporal split), random = A (случайное, разбиение строится по сиду)")
    ap.add_argument("--split", default=None, help="для time: parquet с разбиением (03_make_splits.py --protocol time)")
    ap.add_argument("--dedup-on", choices=["all", "model"], default="all", help="только для random (как в 03_make_splits.py)")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--outdir", default="checks")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--cap", type=int, default=20000, help="потоков на класс в train; 0 = без ограничения")
    ap.add_argument("--L-max", type=int, default=500)
    ap.add_argument("--T-max", type=int, default=100)
    ap.add_argument("--lambdas", type=float, nargs="+", default=list(DEFAULT_LAMBDAS))
    ap.add_argument("--r", type=float, nargs="+", default=list(DEFAULT_R))
    ap.add_argument("--solver", choices=["gram", "lstsq"], default="gram")
    ap.add_argument("--dtype", choices=["float64", "float32"], default="float64",
                    help="float32 - экономный по памяти режим (X и матрица активаций в float32, суммы в float64); для запуска на полной выборке")
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--time-budget", type=float, default=None, help="макс. секунд на поиск+пересчёт весов в одном запуске")
    ap.add_argument("--min-support", type=int, default=50)
    ap.add_argument("--verbose", type=int, default=50, help="печатать прогресс каждые N узлов (0 = нет)")
    a = ap.parse_args()
    if a.protocol == "time" and not a.split:
        ap.error("для --protocol time нужен --split")
    os.makedirs(a.outdir, exist_ok=True)
    base = os.path.join(a.outdir, f"scn_{a.tag}")
    for suf in ["", "_perclass", "_curve", "_nodes"]:
        if os.path.exists(base + suf + ".csv"):
            os.remove(base + suf + ".csv")
    rfm = load_module("08_rf_seeds.py", "rf_seeds")
    t0 = time.perf_counter()
    prov = DataProvider(a.clean, a.protocol, a.split, a.dedup_on)
    print(f"[{a.tag}] данные подготовлены за {time.perf_counter()-t0:.0f} с; классов {prov.K}, признаков {len(prov.feats)}", flush=True)
    names, K = prov.names, prov.K
    mkey = f"__MACRO_F1_support>={a.min_support}__"

    def metrics_of(y, yp):
        rows = rfm.evaluate(y, yp, names, a.min_support)
        by = {r["class"]: r for r in rows}
        return rows, {"acc": by["__ACCURACY__"]["F1"], "macro_f1_all": by["__MACRO_F1_all_classes__"]["F1"],
                      "macro_f1_ge_support": by[mkey]["F1"],
                      "f1_portscan": by["PortScan"]["F1"] if "PortScan" in by else np.nan}

    for seed in a.seeds:
        ts = time.perf_counter()
        D = prov.get(seed, a.cap)
        t_data = time.perf_counter() - ts
        ytr, yva, yte = D["ytr"], D["yva"], D["yte"]
        model = SCN(L_max=a.L_max, T_max=a.T_max, lambdas=a.lambdas, r_list=a.r, solver=a.solver, dtype=a.dtype, seed=seed)
        print(f"[{a.tag}] seed {seed}: train {len(ytr)} (из {D['n_train_full']}), val {len(yva)}, test {len(yte)}, подготовка {t_data:.0f} с", flush=True)
        model.fit(D["Xtr"], np.eye(K)[ytr], X_val=D["Xva"], eval_fn=lambda s: metrics_of(yva, s.argmax(axis=1))[1],
                  eval_every=a.eval_every, time_budget=a.time_budget, verbose=a.verbose)
        curve = pd.DataFrame(model.curve)
        best = curve.sort_values(["macro_f1_ge_support", "L"], ascending=[False, True]).iloc[0]
        L_best = int(best["L"])
        t_train = model.t_search + model.t_update
        # test: итоговый L и L*
        tp = time.perf_counter()
        yp_final = model.predict(D["Xte"])
        t_pred = time.perf_counter() - tp
        yp_best = model.predict(D["Xte"], L=L_best)
        rows_f, m_f = metrics_of(yte, yp_final)
        rows_b, m_b = metrics_of(yte, yp_best)
        row = {"tag": a.tag, "protocol": a.protocol, "seed": seed, "cap": a.cap, "solver": a.solver,
               "dtype": a.dtype, "L_max": a.L_max, "T_max": a.T_max, "n_train": len(ytr), "n_train_full": D["n_train_full"], "n_val": len(yva),
               "n_test": len(yte), "L_final": model.L, "L_best_val": L_best, "val_macro_f1_at_best": float(best["macro_f1_ge_support"]),
               "stop_reason": model.stop_reason,
               **{f"test_final_{k}": v for k, v in m_f.items()}, **{f"test_best_{k}": v for k, v in m_b.items()},
               "train_time_s": t_train, "search_time_s": model.t_search, "update_time_s": model.t_update,
               "time_per_node_s": t_train / max(model.L, 1), "eval_val_time_s": model.t_eval, "predict_test_time_s": t_pred,
               "data_prep_time_s": t_data, "wall_time_s": model.t_wall, "n_cpu": os.cpu_count(), "machine": platform.processor() or platform.machine()}
        pd.DataFrame([row]).to_csv(base + ".csv", mode="a", header=not os.path.exists(base + ".csv"), index=False)
        pc = pd.concat([pd.DataFrame(rows_f).assign(kind="final"), pd.DataFrame(rows_b).assign(kind="bestval")]).assign(tag=a.tag, seed=seed)
        pc.to_csv(base + "_perclass.csv", mode="a", header=not os.path.exists(base + "_perclass.csv"), index=False)
        curve.assign(tag=a.tag, seed=seed).to_csv(base + "_curve.csv", mode="a", header=not os.path.exists(base + "_curve.csv"), index=False)
        pd.DataFrame(model.history).assign(tag=a.tag, seed=seed).to_csv(base + "_nodes.csv", mode="a", header=not os.path.exists(base + "_nodes.csv"), index=False)
        print(f"[{a.tag}] seed {seed}: L={model.L} (L*={L_best}), test macro-F1 {m_f['macro_f1_all']:.4f} (L*: {m_b['macro_f1_all']:.4f}), "
              f"F1 PortScan {m_f['f1_portscan']:.3f}, обучение {t_train:.0f} с (поиск {model.t_search:.0f} + веса {model.t_update:.0f}), "
              f"{row['time_per_node_s']:.2f} с/узел, {model.stop_reason}", flush=True)
        del D, model
    R = pd.read_csv(base + ".csv")
    print(f"\n=== {a.tag}: среднее ± std по {len(R)} сидам ===")
    for c in ["test_final_macro_f1_all", "test_final_macro_f1_ge_support", "test_best_macro_f1_all", "test_final_f1_portscan",
              "test_final_acc", "L_best_val", "train_time_s", "time_per_node_s"]:
        print(f"{c:34s} {R[c].mean():.4f} ± {R[c].std(ddof=1) if len(R) > 1 else float('nan'):.4f}")


if __name__ == "__main__":
    main()
