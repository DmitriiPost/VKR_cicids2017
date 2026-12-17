"""
Этап 13. Эксперименты с DeepSCN (dscn_core.py) на тех же данных и по тому же протоколу, что SCN (11_scn_experiments.py).

Для каждого сида: данные (exp_data.DataProvider) -> обучение DeepSCN с числом узлов по слоям --layers (кривая по val
каждые --eval-every узлов) -> выбор L* по макро-F1 на val (классы с >= --min-support потоков в val; при равенстве меньший L)
-> оценка на test при итоговом L и при L*. Так как все узлы связаны с выходом, модель из первых L* узлов - тоже DeepSCN
(полные слои и часть последнего): выбор L* по val определяет и глубину, и ширину последнего слоя (архитектура при L*
пишется в столбец arch_best). Время считается отдельно: поиск узлов, пересчёт весов, оценка на val.

--layers 700 (один слой) даёт ту же сеть, что SCN с L_max = 700 (проверка в dscn_selfcheck.py), но с записью степени
дефицита ранга rank(H)/L по кривой - для сравнения с DeepSCN по разделу III.B статьи.

Результаты (в --outdir):
  dscn_<tag>.csv            по строке на сид: метрики test (итоговый L и L*), L*, архитектура, ранг, время обучения и по шагам
  dscn_<tag>_perclass.csv   P/R/F1 по классам на test (kind = final | bestval)
  dscn_<tag>_curve.csv      кривая по val: L, слой, время обучения, ошибка на обучении, rank(H)/L, accuracy и macro-F1 на val
  dscn_<tag>_nodes.csv      по узлу: слой, номер в слое, время поиска и пересчёта, lambda и r, число допустимых кандидатов

Запуск (основной набор: дубликаты по признакам модели, без Destination Port, 15 классов; 4 слоя по 175 = 700 узлов, как L_max у SCN):
  python 13_dscn_experiments.py --clean data/processed-dedup-on/clean.parquet --protocol time \
      --split data/processed-dedup-on/split_time.parquet --tag time_cap20000_4x175 --cap 20000 --layers 175 175 175 175 \
      --outdir data/processed-dedup-on/checks
  python 13_dscn_experiments.py --clean data/processed-dedup-on/clean.parquet --protocol random --dedup-on model \
      --tag random_cap20000_4x175 --cap 20000 --layers 175 175 175 175 --outdir data/processed-dedup-on/checks
"""
import argparse, os, platform, sys, time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from dscn_core import DeepSCN, rank_ratio
from scn_core import DEFAULT_R
from exp_data import DataProvider, load_module

ARCHIVE_LAMBDAS = [0.5, 1, 3, 5, 7, 9, 15, 25, 50, 100, 150, 200]   # набор lambda, выбранный для SCN (SCN_CAP_ANALYSIS.md, раздел 6)


def arch_str(a):
    return "-".join(str(x) for x in a)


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
    ap.add_argument("--layers", type=int, nargs="+", default=[175, 175, 175, 175], help="L_max по слоям (статья: L_max^(n)); число значений = M")
    ap.add_argument("--T-max", type=int, default=100)
    ap.add_argument("--lambdas", type=float, nargs="+", default=ARCHIVE_LAMBDAS)
    ap.add_argument("--lambdas-deep", type=float, nargs="+", default=None,
                    help="набор lambda для слоёв 2, 3, ... (по умолчанию тот же, что --lambdas)")
    ap.add_argument("--r", type=float, nargs="+", default=list(DEFAULT_R))
    ap.add_argument("--constraint", choices=["each", "sum"], default="each",
                    help="each - xi_q >= 0 для каждого выхода (формула (6)); sum - сумма по выходам >= 0 (ослабленное, раздел II.B)")
    ap.add_argument("--mu", choices=["layer", "global"], default="layer", help="индекс в mu_j: номер узла в слое (Теорема 1) или в сети (как SCN)")
    ap.add_argument("--solver", choices=["gram", "lstsq"], default="gram")
    ap.add_argument("--dtype", choices=["float64", "float32"], default="float64",
                    help="float32 - экономный по памяти режим (как у SCN); для запуска на полной выборке")
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--time-budget", type=float, default=None, help="макс. секунд на поиск+пересчёт весов в одном запуске")
    ap.add_argument("--min-support", type=int, default=50)
    ap.add_argument("--verbose", type=int, default=50, help="печатать прогресс каждые N узлов (0 = нет)")
    a = ap.parse_args()
    if a.protocol == "time" and not a.split:
        ap.error("для --protocol time нужен --split")
    os.makedirs(a.outdir, exist_ok=True)
    base = os.path.join(a.outdir, f"dscn_{a.tag}")
    for suf in ["", "_perclass", "_curve", "_nodes"]:
        if os.path.exists(base + suf + ".csv"):
            os.remove(base + suf + ".csv")
    rfm = load_module("08_rf_seeds.py", "rf_seeds")
    t0 = time.perf_counter()
    prov = DataProvider(a.clean, a.protocol, a.split, a.dedup_on)
    print(f"[{a.tag}] данные подготовлены за {time.perf_counter()-t0:.0f} с; классов {prov.K}, признаков {len(prov.feats)}; "
          f"слои {arch_str(a.layers)}", flush=True)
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
        model = DeepSCN(layers=a.layers, T_max=a.T_max, lambdas=a.lambdas, r_list=a.r, constraint=a.constraint, mu=a.mu,
                        lambdas_deep=a.lambdas_deep, solver=a.solver, dtype=a.dtype, seed=seed)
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
        rank = (lambda L: rank_ratio(model.G, L)) if a.solver == "gram" else (lambda L: np.nan)
        row = {"tag": a.tag, "protocol": a.protocol, "seed": seed, "cap": a.cap, "solver": a.solver, "dtype": a.dtype,
               "layers": arch_str(a.layers), "constraint": a.constraint, "mu": a.mu,
               "lambdas_deep": "" if a.lambdas_deep is None else " ".join(f"{x:g}" for x in a.lambdas_deep), "L_max": model.L_max, "T_max": a.T_max,
               "n_train": len(ytr), "n_train_full": D["n_train_full"], "n_val": len(yva), "n_test": len(yte),
               "L_final": model.L, "arch_final": arch_str(model.architecture()), "n_layers_final": len(model.architecture()),
               "L_best_val": L_best, "arch_best": arch_str(model.architecture(L_best)), "n_layers_best": len(model.architecture(L_best)),
               "val_macro_f1_at_best": float(best["macro_f1_ge_support"]),
               "rank_ratio_final": rank(model.L), "rank_ratio_best": rank(L_best),
               "stop_reason": model.stop_reason, "layer_stop": " | ".join(model.layer_stop),
               **{f"test_final_{k}": v for k, v in m_f.items()}, **{f"test_best_{k}": v for k, v in m_b.items()},
               "train_time_s": t_train, "search_time_s": model.t_search, "update_time_s": model.t_update,
               "time_per_node_s": t_train / max(model.L, 1), "eval_val_time_s": model.t_eval, "predict_test_time_s": t_pred,
               "data_prep_time_s": t_data, "wall_time_s": model.t_wall, "n_cpu": os.cpu_count(), "machine": platform.processor() or platform.machine()}
        pd.DataFrame([row]).to_csv(base + ".csv", mode="a", header=not os.path.exists(base + ".csv"), index=False)
        pc = pd.concat([pd.DataFrame(rows_f).assign(kind="final"), pd.DataFrame(rows_b).assign(kind="bestval")]).assign(tag=a.tag, seed=seed)
        pc.to_csv(base + "_perclass.csv", mode="a", header=not os.path.exists(base + "_perclass.csv"), index=False)
        curve.assign(tag=a.tag, seed=seed).to_csv(base + "_curve.csv", mode="a", header=not os.path.exists(base + "_curve.csv"), index=False)
        pd.DataFrame(model.history).assign(tag=a.tag, seed=seed).to_csv(base + "_nodes.csv", mode="a", header=not os.path.exists(base + "_nodes.csv"), index=False)
        print(f"[{a.tag}] seed {seed}: L={model.L} ({row['arch_final']}), L*={L_best} ({row['arch_best']}), "
              f"test macro-F1 {m_f['macro_f1_all']:.4f} (L*: {m_b['macro_f1_all']:.4f}), F1 PortScan {m_f['f1_portscan']:.3f}, "
              f"rank(H)/L {row['rank_ratio_final']:.3f}, обучение {t_train:.0f} с (поиск {model.t_search:.0f} + веса {model.t_update:.0f}), "
              f"{row['time_per_node_s']:.2f} с/узел, {model.stop_reason}", flush=True)
        del D, model
    R = pd.read_csv(base + ".csv")
    print(f"\n=== {a.tag}: среднее ± std по {len(R)} сидам ===")
    for c in ["test_final_macro_f1_all", "test_final_macro_f1_ge_support", "test_best_macro_f1_all", "test_final_f1_portscan",
              "test_final_acc", "L_best_val", "n_layers_best", "rank_ratio_final", "train_time_s", "time_per_node_s"]:
        print(f"{c:34s} {R[c].mean():.4f} ± {R[c].std(ddof=1) if len(R) > 1 else float('nan'):.4f}")


if __name__ == "__main__":
    main()
