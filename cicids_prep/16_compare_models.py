"""
Этап 16. Сравнение пяти моделей (Random Forest, XGBoost, MLP, SCN, DeepSCN) по результатам 15_baselines.py,
11_scn_experiments.py и 13_dscn_experiments.py: markdown-таблицы в stdout (их можно вставить в MODELS_COMPARISON.md).

Все три скрипта пишут строку на сид с одинаковыми столбцами (val_macro_f1_at_best, test_best_*, train_time_s,
predict_test_time_s, machine), поэтому таблица строится одинаково для всех моделей. Метрики test - при L*
(число узлов / деревьев / эпох, выбранное по val; у RF - итоговая модель). Модель без файлов результатов
выводится прочерками.

--runs <Название>=<файл>[+<файл>...]: несколько файлов одной модели объединяются (например, SCN сид 0 из scn_time_full.csv
и сиды 1-2 из scn_time_full_s12.csv). Пути - относительно --checks. По умолчанию - полный запуск на протоколе C.

Запуск:
  python 16_compare_models.py --checks data/processed-dedup-on/checks
"""
import argparse, os
import numpy as np
import pandas as pd

DEFAULT_RUNS = ["Random Forest=rf_time_full_s3.csv", "XGBoost=xgb_time_full_s3.csv", "MLP=mlp_time_full_s3.csv",
                "MLP-2=mlp_time_full_s3_sqrt.csv", "SCN=scn_time_full.csv+scn_time_full_s12.csv",
                "DeepSCN=dscn_time_full_4x175sum.csv"]
COLS = [("val macro-F1 (≥ порога)", "val_macro_f1_at_best", 3), ("macro-F1", "test_best_macro_f1_all", 3),
        ("macro-F1 (≥ порога)", "test_best_macro_f1_ge_support", 3), ("F1 PortScan", "test_best_f1_portscan", 3),
        ("accuracy", "test_best_acc", 4), ("обучение, с", "train_time_s", 1), ("предсказание test, с", "predict_test_time_s", 1)]
DASH = "—"


def fmt(x, d):
    x = pd.Series(x).dropna()
    if len(x) == 0:
        return DASH
    return f"{x.mean():.{d}f}" + (f" ± {x.std(ddof=1):.{d}f}" if len(x) > 1 else "")


def load(checks, spec):
    parts, R, P = [os.path.join(checks, f) for f in spec.split("+")], [], []
    for f in parts:
        if os.path.exists(f):
            R.append(pd.read_csv(f))
            pf = f[:-4] + "_perclass.csv"
            if os.path.exists(pf):
                P.append(pd.read_csv(pf))
    if not R:
        return None, None, parts
    R = pd.concat(R, ignore_index=True)
    dup = R.seed.duplicated(keep="last")
    if dup.any():
        print(f"<!-- {spec}: повтор сидов {sorted(R.seed[dup].unique())}, берётся последний файл -->")
        R = R[~dup]
    P = pd.concat(P, ignore_index=True) if P else None
    if P is not None:
        P = P[(P.kind == "bestval") & P.seed.isin(R.seed)].drop_duplicates(["seed", "class"], keep="last")
    return R, P, parts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checks", required=True)
    ap.add_argument("--runs", nargs="+", default=DEFAULT_RUNS, help="<Название>=<файл>[+<файл>...]")
    a = ap.parse_args()
    runs = [r.split("=", 1) for r in a.runs]
    data = {name: load(a.checks, spec) for name, spec in runs}

    print("| Модель | сидов | L* | " + " | ".join(c[0] for c in COLS) + " |")
    print("|---|---:|---:|" + "---:|" * len(COLS))
    machines = set()
    for name, _ in runs:
        R, _, _ = data[name]
        if R is None:
            print(f"| {name} | {DASH} | {DASH} | " + " | ".join(DASH for _ in COLS) + " |")
            continue
        machines |= set(R.machine.astype(str))
        print(f"| {name} | {len(R)} ({', '.join(map(str, sorted(R.seed)))}) | {fmt(R.L_best_val, 0)} | "
              + " | ".join(fmt(R[c], d) for _, c, d in COLS) + " |")
    if len(machines) > 1:
        print(f"\nВнимание: запуски сделаны на разных машинах ({'; '.join(sorted(machines))}) - время несравнимо.")

    # F1 по классам (L*, среднее по сидам, без разброса)
    pcs = {name: P for name, (R, P, _) in data.items() if P is not None}
    if pcs:
        first = next(iter(pcs.values()))
        cls = first[~first["class"].str.startswith("__")].groupby("class")["n_test"].mean().sort_values(ascending=False)
        print("\n| Класс | test, потоков | " + " | ".join(n for n, _ in runs) + " |")
        print("|---|---:|" + "---:|" * len(runs))
        for c, n in cls.items():
            vals = []
            for name, _ in runs:
                P = pcs.get(name)
                v = P.loc[P["class"] == c, "F1"] if P is not None else pd.Series(dtype=float)
                vals.append(f"{v.mean():.3f}" if len(v) else DASH)
            print(f"| {c} | {int(n):,} | ".replace(",", " ") + " | ".join(vals) + " |")


if __name__ == "__main__":
    main()
