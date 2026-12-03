"""
Этап 12. Сводные таблицы по SCN: метрики и зависимость от ограничения на класс (markdown в stdout, csv и график).

Запуск:
  python 12_summarize_scn.py --checks data/processed-dedup-on/checks
  python 12_summarize_scn.py --checks data/processed-dedup-on/checks --cap-tags time_cap5000_s3 time_cap20000_s3 time_cap60000_s3 time_full
  (добавьте --compare time_cap20000=<rf_time_base.csv>, чтобы сравнить F1 по классам с Random Forest)

--cap-tags: теги запусков для таблиц зависимости от ограничения (протокол C, одни и те же сиды). По умолчанию берутся
time_cap5000_s3, time_cap20000_s3, time_cap60000_s3 и, если есть, time_full (полная выборка).
Пишет <checks>/scn_summary.csv и (если установлен matplotlib) <checks>/scn_cap_dependence.png.
"""
import argparse, glob, os
import numpy as np
import pandas as pd

DEFAULT_CAP_TAGS = ["time_cap5000_s3", "time_cap20000_s3", "time_cap60000_s3", "time_full"]


def ms(x, d=3):
    x = pd.Series(x).dropna()
    if len(x) == 0:
        return "—"
    return f"{x.mean():.{d}f} ± {x.std(ddof=1):.{d}f}" if len(x) > 1 else f"{x.mean():.{d}f}"


def num(v, d=0):
    return f"{float(v):,.{d}f}".replace(",", " ")


def md(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] + ["---:"] * (len(cols) - 1)) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(out)


def load_runs(checks, exclude):
    runs = {}
    for f in sorted(glob.glob(os.path.join(checks, "scn_*.csv"))):
        if any(f.endswith(s) for s in ["_perclass.csv", "_curve.csv", "_nodes.csv", "scn_summary.csv"]):
            continue
        R = pd.read_csv(f)
        tag = R.tag.iloc[0]
        if not any(x in tag for x in exclude):
            runs[tag] = R
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checks", required=True)
    ap.add_argument("--cap-tags", nargs="*", default=None)
    ap.add_argument("--compare", nargs="*", default=[], help="<тег SCN>=<csv Random Forest из 08_rf_seeds.py>")
    ap.add_argument("--kind", choices=["bestval", "final"], default="bestval")
    ap.add_argument("--exclude", nargs="*", default=["smoke", "tune", "eq_", "full_test"])
    a = ap.parse_args()
    runs = load_runs(a.checks, a.exclude)
    if not runs:
        raise SystemExit("нет scn_*.csv")
    pd.DataFrame([{"tag": t, "protocol": R.protocol.iloc[0], "cap": int(R.cap.iloc[0]), "n_seeds": len(R), "n_train": R.n_train.mean(),
                   "L_final": R.L_final.mean(), "L_best_val": R.L_best_val.mean(),
                   **{f"{c}_mean": R[c].mean() for c in R.columns if c.startswith(("test_", "train_time", "search_time", "update_time", "time_per_node"))}}
                  for t, R in runs.items()]).to_csv(os.path.join(a.checks, "scn_summary.csv"), index=False)

    print("### Метрики на test (среднее ± std по сидам; L* выбрано по val)\n")
    t = []
    for tag, R in runs.items():
        t.append({"Запуск": tag, "протокол": R.protocol.iloc[0], "ограничение": "нет" if R.cap.iloc[0] == 0 else num(R.cap.iloc[0]), "сидов": len(R),
                  "L": num(R.L_final.mean()), "L*": num(R.L_best_val.mean()), "macro-F1 (L*)": ms(R.test_best_macro_f1_all),
                  "macro-F1 (≥ порога, L*)": ms(R.test_best_macro_f1_ge_support), "macro-F1 (итоговый L)": ms(R.test_final_macro_f1_all),
                  "F1 PortScan (L*)": ms(R.test_best_f1_portscan), "accuracy (L*)": ms(R.test_best_acc, 4)})
    print(md(pd.DataFrame(t)))

    tags = a.cap_tags if a.cap_tags is not None else [t for t in DEFAULT_CAP_TAGS if t in runs]
    tags = [t for t in tags if t in runs]
    if len(tags) >= 2:
        tags = sorted(tags, key=lambda t: (runs[t].cap.iloc[0] == 0, runs[t].cap.iloc[0]))
        print("\n### Зависимость от ограничения на класс: метрики и время (протокол C)\n")
        t = []
        for tag in tags:
            R = runs[tag]
            t.append({"Ограничение": "нет (полная выборка)" if R.cap.iloc[0] == 0 else num(R.cap.iloc[0]), "строк в train": num(R.n_train.mean()), "сидов": len(R),
                      "L*": num(R.L_best_val.mean()), "macro-F1 (L*)": ms(R.test_best_macro_f1_all), "macro-F1 (≥ порога, L*)": ms(R.test_best_macro_f1_ge_support),
                      "F1 PortScan (L*)": ms(R.test_best_f1_portscan), "accuracy (L*)": ms(R.test_best_acc, 4),
                      "обучение, с": ms(R.train_time_s, 1), "поиск, с": ms(R.search_time_s, 1), "пересчёт весов, с": ms(R.update_time_s, 1), "с на узел": ms(R.time_per_node_s, 3)})
        print(md(pd.DataFrame(t)))

        print("\n### F1 по классам на test в зависимости от ограничения (среднее по сидам)\n")
        cols = {}
        for tag in tags:
            R = runs[tag]
            pc = pd.read_csv(os.path.join(a.checks, f"scn_{tag}_perclass.csv"))
            pc = pc[(pc.kind == a.kind) & ~pc["class"].str.startswith("__")]
            cols["нет" if R.cap.iloc[0] == 0 else num(R.cap.iloc[0])] = pc.groupby("class").F1.mean()
        nt = pc.groupby("class").n_test.mean().sort_values(ascending=False)
        T = pd.DataFrame(cols).loc[nt.index]
        T.insert(0, "test, потоков", [num(v) for v in nt.values])
        T = T.reset_index().rename(columns={"class": "Класс"})
        for c in T.columns[2:]:
            T[c] = T[c].map(lambda v: f"{v:.3f}")
        print(md(T))

        print("\n### Кривая по val: macro-F1 (классы ≥ порога) по числу узлов, среднее по сидам\n")
        curves = {}
        for tag in tags:
            c = pd.read_csv(os.path.join(a.checks, f"scn_{tag}_curve.csv"))
            curves["нет" if runs[tag].cap.iloc[0] == 0 else num(runs[tag].cap.iloc[0])] = c.groupby("L").macro_f1_ge_support.mean()
        piv = pd.DataFrame(curves)
        piv = piv[piv.index % 100 == 0].round(3).reset_index().rename(columns={"index": "L"})
        piv["L"] = piv["L"].astype(int)
        print(md(piv.fillna("—")))
        try:
            import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
            fig, ax = plt.subplots(1, 3, figsize=(14, 4))
            xs = [runs[t].n_train.mean() for t in tags]
            for key, lab in [("test_best_macro_f1_all", "macro-F1 (L*)"), ("test_best_macro_f1_ge_support", "macro-F1 (≥ порога, L*)"), ("test_best_f1_portscan", "F1 PortScan (L*)")]:
                ax[0].plot(xs, [runs[t][key].mean() for t in tags], "o-", label=lab)
            ax[0].set_xscale("log"); ax[0].set_xlabel("строк в train"); ax[0].legend(fontsize=7)
            ax[1].plot(xs, [runs[t].train_time_s.mean() for t in tags], "o-"); ax[1].set_xscale("log"); ax[1].set_yscale("log")
            ax[1].set_xlabel("строк в train"); ax[1].set_ylabel("время обучения, с")
            for tag in tags:
                c = pd.read_csv(os.path.join(a.checks, f"scn_{tag}_curve.csv")).groupby("L").macro_f1_ge_support.mean()
                ax[2].plot(c.index, c.values, label=str(int(runs[tag].cap.iloc[0])))
            ax[2].set_xlabel("число узлов L"); ax[2].set_ylabel("macro-F1 на val"); ax[2].legend(title="ограничение", fontsize=7)
            fig.tight_layout(); fig.savefig(os.path.join(a.checks, "scn_cap_dependence.png"), dpi=120)
        except Exception as e:
            print(f"\n(график не построен: {e})")

    for spec in a.compare:
        tag, path = spec.split("=", 1)
        if tag not in runs:
            continue
        pc = pd.read_csv(os.path.join(a.checks, f"scn_{tag}_perclass.csv"))
        pc = pc[(pc.kind == a.kind) & ~pc["class"].str.startswith("__")]
        sc = pc.groupby("class").F1.mean()
        rf = pd.read_csv(path); rf = rf[~rf["class"].str.startswith("__")].groupby("class").F1.mean()
        T = pd.DataFrame({"SCN": sc, "Random Forest": rf}).round(3).reset_index().rename(columns={"class": "Класс"})
        print(f"\n### F1 по классам: SCN ({tag}) и Random Forest\n"); print(md(T))


if __name__ == "__main__":
    main()
