"""
Этап 14. Сводные таблицы по DeepSCN и сравнение с SCN (markdown в stdout, csv и график).

Запуск:
  python 14_summarize_dscn.py --checks data/processed-dedup-on/checks
  python 14_summarize_dscn.py --checks data/processed-dedup-on/checks --compare time_cap20000_4x175=time_cap20000
  python 14_summarize_dscn.py --checks data/processed-dedup-on/checks --tune

--compare <тег DeepSCN>=<тег SCN>: сравнение с запуском 11_scn_experiments.py (scn_<тег>.csv) на тех же сидах: метрики,
время, F1 по классам, кривая по val. Тег SCN может быть и тегом DeepSCN с одним слоем (--layers 700) - тогда в
сравнение попадает и степень дефицита ранга.
--tune: таблица запусков подбора (теги с tune) по macro-F1 на VAL при L* - по ней выбирается архитектура (test не используется).
Запуски scnref_* (одна сеть из 700 узлов = SCN на этой машине, для сравнения времени) в основную таблицу не входят.
Пишет <checks>/dscn_summary.csv и (если установлен matplotlib и задан --compare) <checks>/dscn_vs_scn.png.
"""
import argparse, glob, os, sys
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from exp_data import load_module

S = load_module("12_summarize_scn.py", "summarize_scn")   # те же форматтеры, что в сводке по SCN
ms, num, md = S.ms, S.num, S.md


def load_runs(checks, prefix):
    runs = {}
    for f in sorted(glob.glob(os.path.join(checks, f"{prefix}_*.csv"))):
        if any(f.endswith(s) for s in ["_perclass.csv", "_curve.csv", "_nodes.csv", "_summary.csv"]):
            continue
        R = pd.read_csv(f)
        runs[R.tag.iloc[0]] = R
    return runs


def find(tag, dscn, scn):
    """-> (таблица запусков, префикс файлов) для тега: сначала DeepSCN, затем SCN."""
    if tag in dscn:
        return dscn[tag], "dscn"
    if tag in scn:
        return scn[tag], "scn"
    raise SystemExit(f"нет запуска с тегом {tag}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checks", required=True)
    ap.add_argument("--compare", nargs="*", default=[], help="<тег DeepSCN>=<тег SCN или DeepSCN>")
    ap.add_argument("--tune", action="store_true", help="таблица запусков подбора (теги с tune) по val")
    ap.add_argument("--kind", choices=["bestval", "final"], default="bestval")
    ap.add_argument("--exclude", nargs="*", default=["smoke", "tune", "scnref"])
    a = ap.parse_args()
    dscn, scn = load_runs(a.checks, "dscn"), load_runs(a.checks, "scn")
    if not dscn:
        raise SystemExit("нет dscn_*.csv")
    main_runs = {t: R for t, R in dscn.items() if not any(x in t for x in a.exclude)}
    pd.DataFrame([{"tag": t, "protocol": R.protocol.iloc[0], "cap": int(R.cap.iloc[0]), "layers": R.layers.iloc[0], "n_seeds": len(R),
                   "n_train": R.n_train.mean(), "L_final": R.L_final.mean(), "L_best_val": R.L_best_val.mean(),
                   "n_layers_best": R.n_layers_best.mean(), "val_macro_f1_at_best": R.val_macro_f1_at_best.mean(),
                   **{f"{c}_mean": R[c].mean() for c in R.columns if c.startswith(("test_", "rank_ratio", "train_time", "search_time", "update_time", "time_per_node"))}}
                  for t, R in dscn.items()]).to_csv(os.path.join(a.checks, "dscn_summary.csv"), index=False)

    def row_of(tag, R):
        return {"Запуск": tag, "протокол": R.protocol.iloc[0], "ограничение": "нет" if R.cap.iloc[0] == 0 else num(R.cap.iloc[0]),
                "слои": R.layers.iloc[0] if "layers" in R else "SCN", "сидов": len(R), "L*": num(R.L_best_val.mean()),
                "архитектура при L* (сид 0)": R.arch_best.iloc[0] if "arch_best" in R else "—",
                "macro-F1 (L*)": ms(R.test_best_macro_f1_all), "macro-F1 (≥ порога, L*)": ms(R.test_best_macro_f1_ge_support),
                "F1 PortScan (L*)": ms(R.test_best_f1_portscan), "accuracy (L*)": ms(R.test_best_acc, 4),
                "rank(H)/L (итог)": ms(R.rank_ratio_final) if "rank_ratio_final" in R else "—", "обучение, с": ms(R.train_time_s, 1)}

    if main_runs:
        print("### DeepSCN: метрики на test (среднее ± std по сидам; L* выбрано по val)\n")
        print(md(pd.DataFrame([row_of(t, R) for t, R in main_runs.items()])))

    if a.tune:
        tune = {t: R for t, R in dscn.items() if "tune" in t}
        if tune:
            # val при L* - максимум по чекпойнтам шумной кривой (завышен); среднее по последним 30% узлов устойчивее
            print("\n### Подбор: macro-F1 (≥ порога) на VAL при L* (сортировка) и среднее по кривой при L ≥ 0.7·L_max (среднее ± std по сидам)\n")
            rows = []
            for t, R in tune.items():
                c = pd.read_csv(os.path.join(a.checks, f"dscn_{t}_curve.csv"))
                plateau = c[c.L >= 0.7 * R.L_max.iloc[0]].groupby("seed").macro_f1_ge_support.mean()
                lamd = R.lambdas_deep.astype("string").fillna("").iloc[0] if "lambdas_deep" in R else ""
                rows.append({"Запуск": t, "слои": R.layers.iloc[0], "ограничение xi": R.constraint.iloc[0], "mu": R.mu.iloc[0],
                             "lambda слоёв 2+": lamd or "как слоя 1", "сидов": len(R), "_key": R.val_macro_f1_at_best.mean(),
                             "val macro-F1 (L*)": ms(R.val_macro_f1_at_best, 4), "val, среднее при L ≥ 0.7·L_max": ms(plateau, 4),
                             "L*": num(R.L_best_val.mean()), "архитектура при L* (сид 0)": R.arch_best.iloc[0],
                             "rank(H)/L (итог)": f"{R.rank_ratio_final.mean():.3f}", "обучение, с": f"{R.train_time_s.mean():.1f}"})
            print(md(pd.DataFrame(rows).sort_values("_key", ascending=False).drop(columns="_key")))

    pairs = []
    for spec in a.compare:
        dt, st = spec.split("=", 1)
        (Rd, pd_), (Rs, ps_) = find(dt, dscn, scn), find(st, dscn, scn)
        common = sorted(set(Rd.seed) & set(Rs.seed))
        Rd, Rs = Rd[Rd.seed.isin(common)], Rs[Rs.seed.isin(common)]
        pairs.append((dt, pd_, st, ps_, common))
        print(f"\n### DeepSCN ({dt}) и {st}: сиды {common}\n")
        print(md(pd.DataFrame([row_of(st, Rs), row_of(dt, Rd)])))
        pcs = {}
        for tag, pref in [(st, ps_), (dt, pd_)]:
            pc = pd.read_csv(os.path.join(a.checks, f"{pref}_{tag}_perclass.csv"))
            pc = pc[(pc.kind == a.kind) & pc.seed.isin(common) & ~pc["class"].str.startswith("__")]
            pcs[tag] = pc
        nt = pcs[dt].groupby("class").n_test.mean().sort_values(ascending=False)
        T = pd.DataFrame({st: pcs[st].groupby("class").F1.mean(), dt: pcs[dt].groupby("class").F1.mean()}).loc[nt.index]
        T["разница"] = T[dt] - T[st]
        T = T.round(3).reset_index().rename(columns={"class": "Класс"})
        T.insert(1, "test, потоков", [num(v) for v in nt.values])
        print(f"\n### F1 по классам на test ({a.kind}), среднее по сидам\n"); print(md(T))
        curves = {}
        for tag, pref in [(st, ps_), (dt, pd_)]:
            c = pd.read_csv(os.path.join(a.checks, f"{pref}_{tag}_curve.csv"))
            curves[tag] = c[c.seed.isin(common)].groupby("L").macro_f1_ge_support.mean()
        piv = pd.DataFrame(curves)
        piv = piv[piv.index % 100 == 0].round(3).reset_index().rename(columns={"index": "L"})
        piv["L"] = piv["L"].astype(int)
        print("\n### Кривая по val: macro-F1 (классы ≥ порога) по числу узлов, среднее по сидам\n"); print(md(piv.fillna("—")))

    if pairs:
        try:
            import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
            fig, ax = plt.subplots(1, 2, figsize=(11, 4))
            for dt, pd_, st, ps_, common in pairs:
                for tag, pref, ls in [(st, ps_, "--"), (dt, pd_, "-")]:
                    c = pd.read_csv(os.path.join(a.checks, f"{pref}_{tag}_curve.csv"))
                    c = c[c.seed.isin(common)].groupby("L").mean(numeric_only=True)
                    ax[0].plot(c.index, c.macro_f1_ge_support, ls, label=tag)
                    if "rank_ratio" in c:
                        ax[1].plot(c.index, c.rank_ratio, ls, label=tag)
            ax[0].set_xlabel("число узлов L"); ax[0].set_ylabel("macro-F1 на val (≥ порога)"); ax[0].legend(fontsize=7)
            ax[1].set_xlabel("число узлов L"); ax[1].set_ylabel("rank(H) / L"); ax[1].legend(fontsize=7)
            fig.tight_layout(); fig.savefig(os.path.join(a.checks, "dscn_vs_scn.png"), dpi=120)
        except Exception as e:
            print(f"\n(график не построен: {e})")


if __name__ == "__main__":
    main()
