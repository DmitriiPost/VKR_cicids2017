"""
Этап 15. Базовые модели для сравнения с SCN и DeepSCN: Random Forest, XGBoost, MLP - на тех же данных и по тому же
протоколу, что 11_scn_experiments.py и 13_dscn_experiments.py.

Данные: exp_data.DataProvider (как у SCN/DeepSCN): статистики предобработки по ПОЛНОМУ train, затем ограничение --cap
потоков на класс (0 = без ограничения), val и test в естественном распределении; X - float32 в [0, 1], 68 признаков
без Destination Port. Протокол time (C) - разбиение из --split; random (A) - разбиение строится по сиду после фильтра
дубликатов (--dedup-on). Сид меняет подвыборку train, random_state модели и (для random) само разбиение.

Модели (--model):
  rf   RandomForestClassifier, как в 08_rf_seeds.py: --rf-trees деревьев (60), class_weight="balanced_subsample".
       Число деревьев фиксировано, по val ничего не выбирается (L* = итоговая модель); val только считается.
  xgb  XGBoost (hist, multi:softprob). После каждого раунда считается macro-F1 на val (классы с >= --min-support
       потоков в val); обучение останавливается, если он не растёт --xgb-patience раундов. Число деревьев L* - максимум
       macro-F1 на val (при равенстве меньшее), как L* у SCN/DeepSCN.
  mlp  sklearn MLPClassifier (relu, adam), обучение по эпохам (partial_fit). После каждой эпохи - macro-F1 на val;
       остановка, если он не растёт --mlp-patience эпох. L* - эпоха с максимумом macro-F1 на val.

Веса классов (--class-weight): balanced - w_k = n / (K * n_k) (как balanced у sklearn; для rf - balanced_subsample,
как в 08_rf_seeds.py); sqrt - w_k ~ 1 / sqrt(n_k), средний вес примера 1; none - без весов.

Время: train_time_s - только обучение (для xgb/mlp без оценки на val; она - в eval_val_time_s), как train_time_s у SCN/DeepSCN.

Результаты (в --outdir; формат строк тот же, что у scn_*.csv / dscn_*.csv, поэтому 16_compare_models.py читает их вместе):
  <model>_<tag>.csv           по строке на сид: метрики test (итоговая модель и L*), L*, время
  <model>_<tag>_perclass.csv  P/R/F1 по классам на test (kind = final | bestval)
  <model>_<tag>_curve.csv     кривая по val (xgb - по раундам, mlp - по эпохам, rf - одна точка)
Внимание: rf_<tag>.csv отсюда имеет другой формат, чем rf_<tag>.csv из 08_rf_seeds.py (там строка на класс);
используйте другие теги (например time_full_s3).

Запуск (основной набор, протокол C, без ограничения на класс, 3 сида - как полный запуск DeepSCN time_full_4x175sum):
  python 15_baselines.py --model xgb --clean data/processed-dedup-on/clean.parquet --protocol time \
      --split data/processed-dedup-on/split_time.parquet --tag time_full_s3 --cap 0 --seeds 0 1 2 \
      --outdir data/processed-dedup-on/checks
Протокол A с ограничением 20 000 (как random_cap20000 у SCN/DeepSCN):
  python 15_baselines.py --model mlp --clean data/processed-dedup-on/clean.parquet --protocol random --dedup-on model \
      --tag random_cap20000 --cap 20000 --outdir data/processed-dedup-on/checks
"""
import argparse, os, platform, sys, time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from exp_data import DataProvider, load_module


def class_weights(y, K, mode):
    """-> вес каждого примера (float32) или None."""
    if mode == "none":
        return None
    n = np.bincount(y, minlength=K).astype("float64")
    w = np.zeros(K)
    m = n > 0
    w[m] = 1.0 / n[m] if mode == "balanced" else 1.0 / np.sqrt(n[m])
    sw = w[y]
    return (sw * len(y) / sw.sum()).astype("float32")      # средний вес примера = 1 (для balanced это n / (K * n_k))


def fast_metrics(y, yp, K, min_support):
    """Быстрый аналог 08_rf_seeds.evaluate для кривых: accuracy, macro-F1 по классам из y, macro-F1 по классам с >= min_support."""
    cm = np.bincount(y * K + yp, minlength=K * K).reshape(K, K)
    tp, sup, pred = np.diag(cm), cm.sum(axis=1), cm.sum(axis=0)
    den = sup + pred
    f1 = np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)
    labs = sup > 0
    big = sup >= min_support
    return {"acc": tp.sum() / len(y), "macro_f1_all": float(f1[labs].mean()),
            "macro_f1_ge_support": float(f1[big].mean()) if big.any() else np.nan}


def pick_best(curve, it_col):
    """L* - максимум macro-F1 на val, при равенстве меньший (как у SCN/DeepSCN)."""
    c = pd.DataFrame(curve)
    return c, c.sort_values(["macro_f1_ge_support", it_col], ascending=[False, True]).iloc[0]


# ---------------------------------------------------------------------------------------------- модели
def fit_rf(a, D, K, sw):
    from sklearn.ensemble import RandomForestClassifier
    cw = "balanced_subsample" if a.class_weight == "balanced" else None
    rf = RandomForestClassifier(n_estimators=a.rf_trees, n_jobs=a.n_jobs, random_state=a.seed_, class_weight=cw)
    t = time.perf_counter()
    rf.fit(D["Xtr"], D["ytr"], sample_weight=sw if a.class_weight == "sqrt" else None)
    t_train = time.perf_counter() - t
    t = time.perf_counter()
    m = fast_metrics(D["yva"], rf.predict(D["Xva"]).astype("int64"), K, a.min_support)
    t_eval = time.perf_counter() - t
    curve = [{"iter": a.rf_trees, "train_time": t_train, **m}]
    predict = lambda X, it=None: rf.predict(X).astype("int64")
    return dict(predict=predict, curve=curve, it_final=a.rf_trees, t_train=t_train, t_eval=t_eval,
                stop_reason="фиксированное число деревьев", params=f"trees={a.rf_trees}")


def fit_xgb(a, D, K, sw):
    import xgboost as xgb
    params = {"objective": "multi:softprob", "num_class": K, "tree_method": "hist", "device": a.xgb_device,
              "eta": a.xgb_eta, "max_depth": a.xgb_depth, "min_child_weight": a.xgb_min_child_weight,
              "subsample": a.xgb_subsample, "colsample_bytree": a.xgb_colsample, "lambda": a.xgb_lambda,
              "max_bin": a.xgb_max_bin, "nthread": a.n_jobs if a.n_jobs > 0 else os.cpu_count(), "seed": a.seed_,
              "disable_default_eval_metric": 1}
    yva = D["yva"]
    t0 = time.perf_counter()
    dtr = xgb.QuantileDMatrix(D["Xtr"], D["ytr"], weight=sw, max_bin=a.xgb_max_bin)   # экономнее DMatrix по памяти
    dva = xgb.QuantileDMatrix(D["Xva"], yva, ref=dtr)
    t_dm = time.perf_counter() - t0
    st = {"t_eval": 0.0, "curve": [], "t_start": None}

    def vmf1(predt, dm):   # предсказания на val xgboost хранит инкрементально; здесь только argmax и F1
        t = time.perf_counter()
        yp = np.asarray(predt).reshape(len(yva), K).argmax(axis=1)
        m = fast_metrics(yva, yp, K, a.min_support)
        it = len(st["curve"]) + 1
        st["curve"].append({"iter": it, "train_time": t - st["t_start"] - st["t_eval"] + t_dm, **m})
        st["t_eval"] += time.perf_counter() - t
        return "vmf1", m["macro_f1_ge_support"]

    es = xgb.callback.EarlyStopping(rounds=a.xgb_patience, metric_name="vmf1", data_name="val", maximize=True, save_best=False)
    st["t_start"] = time.perf_counter()
    bst = xgb.train(params, dtr, num_boost_round=a.xgb_rounds, evals=[(dva, "val")], custom_metric=vmf1,
                    callbacks=[es], verbose_eval=a.verbose if a.verbose > 0 else False)
    t_fit = time.perf_counter() - st["t_start"]
    n = bst.num_boosted_rounds()
    del dtr, dva

    def predict(X, it=None):
        p = bst.inplace_predict(X, iteration_range=(0, it or n))
        return np.asarray(p).reshape(len(X), K).argmax(axis=1)

    return dict(predict=predict, curve=st["curve"], it_final=n, t_train=t_dm + t_fit - st["t_eval"], t_eval=st["t_eval"],
                stop_reason="достигнут предел раундов" if n >= a.xgb_rounds else f"нет роста val {a.xgb_patience} раундов",
                params=(f"eta={a.xgb_eta} depth={a.xgb_depth} mcw={a.xgb_min_child_weight} subsample={a.xgb_subsample} "
                        f"colsample={a.xgb_colsample} lambda={a.xgb_lambda} max_bin={a.xgb_max_bin} rounds<={a.xgb_rounds} "
                        f"patience={a.xgb_patience}"))


def fit_mlp(a, D, K, sw):
    import sklearn
    from sklearn.neural_network import MLPClassifier
    if sw is not None and tuple(int(x) for x in sklearn.__version__.split(".")[:2]) < (1, 7):
        raise SystemExit(f"веса классов в MLPClassifier нужны scikit-learn >= 1.7 (установлен {sklearn.__version__}); "
                         f"обновите scikit-learn или задайте --class-weight none")
    clf = MLPClassifier(hidden_layer_sizes=tuple(a.mlp_hidden), activation="relu", solver="adam", alpha=a.mlp_alpha,
                        batch_size=a.mlp_batch, learning_rate_init=a.mlp_lr, shuffle=True, random_state=a.seed_)
    classes = np.arange(K)
    Xtr, ytr, Xva, yva = D["Xtr"], D["ytr"], D["Xva"], D["yva"]
    curve, t_train, t_eval, best_f, best_ep, best_w = [], 0.0, 0.0, -np.inf, 0, None
    stop = "достигнут предел эпох"
    for ep in range(1, a.mlp_epochs + 1):
        t = time.perf_counter()
        clf.partial_fit(Xtr, ytr, classes=classes, sample_weight=sw)
        t_train += time.perf_counter() - t
        t = time.perf_counter()
        m = fast_metrics(yva, clf.predict(Xva).astype("int64"), K, a.min_support)
        t_eval += time.perf_counter() - t
        curve.append({"iter": ep, "train_time": t_train, "loss": clf.loss_, **m})
        if a.verbose:
            print(f"    эпоха {ep}: loss {clf.loss_:.4f}, val macro-F1 {m['macro_f1_ge_support']:.4f}, обучение {t_train:.0f} с", flush=True)
        if m["macro_f1_ge_support"] > best_f:
            best_f, best_ep = m["macro_f1_ge_support"], ep
            best_w = ([c.copy() for c in clf.coefs_], [b.copy() for b in clf.intercepts_])
        elif ep - best_ep >= a.mlp_patience:
            stop = f"нет роста val {a.mlp_patience} эпох"
            break
    final_w = (clf.coefs_, clf.intercepts_)
    it_final = len(curve)

    def predict(X, it=None):
        clf.coefs_, clf.intercepts_ = best_w if (it is not None and it != it_final) else final_w
        return clf.predict(X).astype("int64")

    return dict(predict=predict, curve=curve, it_final=it_final, t_train=t_train, t_eval=t_eval, stop_reason=stop,
                params=(f"hidden={'-'.join(map(str, a.mlp_hidden))} alpha={a.mlp_alpha} batch={a.mlp_batch} lr={a.mlp_lr} "
                        f"epochs<={a.mlp_epochs} patience={a.mlp_patience}"))


FIT = {"rf": fit_rf, "xgb": fit_xgb, "mlp": fit_mlp}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(FIT), required=True)
    ap.add_argument("--clean", required=True)
    ap.add_argument("--protocol", choices=["time", "random"], required=True,
                    help="time = C (stratified temporal split), random = A (случайное, разбиение строится по сиду)")
    ap.add_argument("--split", default=None, help="для time: parquet с разбиением (03_make_splits.py --protocol time)")
    ap.add_argument("--dedup-on", choices=["all", "model"], default="all", help="только для random (как в 03_make_splits.py)")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--outdir", default="checks")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--cap", type=int, default=20000, help="потоков на класс в train; 0 = без ограничения")
    ap.add_argument("--class-weight", choices=["balanced", "sqrt", "none"], default="balanced")
    ap.add_argument("--n-jobs", type=int, default=-1, help="потоков для rf и xgb (-1 = все ядра)")
    ap.add_argument("--min-support", type=int, default=50)
    ap.add_argument("--verbose", type=int, default=50, help="xgb: печатать val каждые N раундов; mlp: >0 - каждую эпоху (0 = нет)")
    g = ap.add_argument_group("rf")
    g.add_argument("--rf-trees", type=int, default=60)
    g = ap.add_argument_group("xgb")
    g.add_argument("--xgb-rounds", type=int, default=1000, help="максимум раундов (деревьев на класс)")
    g.add_argument("--xgb-patience", type=int, default=50, help="остановка, если macro-F1 на val не растёт столько раундов")
    g.add_argument("--xgb-eta", type=float, default=0.1)
    g.add_argument("--xgb-depth", type=int, default=8)
    g.add_argument("--xgb-min-child-weight", type=float, default=1.0)
    g.add_argument("--xgb-subsample", type=float, default=0.8)
    g.add_argument("--xgb-colsample", type=float, default=0.8)
    g.add_argument("--xgb-lambda", type=float, default=1.0)
    g.add_argument("--xgb-max-bin", type=int, default=256)
    g.add_argument("--xgb-device", default="cpu", help="cpu или cuda")
    g = ap.add_argument_group("mlp")
    g.add_argument("--mlp-hidden", type=int, nargs="+", default=[256, 128])
    g.add_argument("--mlp-epochs", type=int, default=100)
    g.add_argument("--mlp-patience", type=int, default=10, help="остановка, если macro-F1 на val не растёт столько эпох")
    g.add_argument("--mlp-batch", type=int, default=1024)
    g.add_argument("--mlp-lr", type=float, default=1e-3)
    g.add_argument("--mlp-alpha", type=float, default=1e-4, help="L2-регуляризация")
    a = ap.parse_args()
    if a.protocol == "time" and not a.split:
        ap.error("для --protocol time нужен --split")
    os.makedirs(a.outdir, exist_ok=True)
    base = os.path.join(a.outdir, f"{a.model}_{a.tag}")
    for suf in ["", "_perclass", "_curve"]:
        if os.path.exists(base + suf + ".csv"):
            os.remove(base + suf + ".csv")
    rfm = load_module("08_rf_seeds.py", "rf_seeds")
    t0 = time.perf_counter()
    prov = DataProvider(a.clean, a.protocol, a.split, a.dedup_on)
    print(f"[{a.model} {a.tag}] данные подготовлены за {time.perf_counter()-t0:.0f} с; классов {prov.K}, признаков {len(prov.feats)}", flush=True)
    names, K = prov.names, prov.K
    mkey = f"__MACRO_F1_support>={a.min_support}__"

    def metrics_of(y, yp):
        rows = rfm.evaluate(y, yp, names, a.min_support)
        by = {r["class"]: r for r in rows}
        return rows, {"acc": by["__ACCURACY__"]["F1"], "macro_f1_all": by["__MACRO_F1_all_classes__"]["F1"],
                      "macro_f1_ge_support": by[mkey]["F1"],
                      "f1_portscan": by["PortScan"]["F1"] if "PortScan" in by else np.nan}

    for seed in a.seeds:
        a.seed_ = seed
        tw = time.perf_counter()
        D = prov.get(seed, a.cap)
        t_data = time.perf_counter() - tw
        ytr, yva, yte = D["ytr"], D["yva"], D["yte"]
        print(f"[{a.model} {a.tag}] seed {seed}: train {len(ytr)} (из {D['n_train_full']}), val {len(yva)}, test {len(yte)}, "
              f"подготовка {t_data:.0f} с", flush=True)
        sw = class_weights(ytr, K, a.class_weight)
        tf = time.perf_counter()
        F = FIT[a.model](a, D, K, sw)
        t_wall = time.perf_counter() - tf
        curve, best = pick_best(F["curve"], "iter")
        it_best = int(best["iter"])
        yp_final = F["predict"](D["Xte"])
        tp = time.perf_counter()
        yp_best = F["predict"](D["Xte"], it_best)
        t_pred = time.perf_counter() - tp
        rows_f, m_f = metrics_of(yte, yp_final)
        rows_b, m_b = metrics_of(yte, yp_best)
        row = {"tag": a.tag, "model": a.model, "protocol": a.protocol, "seed": seed, "cap": a.cap,
               "dtype": str(D["Xtr"].dtype), "class_weight": a.class_weight, "params": F["params"],
               "n_train": len(ytr), "n_train_full": D["n_train_full"], "n_val": len(yva), "n_test": len(yte),
               "n_features": D["n_features"], "L_final": F["it_final"], "L_best_val": it_best,
               "val_macro_f1_at_best": float(best["macro_f1_ge_support"]), "val_acc_at_best": float(best["acc"]),
               "stop_reason": F["stop_reason"],
               **{f"test_final_{k}": v for k, v in m_f.items()}, **{f"test_best_{k}": v for k, v in m_b.items()},
               "train_time_s": F["t_train"], "eval_val_time_s": F["t_eval"], "predict_test_time_s": t_pred,
               "data_prep_time_s": t_data, "wall_time_s": t_wall, "n_cpu": os.cpu_count(),
               "machine": platform.processor() or platform.machine()}
        pd.DataFrame([row]).to_csv(base + ".csv", mode="a", header=not os.path.exists(base + ".csv"), index=False)
        pc = pd.concat([pd.DataFrame(rows_f).assign(kind="final"), pd.DataFrame(rows_b).assign(kind="bestval")]).assign(tag=a.tag, seed=seed)
        pc.to_csv(base + "_perclass.csv", mode="a", header=not os.path.exists(base + "_perclass.csv"), index=False)
        curve.assign(tag=a.tag, seed=seed).to_csv(base + "_curve.csv", mode="a", header=not os.path.exists(base + "_curve.csv"), index=False)
        print(f"[{a.model} {a.tag}] seed {seed}: итог {F['it_final']}, L*={it_best}, val macro-F1 (>= порога) {best['macro_f1_ge_support']:.4f}, "
              f"test macro-F1 {m_b['macro_f1_all']:.4f}, (>= порога) {m_b['macro_f1_ge_support']:.4f}, F1 PortScan {m_b['f1_portscan']:.3f}, "
              f"accuracy {m_b['acc']:.4f}, обучение {F['t_train']:.0f} с, {F['stop_reason']}", flush=True)
        del D, F
    R = pd.read_csv(base + ".csv")
    print(f"\n=== {a.model} {a.tag}: среднее ± std по {len(R)} сидам (test при L*) ===")
    for c in ["val_macro_f1_at_best", "test_best_macro_f1_all", "test_best_macro_f1_ge_support", "test_best_f1_portscan",
              "test_best_acc", "L_best_val", "train_time_s"]:
        print(f"{c:34s} {R[c].mean():.4f} ± {R[c].std(ddof=1) if len(R) > 1 else float('nan'):.4f}")


if __name__ == "__main__":
    main()
