"""
exp_data.py: подготовка обучающих/валидационных/тестовых массивов для экспериментов (SCN и др.).
Логика та же, что в 08_rf_seeds.py: статистики предобработки считаются по ПОЛНОМУ train (до ограничения на класс),
затем train ограничивается cap потоками на класс (сид меняет подвыборку), val и test остаются в естественном распределении.

protocol="time":   разбиение C (stratified temporal split) берётся из готового файла --split; предобработка один раз.
protocol="random": разбиение A строится для каждого сида (03_make_splits.split_random) после фильтра дубликатов
                   (--dedup-on all|model); предобработка заново для каждого сида.
"""
import gc, importlib.util, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from prep_common import feature_columns, encode_labels, fit_preprocessor, apply_preprocessor, cap_indices


def load_module(file, name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, file))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


class DataProvider:
    def __init__(self, clean, protocol, split=None, dedup_on="all"):
        assert protocol in ("time", "random")
        self.protocol, self.clean = protocol, clean
        self.feats = feature_columns(clean, keep_dst_port=False)   # без Destination Port
        self.ms = load_module("03_make_splits.py", "make_splits") if protocol == "random" else None
        self.meta = None
        if protocol == "random":  # фильтр может читать все признаки: делаем до загрузки основной матрицы (память)
            meta = pd.read_parquet(clean, columns=self.ms.COLS)
            self.meta = self.ms.prefilter(meta, True, True, dedup_on, clean, None)
            gc.collect()
        base = pd.read_parquet(clean, columns=["flow_id", "label"] + self.feats)
        _, self.names = encode_labels(base["label"], "full")
        name2k = {n: i for i, n in enumerate(self.names)}
        base["y"] = base["label"].astype(str).map(name2k).to_numpy()
        base = base.drop(columns=["label"])
        self.K = len(self.names)
        if protocol == "time":
            sp = pd.read_parquet(split)
            d = base.merge(sp, on="flow_id", how="inner")
            del base; gc.collect()
            d = d[d["split"].isin(["train", "val", "test"])].reset_index(drop=True)
            self.tr = d[d.split == "train"].reset_index(drop=True)
            self.P = fit_preprocessor(self.tr, self.feats)
            va, te = d[d.split == "val"], d[d.split == "test"]
            self.Xva, self.yva = apply_preprocessor(va, self.P), va["y"].to_numpy()
            self.Xte, self.yte = apply_preprocessor(te, self.P), te["y"].to_numpy()
            del d, va, te; gc.collect()
            self.base = None
        else:
            self.base = base

    def get(self, seed, cap):
        """-> dict: Xtr, ytr (с ограничением cap на класс; 0 = без ограничения), Xva, yva, Xte, yte (полные), n_train_full."""
        if self.protocol == "random":
            spl = self.ms.split_random(self.meta, 0.70, 0.15, seed)
            sp = pd.DataFrame({"flow_id": self.meta["flow_id"].to_numpy(), "split": spl.to_numpy()})
            d = self.base.merge(sp, on="flow_id", how="inner")
            tr = d[d.split == "train"].reset_index(drop=True)
            P = fit_preprocessor(tr, self.feats)
            va, te = d[d.split == "val"], d[d.split == "test"]
            Xva, yva = apply_preprocessor(va, P), va["y"].to_numpy()
            Xte, yte = apply_preprocessor(te, P), te["y"].to_numpy()
            del d, va, te; gc.collect()
        else:
            tr, P, Xva, yva, Xte, yte = self.tr, self.P, self.Xva, self.yva, self.Xte, self.yte
        ytr_full = tr["y"].to_numpy()
        keep = cap_indices(ytr_full, cap, seed)
        Xtr = apply_preprocessor(tr.iloc[keep], P)
        return {"Xtr": Xtr, "ytr": ytr_full[keep], "Xva": Xva, "yva": yva, "Xte": Xte, "yte": yte,
                "n_train_full": len(ytr_full), "n_features": len(P["feats"])}
