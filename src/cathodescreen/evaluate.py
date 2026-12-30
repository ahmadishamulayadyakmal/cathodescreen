"""Stage 2/4: voltage baselines under random, framework-group and chemical-system splits.

Usage: python -m cathodescreen.evaluate
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from lightgbm import LGBMRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .clean import OUT, V1_IONS
from .features import FEATURE_SETS, voltage_features
from .ingest import ROOT
from .splits import connected_groups, grouped_folds

REPORTS = ROOT / "reports"
SEED = 0
THREADS = 4
WORKERS = 5


def make_model(name: str, seed: int = SEED, threads: int = THREADS):
    if name == "dummy":
        return DummyRegressor(strategy="median")
    if name == "ridge":
        return make_pipeline(SimpleImputer(), StandardScaler(), RidgeCV(np.logspace(0, 4, 9)))
    if name == "rf":
        return make_pipeline(SimpleImputer(), RandomForestRegressor(
            300, max_features=0.33, min_samples_leaf=2, n_jobs=threads, random_state=seed))
    if name == "extratrees":
        return make_pipeline(SimpleImputer(), ExtraTreesRegressor(
            400, max_features=0.5, min_samples_leaf=2, n_jobs=threads, random_state=seed))
    if name == "lgbm":
        return LGBMRegressor(
            n_estimators=700, learning_rate=0.03, num_leaves=31, min_child_samples=10,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.4, reg_lambda=2.0,
            objective="huber", alpha=1.0, n_jobs=threads, random_state=seed, verbose=-1)
    raise ValueError(name)


def load_usable() -> pd.DataFrame:
    df = pd.read_parquet(OUT / "electrodes.parquet")
    df = df[df.usable].reset_index(drop=True)
    # Chemical-system groups are merged with framework groups so shared hosts cannot leak either.
    df["chemsys_group"] = connected_groups(
        [[f"c:{c}", f"g:{g}"] for c, g in zip(df.framework_chemsys, df.framework_group)])
    df["row_group"] = np.arange(len(df))
    return df


SPLITS = {"random": "row_group", "framework": "framework_group", "chemsys": "chemsys_group"}


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    err = p - y
    ss = ((y - y.mean()) ** 2).sum()
    return {"n": len(y), "mae": float(np.abs(err).mean()),
            "rmse": float(np.sqrt((err**2).mean())),
            "r2": float(1 - (err**2).sum() / ss) if len(y) > 1 and ss > 0 else None}


def cross_val(df, x, model, split, train_ions=None, seed=SEED, folds=5) -> list:
    """Delayed fold jobs. Test rows are always Li/Na; `train_ions` limits the training rows."""
    y = df.average_voltage.to_numpy()
    v1 = df.working_ion.isin(V1_IONS).to_numpy()
    allowed = df.working_ion.isin(train_ions).to_numpy() if train_ions else np.ones(len(df), bool)

    def run(train, test):
        start = time.time()
        fitted = make_model(model, seed).fit(x.iloc[train], y[train])
        fit_s = time.time() - start
        return test, fitted.predict(x.iloc[test]), fit_s

    return [delayed(run)(tr[allowed[tr]], te[v1[te]])
            for tr, te in grouped_folds(df[SPLITS[split]], folds, seed)]


def main() -> int:
    df = load_usable()
    xs = {fs: voltage_features(df, fs) for fs in FEATURE_SETS}
    configs = [(m, "composition", s, None) for m in ("dummy", "ridge", "rf") for s in SPLITS]
    configs += [(m, fs, s, None) for m in ("extratrees", "lgbm") for fs in FEATURE_SETS
                for s in SPLITS]
    configs += [(m, "physics", "framework", V1_IONS) for m in ("extratrees", "lgbm")]
    jobs, spans = [], []
    for model, fs, split, ions in configs:
        batch = cross_val(df, xs[fs], model, split, ions)
        spans.append((len(jobs), len(jobs) + len(batch)))
        jobs += batch
    results = Parallel(WORKERS)(jobs)

    y = df.average_voltage.to_numpy()
    rows, oof = [], {}
    for (model, fs, split, ions), (a, b) in zip(configs, spans):
        pred = np.full(len(df), np.nan)
        for test, p, _ in results[a:b]:
            pred[test] = p
        done = np.isfinite(pred)
        assert done.sum() == df.working_ion.isin(V1_IONS).sum()
        rows.append({"model": model, "features": fs, "split": split,
                     "train_ions": "Li,Na" if ions else "all", **metrics(y[done], pred[done]),
                     "fit_s": round(sum(r[2] for r in results[a:b]), 1)})
        oof[f"{model}|{fs}|{split}|{'v1' if ions else 'all'}"] = pred
    table = pd.DataFrame(rows)
    REPORTS.mkdir(exist_ok=True)
    table.to_csv(REPORTS / "voltage_baselines.csv", index=False)
    pd.DataFrame({"electrode_id": df.electrode_id, "y": y, **oof}).to_parquet(
        OUT / "voltage_oof_baselines.parquet")
    print(table.pivot_table(index=["model", "features", "train_ions"], columns="split",
                            values="mae").round(3).to_string())

    best = table[(table.split == "framework")].sort_values("mae").iloc[0]
    key = f"{best.model}|{best.features}|framework|{'all' if best.train_ions == 'all' else 'v1'}"
    v1 = df.working_ion.isin(V1_IONS)
    breakdown = {
        by: {str(k): metrics(y[g.index], oof[key][g.index]) for k, g in df[v1].groupby(by)}
        for by in ("working_ion", "anion_family", "redox_metals") }
    breakdown["redox_metals"] = {k: v for k, v in breakdown["redox_metals"].items() if v["n"] >= 25}
    bins = pd.cut(df[v1].average_voltage, [-1, 1, 2, 3, 4, 5, 6.5]).astype(str)
    breakdown["voltage_range"] = {k: metrics(y[g.index], oof[key][g.index])
                                  for k, g in df[v1].groupby(bins)}
    (REPORTS / "voltage_error_breakdown.json").write_text(
        json.dumps({"config": key, "breakdown": breakdown}, indent=2), "utf8")
    print("best grouped:", key)
    for by, groups in breakdown.items():
        print(by, {k: (v["n"], round(v["mae"], 3)) for k, v in groups.items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
