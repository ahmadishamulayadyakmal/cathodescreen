"""Stage 3+5: the screening predictor, mean of LightGBM and graph network, with its own intervals.

Every number is out-of-fold. Interval widths used on one fold are calibrated on the other four.
The first split setting is where design choices were made; the others only test them.

Usage: python -m cathodescreen.blend      (after `gnn`)
"""

from __future__ import annotations

import json
import sys

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .clean import OUT, V1_IONS
from .evaluate import REPORTS, SPLITS, THREADS, WORKERS, load_usable, make_model, metrics
from .features import voltage_features
from .gnn import SETTINGS, oof_path
from .graphs import INTERIM
from .splits import grouped_folds
from .uncertainty import (
    ALPHA,
    ARTIFACTS,
    ENSEMBLE,
    Distance,
    _isotonic,
    interval_report,
    summary_line,
)


class Calibrator:
    """Half-width = q * sqrt(f(disagreement) * g(distance)); f and g are monotone error models."""

    def fit(self, residual: np.ndarray, spread: np.ndarray, dist: np.ndarray) -> Calibrator:
        self.by_spread, self.by_dist = _isotonic(spread, residual), _isotonic(dist, residual)
        score = np.sort(residual / self.scale(spread, dist))
        rank = min(int(np.ceil((len(score) + 1) * (1 - ALPHA))), len(score)) - 1
        self.q = float(score[rank])
        self.p90, self.p99 = np.quantile(dist, [0.9, 0.99])
        return self

    def scale(self, spread: np.ndarray, dist: np.ndarray) -> np.ndarray:
        return np.sqrt(self.by_spread.predict(spread) * self.by_dist.predict(dist))

    def frame(self, mean: np.ndarray, spread: np.ndarray, dist: np.ndarray) -> pd.DataFrame:
        half = self.q * self.scale(spread, dist)
        tier = np.where(dist > self.p99, "out", np.where(dist > self.p90, "edge", "in"))
        return pd.DataFrame({
            "voltage_pred": mean, "voltage_low": mean - half, "voltage_high": mean + half,
            "voltage_halfwidth": half, "ensemble_std": spread, "ood_distance": dist,
            "ood_tier": tier})


def combine(lgbm: np.ndarray, gnn: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and disagreement. Rows without a graph prediction fall back to LightGBM alone."""
    g = gnn.mean(axis=1)
    mean = np.where(np.isfinite(g), (lgbm + g) / 2, lgbm)
    spread = np.sqrt((lgbm - g) ** 2 / 4 + gnn.var(axis=1))
    # No second opinion means no evidence of agreement: use a wide, not a zero, disagreement.
    return mean, np.where(np.isfinite(spread), spread, np.nanquantile(spread, 0.95))


def _fit(x: pd.DataFrame, y: np.ndarray, rows: np.ndarray, seed: int):
    return make_model("lgbm", seed, THREADS).fit(x.iloc[rows], y[rows])


def out_of_fold(df: pd.DataFrame, x: pd.DataFrame, split: str, seed: int, pool: Parallel) -> dict:
    y, v1 = df.average_voltage.to_numpy(), df.working_ion.isin(V1_IONS).to_numpy()
    folds = [(tr, te[v1[te]]) for tr, te in grouped_folds(df[SPLITS[split]], 5, seed=seed)]
    models = pool(delayed(_fit)(x, y, tr, s) for tr, _ in folds for s in range(ENSEMBLE))
    lgbm, dist = np.full(len(df), np.nan), np.full(len(df), np.nan)
    fold = np.full(len(df), -1)
    for k, (tr, te) in enumerate(folds):
        lgbm[te] = np.mean([m.predict(x.iloc[te])
                            for m in models[k * ENSEMBLE:(k + 1) * ENSEMBLE]], axis=0)
        dist[te], fold[te] = Distance().fit(x.iloc[tr])(x.iloc[te]), k
    raw = np.load(oof_path(split, seed))
    if list(raw["electrode_id"]) != list(df.electrode_id):
        raise RuntimeError("stale graph predictions: rerun cathodescreen.gnn")
    mean, spread = np.full(len(df), np.nan), np.full(len(df), np.nan)
    mean[v1], spread[v1] = combine(lgbm[v1], raw["gnn"][v1])
    return {"lgbm": lgbm, "gnn": raw["gnn"], "raw": raw, "mean": mean, "spread": spread,
            "dist": dist, "fold": fold, "residual": np.abs(y - mean), "v1": v1}


def cross_fitted(o: dict) -> pd.DataFrame:
    parts = []
    for k in range(5):
        cal, te = np.flatnonzero(o["v1"] & (o["fold"] != k)), np.flatnonzero(o["fold"] == k)
        c = Calibrator().fit(o["residual"][cal], o["spread"][cal], o["dist"][cal])
        parts.append(c.frame(o["mean"][te], o["spread"][te], o["dist"][te]).set_index(te))
    return pd.concat(parts).sort_index()


def compare(df: pd.DataFrame, o: dict, group: str) -> list[dict]:
    """MAE of each member, with a paired bootstrap over whole groups for the gain over LightGBM."""
    g = o["gnn"].mean(axis=1)
    preds = {"LightGBM (5 seeds)": o["lgbm"], f"graph network ({o['gnn'].shape[1]} seeds)": g,
             "mean of both": o["mean"]}
    if "gnn_scratch" in o["raw"]:
        preds["graph network, 1 seed"] = o["gnn"][:, 0]
        preds["same, no pretraining"] = o["raw"]["gnn_scratch"][:, 0]
    ok = np.isfinite(o["lgbm"]) & np.isfinite(g)
    y = df.average_voltage.to_numpy()[ok]
    _, codes = np.unique(df[group].to_numpy()[ok], return_inverse=True)
    counts, base = np.bincount(codes), np.abs(o["lgbm"][ok] - y)
    draws = np.random.default_rng(0).multinomial(
        len(counts), np.full(len(counts), 1 / len(counts)), 4000)
    rows = []
    for name, p in preds.items():
        gain = np.bincount(codes, weights=base - np.abs(p[ok] - y))
        low, high = np.quantile(draws @ gain / (draws @ counts), [0.025, 0.975])
        rows.append({"model": name, **metrics(y, p[ok]), "gain": float(gain.sum() / len(y)),
                     "gain_low": float(low), "gain_high": float(high)})
    return rows


def main() -> int:
    df = load_usable()
    x = voltage_features(df, "physics")
    y = df.average_voltage.to_numpy()
    report, results = {}, {}
    with Parallel(WORKERS) as pool:
        for split, seed in SETTINGS:
            name = f"{split}_{seed}"
            o = results[name] = out_of_fold(df, x, split, seed, pool)
            p = cross_fitted(o)
            report[name] = {**interval_report(df, p), "models": compare(df, o, SPLITS[split]),
                            "gnn_fit_s": float(o["raw"]["fit_s"]),
                            "gnn_ms_per_1000": float(o["raw"]["ms_per_1000"])}
            print(summary_line(name, report[name]))
            print(pd.DataFrame(report[name]["models"]).round(4).to_string(index=False), flush=True)
            if (split, seed) == SETTINGS[0]:
                p.assign(electrode_id=df.electrode_id.loc[p.index]).to_parquet(
                    OUT / "voltage_oof_blend.parquet", index=False)
        models = pool(delayed(_fit)(x, y, np.arange(len(df)), s) for s in range(ENSEMBLE))
    (REPORTS / "voltage_model.json").write_text(json.dumps(report, indent=2), "utf8")

    distance = Distance().fit(x)
    joblib.dump({"models": models, "distance": distance, "columns": list(x.columns)},
                ARTIFACTS / "voltage_lgbm.joblib", compress=3)
    first = results["{}_{}".format(*SETTINGS[0])]
    v1 = first["v1"]
    calibrator = Calibrator().fit(first["residual"][v1], first["spread"][v1], first["dist"][v1])
    candidates = pd.read_parquet(OUT / "candidates.parquet")
    xc = voltage_features(candidates, "physics")
    lgbm = np.mean([m.predict(xc) for m in models], axis=0)
    g = np.load(INTERIM / "gnn_candidates.npz")
    gnn = pd.DataFrame(g["pred"], index=g["candidate_id"]).reindex(candidates.candidate_id)
    mean, spread = combine(lgbm, gnn.to_numpy())
    calibrator.frame(mean, spread, distance(xc)).assign(
        candidate_id=candidates.candidate_id).to_parquet(
        OUT / "voltage_candidates_blend.parquet", index=False)
    print("candidates", len(candidates), "without a graph:", int(gnn.isna().any(axis=1).sum()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
