"""Stage 5: formula-only voltage model with normalised conformal intervals and an OOD indicator.

All calibration happens on framework-grouped out-of-fold predictions inside the training rows, so
an outer test fold never influences its own interval width.

Usage: python -m cathodescreen.uncertainty      (nested evaluation, then fit + save final models)
"""

from __future__ import annotations

import json
import sys

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.isotonic import IsotonicRegression
from sklearn.neighbors import NearestNeighbors

from .clean import V1_IONS
from .evaluate import REPORTS, SPLITS, THREADS, WORKERS, load_usable, make_model, metrics
from .features import voltage_features
from .ingest import ROOT
from .splits import grouped_folds

ARTIFACTS = ROOT / "artifacts"
ALPHA = 0.10
ENSEMBLE = 5
INNER_FOLDS = 5
# Distances use composition and ion descriptors only, so both feature sets share one OOD meaning.
_DISTANCE_COLUMNS = ("_mean", "_dev", "ion_charge", "ion_radius", "ion_ratio_discharge",
                     "redox_state_discharge", "redox_state_charge")


def _fit_predict(x, y, train, test, seed):
    return make_model("lgbm", seed, THREADS).fit(x.iloc[train], y[train]).predict(x.iloc[test])


class Distance:
    """Mean standardised distance to the five nearest training rows."""

    def fit(self, x: pd.DataFrame) -> Distance:
        self.columns = [c for c in x if c.endswith(_DISTANCE_COLUMNS)]
        raw = x[self.columns]
        self.median, self.std = raw.median(), raw.std().replace(0, 1).fillna(1)
        self.nn = NearestNeighbors(n_neighbors=5, n_jobs=THREADS).fit(self._scale(x))
        return self

    def _scale(self, x: pd.DataFrame) -> np.ndarray:
        z = (x[self.columns].fillna(self.median) - self.median) / self.std
        return (z / np.sqrt(len(self.columns))).to_numpy()

    def __call__(self, x: pd.DataFrame) -> np.ndarray:
        return self.nn.kneighbors(self._scale(x))[0].mean(axis=1)


class VoltageModel:
    """LightGBM seed ensemble; interval = mean +/- q * scale(spread, distance)."""

    def __init__(self, feature_set: str):
        self.feature_set = feature_set

    def fit(self, df: pd.DataFrame, x: pd.DataFrame, pool: Parallel) -> VoltageModel:
        y = df.average_voltage.to_numpy()
        self.columns = list(x.columns)
        folds = list(grouped_folds(df.framework_group, INNER_FOLDS, seed=11))
        jobs = [delayed(_fit_predict)(x, y, tr, te, s) for tr, te in folds for s in range(ENSEMBLE)]
        everything = np.arange(len(df))
        jobs += [delayed(_fit_model)(x, y, everything, s) for s in range(ENSEMBLE)]
        out = pool(jobs)
        self.models = out[-ENSEMBLE:]

        oof = np.empty((len(df), ENSEMBLE))
        dist = np.empty(len(df))
        for k, (tr, te) in enumerate(folds):
            oof[te] = np.column_stack(out[k * ENSEMBLE:(k + 1) * ENSEMBLE])
            dist[te] = Distance().fit(x.iloc[tr])(x.iloc[te])
        self.distance = Distance().fit(x)
        residual = np.abs(y - oof.mean(axis=1))
        spread = oof.std(axis=1)

        # Calibrate on the ions we make claims about.
        cal = df.working_ion.isin(V1_IONS).to_numpy()
        self.scale_spread = _isotonic(spread[cal], residual[cal])
        self.scale_dist = _isotonic(dist[cal], residual[cal])
        score = np.sort(residual[cal] / self._scale(spread[cal], dist[cal]))
        rank = min(int(np.ceil((len(score) + 1) * (1 - ALPHA))), len(score)) - 1
        self.q = float(score[rank])
        self.dist_p90, self.dist_p99 = (float(v) for v in np.quantile(dist[cal], [0.9, 0.99]))
        return self

    def _scale(self, spread: np.ndarray, dist: np.ndarray) -> np.ndarray:
        return np.sqrt(self.scale_spread.predict(spread) * self.scale_dist.predict(dist))

    def predict(self, x: pd.DataFrame) -> pd.DataFrame:
        x = x[self.columns]
        members = np.column_stack([m.predict(x) for m in self.models])
        mean, spread, dist = members.mean(axis=1), members.std(axis=1), self.distance(x)
        half = self.q * self._scale(spread, dist)
        tier = np.where(dist > self.dist_p99, "out", np.where(dist > self.dist_p90, "edge", "in"))
        return pd.DataFrame({
            "voltage_pred": mean, "voltage_low": mean - half, "voltage_high": mean + half,
            "voltage_halfwidth": half, "ensemble_std": spread, "ood_distance": dist,
            "ood_tier": tier}, index=x.index)


def _fit_model(x, y, train, seed):
    return make_model("lgbm", seed, THREADS).fit(x.iloc[train], y[train])


def _isotonic(v: np.ndarray, residual: np.ndarray) -> IsotonicRegression:
    # The floor keeps a few lucky low-spread calibration rows from producing zero-width intervals.
    return IsotonicRegression(y_min=0.25 * residual.mean(), out_of_bounds="clip").fit(v, residual)


def coverage_table(y: np.ndarray, p: pd.DataFrame, by: pd.Series) -> dict:
    hit = (y >= p.voltage_low) & (y <= p.voltage_high)
    return {str(k): {"n": len(i), "coverage": float(hit[i].mean()),
                     "mean_halfwidth": float(p.voltage_halfwidth[i].mean()),
                     "mae": float(np.abs(y[i] - p.voltage_pred[i]).mean())}
            for k, i in by.groupby(by).groups.items()}


def interval_report(df: pd.DataFrame, p: pd.DataFrame) -> dict:
    """Accuracy and coverage of predictions `p`, indexed by the row number in `df`."""
    y, d = df.average_voltage.loc[p.index], df.loc[p.index]
    hit = (y >= p.voltage_low) & (y <= p.voltage_high)
    families = coverage_table(y, p, d.anion_family)
    return {
        **metrics(y.to_numpy(), p.voltage_pred.to_numpy()), "nominal": 1 - ALPHA,
        "coverage": float(hit.mean()), "median_halfwidth": float(p.voltage_halfwidth.median()),
        "spearman_halfwidth_vs_error": float(
            p.voltage_halfwidth.corr((y - p.voltage_pred).abs(), "spearman")),
        "by_ion": coverage_table(y, p, d.working_ion),
        "by_ood_tier": coverage_table(y, p, p.ood_tier),
        "by_family": {k: v for k, v in families.items() if v["n"] >= 40}}


def summary_line(name: str, r: dict) -> str:
    return (f"{name:24} MAE {r['mae']:.3f} RMSE {r['rmse']:.3f} R2 {r['r2']:.3f} coverage "
            f"{r['coverage']:.3f} half-width {r['median_halfwidth']:.2f}")


def main() -> int:
    df = load_usable()
    v1 = df.working_ion.isin(V1_IONS).to_numpy()
    x = voltage_features(df, "composition")
    report = {}
    ARTIFACTS.mkdir(exist_ok=True)
    with Parallel(WORKERS) as pool:
        for split in ("framework", "chemsys"):
            parts = []
            for tr, te in grouped_folds(df[SPLITS[split]], 5, seed=0):
                sub = df.iloc[tr].reset_index(drop=True)
                model = VoltageModel("composition").fit(sub, x.iloc[tr].reset_index(drop=True), pool)
                parts.append(model.predict(x.iloc[te[v1[te]]]))
            report[split] = interval_report(df, pd.concat(parts).sort_index())
            print(summary_line(f"formula only, {split}", report[split]), flush=True)
        joblib.dump(VoltageModel("composition").fit(df, x, pool),
                    ARTIFACTS / "voltage_composition.joblib", compress=3)
    (REPORTS / "formula_model.json").write_text(json.dumps(report, indent=2), "utf8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
