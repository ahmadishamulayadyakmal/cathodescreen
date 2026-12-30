"""Stage 4: property models and the Materials Project <-> JARVIS cross-database test.

For each shared property a model is trained on 80% of the formulas of one database and scored on
  within   held-out formulas of the same database
  cross    rows of the other database whose reduced formula was not in the training rows
The `dft_vs_dft` rows compare both databases on matched materials (same reduced formula and space
group, volume per atom within 5%): the disagreement no cross-database model can be blamed for.

Usage: python -m cathodescreen.crossdb
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from lightgbm import LGBMRegressor
from pymatgen.core import Composition

from .chem import composition_features
from .clean import OUT
from .evaluate import REPORTS, metrics
from .splits import grouped_folds

PROPERTIES = {  # unit, physically plausible window (drops failed calculations such as K = -300 GPa)
    "formation_energy_per_atom": ("eV/atom", (-6, 5)),
    "energy_above_hull": ("eV/atom", (0, 5)),
    "band_gap": ("eV", (0, 20)),
    "bulk_modulus": ("GPa", (1, 600)),
    "shear_modulus": ("GPa", (1, 600)),
}
STRUCTURE = ["density", "volume_per_atom", "spacegroup"]


def property_features(df: pd.DataFrame) -> pd.DataFrame:
    unique = pd.Index(df.formula_reduced.unique())
    comps = [{str(k): float(v) for k, v in Composition(f).items()} for f in unique]
    x = composition_features(comps).iloc[unique.get_indexer(df.formula_reduced)]
    x = x.reset_index(drop=True)
    for column in STRUCTURE:
        x[column] = df[column].to_numpy("float32")
    return x


def make_property_model(threads: int, seed: int = 0) -> LGBMRegressor:
    return LGBMRegressor(
        n_estimators=1200, learning_rate=0.06, num_leaves=127, min_child_samples=15,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.4, reg_lambda=1.0, max_bin=127,
        n_jobs=threads, random_state=seed, verbose=-1)


def _target(df: pd.DataFrame, prop: str) -> np.ndarray:
    y = df[prop].to_numpy(float).copy()
    low, high = PROPERTIES[prop][1]
    y[~((y >= low) & (y <= high))] = np.nan
    return y


def _run(prop, name, db, x, other_name, other, x_other, threads):
    y, y_other = _target(db, prop), _target(other, prop)
    rows = np.flatnonzero(np.isfinite(y))
    train, test = next(grouped_folds(db.formula_reduced.to_numpy()[rows], 5, seed=0))
    train, test = rows[train], rows[test]
    model = make_property_model(threads).fit(x.iloc[train], y[train])
    novel = ~other.formula_reduced.isin(set(db.formula_reduced.iloc[train])).to_numpy()
    cross = np.flatnonzero(np.isfinite(y_other) & novel)
    base = np.median(y[train])
    out = []
    for kind, tested, frame, target, rows_ in (("within", name, x, y, test),
                                              ("cross", other_name, x_other, y_other, cross)):
        out.append({"property": prop, "unit": PROPERTIES[prop][0], "test": kind, "train_db": name,
                    "test_db": tested, "n_train": len(train),
                    **metrics(target[rows_], model.predict(frame.iloc[rows_])),
                    "dummy_mae": float(np.abs(target[rows_] - base).mean())})
    return out


def dft_vs_dft(mp: pd.DataFrame, jarvis: pd.DataFrame) -> list[dict]:
    key = ["formula_reduced", "spacegroup"]
    pairs = mp.merge(jarvis, on=key, suffixes=("_mp", "_jv"))
    ratio = pairs.volume_per_atom_jv / pairs.volume_per_atom_mp
    pairs = pairs[(ratio - 1).abs() < 0.05].copy()
    pairs["gap"] = (ratio - 1).abs()
    pairs = pairs.sort_values("gap").drop_duplicates("material_id_jv").drop_duplicates("material_id_mp")
    rows = []
    for prop, (unit, _) in PROPERTIES.items():
        a = _target(pairs.rename(columns={f"{prop}_mp": prop}), prop)
        b = _target(pairs.rename(columns={f"{prop}_jv": prop}), prop)
        ok = np.isfinite(a) & np.isfinite(b)
        rows.append({"property": prop, "unit": unit, "test": "dft_vs_dft", "train_db": "MP",
                     "test_db": "JARVIS", **metrics(b[ok], a[ok])})
    return rows


def main() -> int:
    mp = pd.read_parquet(OUT / "materials.parquet")
    jarvis = pd.read_parquet(OUT / "jarvis.parquet")
    x_mp, x_jv = property_features(mp), property_features(jarvis)
    jobs = [delayed(_run)(p, *side, 8) for p in PROPERTIES for side in (
        ("MP", mp, x_mp, "JARVIS", jarvis, x_jv), ("JARVIS", jarvis, x_jv, "MP", mp, x_mp))]
    # Threads, not processes: LightGBM releases the GIL and the feature tables stay shared.
    results = Parallel(2, backend="threading")(jobs)
    table = pd.DataFrame([r for out in results for r in out] + dft_vs_dft(mp, jarvis))
    REPORTS.mkdir(exist_ok=True)
    table.to_csv(REPORTS / "cross_database.csv", index=False)
    print(table.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
