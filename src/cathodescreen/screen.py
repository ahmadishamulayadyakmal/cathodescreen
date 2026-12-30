"""Stage 6: the screening engine.

`build()` joins DFT electrodes and scored candidates into one table. `screen()` applies the user's
constraints and marks the Pareto frontier. There is no hidden score.

Usage: python -m cathodescreen.screen      (rebuild data/processed/screening.parquet)
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from pymatgen.core import Composition

from .clean import GNOME, OUT, V1_IONS
from .pareto import pareto_mask

OBJECTIVES = {  # column -> True when larger is better
    "voltage": True, "capacity_grav": True, "energy_grav": True, "ehull": False,
    "voltage_halfwidth": False, "delta_volume": False, "band_gap": False,
}
PRESETS = {
    "voltage_stability": ("voltage", "ehull"),
    "energy_uncertainty": ("energy_grav", "voltage_halfwidth"),
    "capacity_volume": ("capacity_grav", "delta_volume"),
    "gap_stability": ("band_gap", "ehull"),
    "energy_stability": ("energy_grav", "ehull"),
}
# High energy but a wide interval or unfamiliar chemistry: shown and labelled, never hidden.
UPSIDE_ENERGY_QUANTILE = 0.75
LOW_CONFIDENCE_QUANTILE = 0.75

COLUMNS = [
    "id", "origin", "working_ion", "formula", "formula_charge", "framework", "anion_family",
    "redox_metals", "elements", "voltage", "voltage_source", "voltage_dft", "voltage_pred",
    "voltage_low", "voltage_high", "voltage_halfwidth", "ood_tier", "ood_distance",
    "redox_realistic", "capacity_grav", "capacity_vol", "energy_grav", "energy_vol", "ehull", "ehull_charge",
    "delta_volume", "band_gap", "formation_energy", "density", "spacegroup", "theoretical",
    "confidence_label", "material_id", "material_id_charge", "source", "source_version", "license",
]
_PREDICTED = ["voltage_pred", "voltage_low", "voltage_high", "voltage_halfwidth", "ood_tier",
              "ood_distance"]


def build() -> pd.DataFrame:
    electrodes = pd.read_parquet(OUT / "electrodes.parquet")
    electrodes = electrodes[electrodes.usable & electrodes.working_ion.isin(V1_IONS)]
    # Out-of-fold predictions: each was made by a model that never saw that framework.
    oof = pd.read_parquet(OUT / "voltage_oof_blend.parquet")
    e = electrodes.merge(oof, on="electrode_id", validate="one_to_one")
    if len(e) != len(electrodes):
        raise RuntimeError("out-of-fold predictions are stale: rerun cathodescreen.blend")
    e = e.assign(
        id=e.electrode_id, origin="dft_electrode", formula=e.formula_discharge,
        framework=e.framework_formula, voltage=e.average_voltage, voltage_dft=e.average_voltage,
        voltage_source="DFT (MP insertion electrode)", ehull=e.stability_discharge,
        ehull_charge=e.stability_charge, delta_volume=e.max_delta_volume,
        band_gap=e.discharge_band_gap, formation_energy=e.discharge_formation_energy_per_atom,
        density=e.discharge_density, spacegroup=e.discharge_spacegroup,
        theoretical=e.discharge_theoretical, material_id=e.id_discharge,
        material_id_charge=e.id_charge)

    c = pd.read_parquet(OUT / "candidates.parquet")
    predicted = pd.read_parquet(OUT / "voltage_candidates_blend.parquet",
                                columns=["candidate_id", *_PREDICTED])
    n = len(c)
    c = c.merge(predicted, on="candidate_id", validate="one_to_one")
    if len(c) != n:
        raise RuntimeError("candidate predictions are stale: rerun cathodescreen.blend")
    c = c.assign(
        id=c.candidate_id, origin="ml_candidate", redox_realistic=True, formula=c.formula_discharge,
        framework=c.framework_formula, voltage=c.voltage_pred, voltage_dft=np.nan,
        voltage_source="ML prediction", energy_grav=c.voltage_pred * c.capacity_grav,
        energy_vol=c.voltage_pred * c.capacity_vol, ehull=c.energy_above_hull,
        ehull_charge=np.nan, delta_volume=np.nan,
        formation_energy=c.formation_energy_per_atom, material_id_charge=None)

    for frame in (e, c):
        high = frame.energy_grav >= frame.energy_grav.quantile(UPSIDE_ENERGY_QUANTILE)
        unsure = (frame.voltage_halfwidth >= frame.voltage_halfwidth.quantile(
            LOW_CONFIDENCE_QUANTILE)) | (frame.ood_tier == "out")
        frame["confidence_label"] = np.select(
            [frame.origin == "dft_electrode", high & unsure, unsure],
            ["DFT value", "high upside, low confidence", "low confidence"], "in domain")
        frame["elements"] = [sorted(Composition(f).get_el_amt_dict()) for f in frame.formula]
    table = pd.concat([e.reindex(columns=COLUMNS).astype({"material_id_charge": object}),
                       c.reindex(columns=COLUMNS).astype({"material_id_charge": object})],
                      ignore_index=True)
    if table.id.duplicated().any():
        raise RuntimeError("duplicate ids in the screening table")
    return table


@dataclass
class Query:
    working_ions: list[str] = field(default_factory=lambda: list(V1_IONS))
    origins: list[str] = field(default_factory=lambda: ["dft_electrode", "ml_candidate"])
    require_all: list[str] = field(default_factory=list)
    require_any: list[str] = field(default_factory=list)
    exclude: list[str] = field(default_factory=list)
    families: list[str] = field(default_factory=list)
    voltage_min: float | None = None
    voltage_max: float | None = None
    capacity_min: float | None = None
    ehull_max: float | None = None
    band_gap_max: float | None = None
    uncertainty_max: float | None = None  # interval half-width in V, ML candidates only
    delta_volume_max: float | None = None  # unknown values are kept
    allow_ood: bool = True
    include_gnome: bool = True
    # Leaves out DFT electrodes that only reach their capacity with metals such as Fe4+ in a
    # fluoride. Candidates are capped at realistic states already.
    realistic_redox: bool = True
    # When true the whole interval has to satisfy the voltage limits, not only the point value.
    robust_voltage: bool = False
    objectives: tuple[str, ...] = PRESETS["voltage_stability"]


def screen(table: pd.DataFrame, q: Query) -> pd.DataFrame:
    """Rows meeting every constraint, with `pareto` marking the non-dominated ones."""
    unknown = set(q.objectives) - set(OBJECTIVES)
    if unknown or not q.objectives:
        raise ValueError(f"objectives must be chosen from {sorted(OBJECTIVES)}")
    ml = table.origin == "ml_candidate"
    keep = table.working_ion.isin(q.working_ions) & table.origin.isin(q.origins)
    if q.families:
        keep &= table.anion_family.isin(q.families)
    if q.require_all or q.require_any or q.exclude:
        need, some, ban = set(q.require_all), set(q.require_any), set(q.exclude)
        keep &= np.array([need <= (s := set(e)) and (not some or bool(some & s)) and not ban & s
                          for e in table.elements], dtype=bool)
    low = table.voltage.where(~(ml & q.robust_voltage), table.voltage_low)
    high = table.voltage.where(~(ml & q.robust_voltage), table.voltage_high)
    if q.voltage_min is not None:
        keep &= low >= q.voltage_min
    if q.voltage_max is not None:
        keep &= high <= q.voltage_max
    if q.capacity_min is not None:
        keep &= table.capacity_grav >= q.capacity_min
    if q.ehull_max is not None:
        # Both phases when both are known; only the discharged phase is known for candidates.
        keep &= table[["ehull", "ehull_charge"]].max(axis=1) <= q.ehull_max
    if q.band_gap_max is not None:
        keep &= table.band_gap <= q.band_gap_max
    if q.uncertainty_max is not None:
        keep &= ~ml | (table.voltage_halfwidth <= q.uncertainty_max)
    if q.delta_volume_max is not None:
        keep &= ~(table.delta_volume > q.delta_volume_max)
    if q.realistic_redox:
        keep &= table.redox_realistic.astype(bool)
    if not q.include_gnome:
        keep &= table.source != GNOME
    if not q.allow_ood:
        keep &= ~ml | (table.ood_tier != "out")
    hits = table[keep].copy()
    values = hits[list(q.objectives)].to_numpy(float, copy=True)
    if "voltage_halfwidth" in q.objectives:
        # A DFT voltage has no model uncertainty.
        values[:, q.objectives.index("voltage_halfwidth")] = np.where(
            hits.origin == "dft_electrode", 0.0, hits.voltage_halfwidth)
    hits["pareto"] = pareto_mask(values, [OBJECTIVES[o] for o in q.objectives])
    first = q.objectives[0]
    return hits.sort_values(["pareto", first], ascending=[False, not OBJECTIVES[first]])


def load_table() -> pd.DataFrame:
    return pd.read_parquet(OUT / "screening.parquet")


def main() -> int:
    table = build()
    table.to_parquet(OUT / "screening.parquet", index=False)
    print(table.groupby(["origin", "working_ion"]).size().to_string())
    print(table[table.origin == "ml_candidate"].groupby("confidence_label").size().to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
