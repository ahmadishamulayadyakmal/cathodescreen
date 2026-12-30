"""Feature sets for voltage. The same function serves training, candidate scoring and the API.

composition  framework composition, working ion, ion ratios, nominal redox states
structure    + density, volume per atom and symmetry of the discharged phase
dft          + DFT energies and band gap of the discharged phase (known for database candidates)
physics      + voltage from the reaction energy, using a graph network for the emptied host
"""

from __future__ import annotations

import pandas as pd
from pymatgen.core import Composition

from .chem import WORKING_IONS, composition_features
from .ingest import ROOT

STRUCTURE = ["density", "volume_per_atom", "spacegroup"]
DFT = ["formation_energy_per_atom", "energy_above_hull", "band_gap"]
FEATURE_SETS = ("composition", "structure", "dft", "physics")
PHYSICS = ROOT / "data" / "interim" / "physics.parquet"
_CRYSTAL_SYSTEM_STARTS = [0, 2, 15, 74, 142, 167, 194, 230]


def voltage_features(df: pd.DataFrame, feature_set: str) -> pd.DataFrame:
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"unknown feature set {feature_set!r}")
    comps = [{str(k): float(v) for k, v in Composition(f).items()} for f in df.framework_formula]
    x = composition_features(comps)
    for i, name in enumerate(("ion_charge", "ion_radius", "ion_potential")):
        x[name] = [WORKING_IONS[ion][i] for ion in df.working_ion]
    for ion in WORKING_IONS:
        x[f"is_{ion}"] = (df.working_ion == ion).to_numpy(float)
    for name in ("ion_ratio_charge", "ion_ratio_discharge", "redox_state_charge",
                 "redox_state_discharge"):
        x[name] = df[name].to_numpy(float)
    x["ion_ratio_change"] = x.ion_ratio_discharge - x.ion_ratio_charge
    x["redox_state_change"] = x.redox_state_charge - x.redox_state_discharge
    if feature_set != "composition":
        for name in STRUCTURE:
            x[f"host_{name}"] = _host(df, name)
        x["host_crystal_system"] = pd.cut(
            x.host_spacegroup, _CRYSTAL_SYSTEM_STARTS, labels=False).astype(float)
    if feature_set in ("dft", "physics"):
        for name in DFT:
            x[f"host_{name}"] = _host(df, name)
    if feature_set == "physics":
        ids = df.id_discharge if "id_discharge" in df else df.material_id
        table = pd.read_parquet(PHYSICS).set_index(["material_id", "working_ion"])
        empty = table.empty_host_energy.reindex(
            pd.MultiIndex.from_arrays([ids, df.working_ion])).to_numpy()
        ratio = x.ion_ratio_discharge.to_numpy(float)
        x["empty_host_energy"] = empty
        # Per framework atom: host + ratio * metal -> discharged phase. Metal is the energy zero.
        x["voltage_from_energies"] = (
            empty - (1 + ratio) * x.host_formation_energy_per_atom) / (ratio * x.ion_charge)
    return x.astype("float32")


def _host(df: pd.DataFrame, name: str):
    """Electrode rows carry `discharge_*` columns, candidates are the discharged phase itself."""
    if name == "energy_above_hull" and "stability_discharge" in df:
        return df.stability_discharge.to_numpy(float)
    column = f"discharge_{name}"
    return df[column if column in df else name].to_numpy(float)
