"""Stage 1: raw files -> clean, provenance-carrying tables.

Usage: python -m cathodescreen.clean

Outputs in data/processed:
  electrodes.parquet   one row per MP insertion electrode (all working ions)
  materials.parquet    MP materials (GNoME included), with DFT properties
  candidates.parquet   Li/Na cathode-like materials that have no MP electrode entry
  jarvis.parquet       JARVIS-DFT materials for cross-database tests
  cathodescreen.duckdb the same tables for SQL auditing
"""

from __future__ import annotations

import json
import sys
import warnings
import zipfile

import duckdb
import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq
from pymatgen.core import Composition

from .chem import (
    ANIONS,
    REDOX_METALS,
    WORKING_IONS,
    anion_family,
    element_table,
    gravimetric_capacity,
    nominal_redox_state,
    removable_ions,
    within_redox_limits,
)
from .ingest import MP_VERSION, RAW, ROOT, SOURCES
from .splits import connected_groups

OUT = ROOT / "data" / "processed"
V1_IONS = ("Li", "Na")
GNOME = "Materials Project (GNoME)"
# Quality thresholds act on stability and structure change, not on the voltage target itself.
MAX_EHULL = 0.3  # eV/atom, on both the charged and the discharged phase
MAX_DELTA_VOLUME = 0.5  # beyond this the reaction is not insertion into a preserved host
# A residual sanity window; rows outside it are flagged and counted in the quality report.
VOLTAGE_WINDOW = (-1.0, 6.5)


def _comp(formula: str) -> dict[str, float]:
    return {str(k): float(v) for k, v in Composition(formula).items()}


warnings.filterwarnings("ignore", message="No Pauling electronegativity")


def _plain_formula(comp: dict[str, float]) -> str:
    return "".join(f"{e}{n:g}" if n != 1 else e
                   for e, n in ((e, round(n, 3)) for e, n in comp.items()) if n)


def _describe(comps: list[dict[str, float]]) -> dict[str, list]:
    return {
        "anion_family": [anion_family(c) for c in comps],
        "redox_metals": ["-".join(sorted(set(c) & REDOX_METALS)) for c in comps],
        "n_elements": [len(c) for c in comps],
    }


def load_summary() -> pd.DataFrame:
    table = pq.read_table(
        RAW / SOURCES["mp_summary"]["path"],
        columns=["material_id", "formula_pretty", "energy_above_hull", "formation_energy_per_atom",
                 "band_gap", "bulk_modulus", "shear_modulus", "density", "volume", "nsites",
                 "symmetry", "deprecated", "theoretical", "builder_meta"],
    )
    df = table.drop(["builder_meta", "symmetry", "bulk_modulus", "shear_modulus"]).to_pandas()
    df["license"] = pc.struct_field(table["builder_meta"], "license").to_pandas()
    df["batch_id"] = pc.struct_field(table["builder_meta"], "batch_id").to_pandas()
    df["spacegroup"] = pc.struct_field(table["symmetry"], "number").to_pandas()
    for name in ("bulk_modulus", "shear_modulus"):
        df[name] = [dict(m).get("vrh") if m is not None else None for m in table[name].to_pylist()]
        df[name] = df[name].astype(float)
    df["volume_per_atom"] = df.volume / df.nsites
    return df.drop(columns="volume")


def build_electrodes(summary: pd.DataFrame) -> pd.DataFrame:
    df = pq.read_table(
        RAW / SOURCES["mp_insertion_electrodes"]["path"],
        columns=["battery_formula", "working_ion", "framework_formula", "chemsys",
                 "formula_charge", "formula_discharge", "average_voltage", "capacity_grav",
                 "capacity_vol", "energy_grav", "energy_vol", "max_delta_volume", "num_steps",
                 "max_voltage_step", "fracA_charge", "fracA_discharge", "stability_charge",
                 "stability_discharge", "id_charge", "id_discharge", "material_ids"],
    ).to_pandas()
    df.insert(0, "electrode_id", df.id_charge + "_" + df.id_discharge + "_" + df.working_ion)

    by_id = summary.set_index("material_id")
    restricted = set(summary.material_id[summary.license != "BY-C"])
    df["license"] = ["BY-NC" if restricted & set(ids) else "BY-C" for ids in df.material_ids]
    host = by_id.reindex(df.id_discharge)
    for column in ("density", "volume_per_atom", "spacegroup", "band_gap", "theoretical",
                   "formation_energy_per_atom"):
        df[f"discharge_{column}"] = host[column].to_numpy()

    df["framework_reduced"] = [Composition(f).reduced_formula for f in df.framework_formula]
    df["framework_chemsys"] = ["-".join(sorted(_comp(f))) for f in df.framework_formula]
    df["framework_group"] = connected_groups(
        [[f"f:{f}", *(f"id:{m}" for m in ids)] for f, ids in zip(df.framework_reduced,
                                                                df.material_ids)]
    )
    framework = [_comp(f) for f in df.framework_formula]
    charged = [_comp(f) for f in df.formula_charge]
    discharged = [_comp(f) for f in df.formula_discharge]
    df = df.assign(**_describe(framework))
    df["redox_state_charge"] = [nominal_redox_state(c) for c in charged]
    df["redox_realistic"] = [within_redox_limits(c) for c in charged]
    df["redox_state_discharge"] = [nominal_redox_state(c) for c in discharged]
    for state in ("charge", "discharge"):
        fraction = df[f"fracA_{state}"]
        df[f"ion_ratio_{state}"] = fraction / (1 - fraction)

    df["flag_no_redox_metal"] = df.redox_metals == ""
    df["flag_no_anion"] = [not (set(c) & ANIONS) for c in framework]
    df["flag_unstable"] = df[["stability_charge", "stability_discharge"]].max(axis=1) > MAX_EHULL
    df["flag_volume_change"] = df.max_delta_volume > MAX_DELTA_VOLUME
    df["flag_voltage_window"] = ~df.average_voltage.between(*VOLTAGE_WINDOW)
    flags = [c for c in df if c.startswith("flag_")]
    df["usable"] = ~df[flags].any(axis=1)
    df["source"] = "Materials Project"
    df["source_version"] = MP_VERSION
    return df


def build_materials(summary: pd.DataFrame) -> pd.DataFrame:
    keep = ~summary.deprecated & summary.energy_above_hull.notna()
    df = summary[keep].reset_index(drop=True)
    supported = set(element_table().index)
    comps = [_comp(f) for f in df.formula_pretty]
    ok = np.array([set(c) <= supported for c in comps])
    df, comps = df[ok].reset_index(drop=True), [c for c, k in zip(comps, ok) if k]
    df["formula_reduced"] = [Composition(f).reduced_formula for f in df.formula_pretty]
    df = df.assign(**_describe(comps))
    df["source"] = np.where(df.license == "BY-NC", GNOME, "Materials Project")
    df["source_version"] = MP_VERSION
    return df


def build_candidates(materials: pd.DataFrame, electrodes: pd.DataFrame) -> pd.DataFrame:
    """Li/Na hosts not in any electrode: voltage is unknown, so the model has something to add."""
    in_electrode = {m for ids in electrodes.material_ids for m in ids}
    frames = []
    for ion in V1_IONS:
        comps = [_comp(f) for f in materials.formula_pretty]
        keep = [
            ion in c and bool(set(c) & REDOX_METALS) and bool(set(c) & ANIONS)
            and not (set(c) & (set(WORKING_IONS) - {ion, "Mg", "Ca", "Zn", "Al", "Y"}))
            and mid not in in_electrode and hull <= MAX_EHULL
            for c, mid, hull in zip(comps, materials.material_id, materials.energy_above_hull)
        ]
        df = materials[keep].copy()
        kept = [c for c, k in zip(comps, keep) if k]
        frameworks = [{e: n for e, n in c.items() if e != ion} for c in kept]
        df["working_ion"] = ion
        df["formula_discharge"] = df.formula_pretty
        df["framework_formula"] = [
            Composition(f).get_integer_formula_and_factor()[0] for f in frameworks]
        df["framework_reduced"] = [Composition(f).reduced_formula for f in frameworks]
        df["framework_chemsys"] = ["-".join(sorted(f)) for f in frameworks]
        df["anion_family"] = [anion_family(f) for f in frameworks]
        removed = np.array([removable_ions(c, ion) for c in kept])
        df["ions_total"] = [c[ion] for c in kept]
        df["ions_removable"] = removed
        df["formula_charge"] = [
            _plain_formula({e: n - (r if e == ion else 0) for e, n in c.items()})
            for c, r in zip(kept, removed)]
        df["ion_ratio_charge"] = [
            (c[ion] - r) / sum(f.values()) for c, f, r in zip(kept, frameworks, removed)]
        df["ion_ratio_discharge"] = [c[ion] / sum(f.values()) for c, f in zip(kept, frameworks)]
        df["redox_state_charge"] = [
            nominal_redox_state(c | {ion: c[ion] - r}) for c, r in zip(kept, removed)]
        df["redox_state_discharge"] = [nominal_redox_state(c) for c in kept]
        df["capacity_grav"] = [gravimetric_capacity(c, ion, r) for c, r in zip(kept, removed)]
        df["capacity_vol"] = df.capacity_grav * df.density
        # Hosts whose metals are already at their upper state are anodes or electrolytes.
        frames.append(df[df.ions_removable > 0.05])
    out = pd.concat(frames, ignore_index=True)
    out.insert(0, "candidate_id", out.material_id + "_" + out.working_ion)
    return out


def _read_zipped_json(source: str) -> list[dict]:
    with zipfile.ZipFile(RAW / SOURCES[source]["path"]) as archive:
        return json.loads(archive.read(archive.namelist()[0]))


def build_jarvis() -> pd.DataFrame:
    """2025 release, except energy above hull, which is taken from the 2022 release.

    On materials matched to MP the 2025 Ehull column is off by 1.8 eV/atom on average and the 2022
    column by 0.04. Materials that only exist in the 2025 release therefore have no Ehull.
    """
    records = _read_zipped_json("jarvis_dft_3d")
    hull = {r["jid"]: r["ehull"] for r in _read_zipped_json("jarvis_dft_3d_2022")}
    for r in records:
        r["ehull"] = hull.get(r["jid"])
    fields = {
        "jid": "material_id", "formula": "formula_pretty", "ehull": "energy_above_hull",
        "formation_energy_peratom": "formation_energy_per_atom", "optb88vdw_bandgap": "band_gap",
        "bulk_modulus_kv": "bulk_modulus", "shear_modulus_gv": "shear_modulus",
        "density": "density", "spg_number": "spacegroup", "reference": "reference",
    }
    df = pd.DataFrame([{new: r[old] for old, new in fields.items()}
                       | {"volume_per_atom": abs(np.linalg.det(r["atoms"]["lattice_mat"])) / r["nat"]}
                       for r in records])
    for column in set(fields.values()) - {"material_id", "formula_pretty", "reference"}:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    supported = set(element_table().index)
    comps = [_comp(f) for f in df.formula_pretty]
    ok = np.array([set(c) <= supported for c in comps])
    df, comps = df[ok].reset_index(drop=True), [c for c, k in zip(comps, ok) if k]
    df["formula_reduced"] = [Composition(f).reduced_formula for f in df.formula_pretty]
    df = df.assign(**_describe(comps))
    df["license"], df["source"] = "CC-BY-4.0", "JARVIS-DFT"
    df["source_version"] = SOURCES["jarvis_dft_3d"]["version"]
    return df


def check_contract(tables: dict[str, pd.DataFrame]) -> None:
    """Hard data contract. A violation means the pipeline is wrong, so it stops here."""
    e, m, c = tables["electrodes"], tables["materials"], tables["candidates"]
    j = tables["jarvis"]
    problems = {
        "electrode_id not unique": e.electrode_id.duplicated().any(),
        "candidate_id not unique": c.candidate_id.duplicated().any(),
        "material_id not unique": m.material_id.duplicated().any() or j.material_id.duplicated().any(),
        "negative MP Ehull": (m.energy_above_hull < 0).any()
        or (e[["stability_charge", "stability_discharge"]] < 0).any(axis=None),
        "energy != voltage * capacity": (
            (e.average_voltage * e.capacity_grav - e.energy_grav).abs() > 1e-6).any(),
        "GNoME rows not labelled": any(
            ((t.license == "BY-NC") != (t.source == GNOME)).any() for t in (m, c)),
        "unknown licence": not (set(m.license) | set(e.license) | set(c.license)) <= {"BY-C", "BY-NC"},
        "voltage outside window in usable": not e[e.usable].average_voltage.between(
            *VOLTAGE_WINDOW).all(),
        "non-positive capacity": (e.capacity_grav <= 0).any() or (c.capacity_grav <= 0).any(),
        "framework spans groups": (
            e.groupby("framework_reduced").framework_group.nunique() > 1).any(),
        "candidate already an electrode": bool(
            set(c.material_id) & {i for ids in e.material_ids for i in ids}),
        "JARVIS Ehull corrupt (GaAs, AlSb must be near the hull)": (
            j.set_index("material_id").energy_above_hull[["JVASP-1174", "JVASP-1408"]] > 0.05).any(),
        "missing provenance": any(
            t[["source", "source_version"]].isna().any(axis=None) for t in tables.values()),
    }
    failed = [name for name, bad in problems.items() if bad]
    if failed:
        raise AssertionError(f"data contract violated: {failed}")


def quality_report(tables: dict[str, pd.DataFrame], summary: pd.DataFrame) -> dict:
    e = tables["electrodes"]
    v1 = e[e.working_ion.isin(V1_IONS)]
    flags = [c for c in e if c.startswith("flag_")]
    others = [f for f in flags if f != "flag_voltage_window"]
    return {
        "mp_version": MP_VERSION,
        "rows": {k: len(v) for k, v in tables.items()},
        "mp_summary_rows_by_license": summary.license.value_counts().to_dict(),
        "electrodes_by_ion": e.working_ion.value_counts().to_dict(),
        "usable_by_ion": e[e.usable].working_ion.value_counts().to_dict(),
        "v1_flag_counts": {f: int(v1[f].sum()) for f in flags},
        "v1_removed_only_by_voltage_window": int((v1.flag_voltage_window & ~v1[others].any(axis=1)).sum()),
        "v1_usable_framework_groups": int(v1[v1.usable].framework_group.nunique()),
        "v1_usable_by_family": v1[v1.usable].anion_family.value_counts().to_dict(),
        "candidates_by_ion": tables["candidates"].working_ion.value_counts().to_dict(),
        "candidates_by_license": tables["candidates"].license.value_counts().to_dict(),
        "jarvis_negative_ehull": int((tables["jarvis"].energy_above_hull < 0).sum()),
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    summary = load_summary()
    electrodes = build_electrodes(summary)
    materials = build_materials(summary)
    tables = {
        "electrodes": electrodes,
        "materials": materials,
        "candidates": build_candidates(materials, electrodes),
        "jarvis": build_jarvis(),
    }
    check_contract(tables)
    db = OUT / "cathodescreen.duckdb"
    with duckdb.connect(str(db)) as con:
        for name, df in tables.items():
            path = OUT / f"{name}.parquet"
            df.to_parquet(path, index=False)
            con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM read_parquet(?)",
                        [str(path)])
    report = quality_report(tables, summary)
    (OUT / "quality_report.json").write_text(json.dumps(report, indent=2), "utf8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
