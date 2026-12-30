"""Second opinion without DFT: relax each host with and without its ions using atomistic potentials.

MACE-MPA-0 and CHGNet are general potentials trained on DFT forces and energies. They give a voltage
and, unlike the screening model, a volume change. Both were trained on public DFT data that includes
many of the structures used here, so agreement is a consistency check, not independent proof.

A sample of electrodes with known DFT voltage goes through the same procedure to measure the error.

`agreed()` keeps the materials where the screening model and both potentials tell the same story.
`profile` then removes their ions in quarters with MACE. An average voltage hides a last step that is
too high for the electrolyte, so this gives the capacity that can be reached below a cut-off.

Usage: python -m cathodescreen.atomistic [mace|chgnet|profile|steps]   (default: all, in order)

`steps` repeats `profile` on electrodes with known DFT steps, to measure its error. Everything
resumes where it stopped, one line per material. `profile` needs the first two.
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from itertools import pairwise

import numpy as np
import pandas as pd

from .chem import WORKING_IONS
from .clean import GNOME, OUT, V1_IONS
from .graphs import INTERIM, _structures
from .ingest import RAW, SOURCES, download
from .screen import Query, load_table, screen

POTENTIAL = {  # MACE-MPA-0, MIT licence. CHGNet ships its own weights
    "url": "https://github.com/ACEsuit/mace-foundations/releases/download/mace_mpa_0/"
           "mace-mpa-0-medium.model",
    "path": "potentials/mace-mpa-0-medium.model", "size": 79462305, "version": "mace_mpa_0"}
POTENTIAL_SHA256 = "75428afe3a1d7d8062e19bcaabd5c433623cabf308242ec9fb493e38604fb638"

# Cobalt is left out for supply reasons, the rest for toxicity, radioactivity or price.
AVOID = (
    "Co", "Be", "As", "Tl", "Cd", "Hg", "Pb", "Th", "U", "Pd", "Pt", "Ru", "Rh", "Ir", "Os", "Re",
    "Ag", "Au", "Sc", "Ta", "Cs", "Rb", "Te", "Tc")
LIMITS = {  # per ion: voltage window an ordinary liquid electrolyte can take, minimum capacity
    "Li": {"voltage_min": 3.0, "voltage_max": 4.6, "capacity_min": 120},
    "Na": {"voltage_min": 2.6, "voltage_max": 4.4, "capacity_min": 100},
}
POOL, BENCHMARK, STEP_BENCHMARK, MAX_SITES = 45, 60, 20, 80
CONFIGURATIONS = 12
FMAX, MAX_STEPS = 0.05, 250
MAX_GAP, MAX_VOLUME = 0.3, 0.12  # V between methods, relative volume change
CUTOFF = {"Li": 4.5, "Na": 4.3}  # highest charging voltage assumed for the usable capacity
STEPS = ("mace", "chgnet", "profile", "steps")
FRACTIONS = (0.25, 0.5, 0.75, 1.0)


def shortlist_pool(table: pd.DataFrame, ion: str) -> pd.DataFrame:
    """Best polymorph per formula under the shortlist rules, by energy density."""
    hits = screen(table, Query(
        working_ions=[ion], exclude=list(AVOID), ehull_max=0.05, allow_ood=False,
        uncertainty_max=0.9, objectives=("energy_grav", "ehull"), **LIMITS[ion]))
    # GNoME stability is not comparable, so those rows do not displace a known polymorph.
    hits = hits.assign(gnome=hits.source == GNOME).sort_values(["gnome", "ehull"])
    return hits.drop_duplicates("formula").sort_values("energy_grav", ascending=False).head(POOL)


def tasks() -> pd.DataFrame:
    table = load_table()
    pool = pd.concat([shortlist_pool(table, ion).assign(role="pool") for ion in V1_IONS])
    electrodes = pd.read_parquet(OUT / "electrodes.parquet").set_index("electrode_id")
    candidates = pd.read_parquet(OUT / "candidates.parquet").set_index("candidate_id")
    known = table[(table.origin == "dft_electrode") & table.redox_realistic.astype(bool)
                  & (table.ehull <= 0.1) & (table.ehull_charge <= 0.15)]
    known = known[~known.id.isin(pool.id)]
    bench = pd.concat([known[known.working_ion == ion].sample(BENCHMARK, random_state=0)
                       for ion in V1_IONS]).assign(role="benchmark")
    out = pd.concat([pool, bench], ignore_index=True)
    ratios = ["ion_ratio_charge", "ion_ratio_discharge"]
    both = pd.concat([electrodes[ratios], candidates[ratios]])
    out[ratios] = both.loc[out.id].to_numpy()
    return out


def results() -> pd.DataFrame:
    """Screening table joined with both atomistic runs. Materials without a result keep NaN."""
    table = load_table().set_index("id")
    for name in ("mace", "chgnet"):
        rows = pd.read_json(INTERIM / f"atomistic_{name}.jsonl", lines=True).set_index("id")
        columns = ["voltage", "volume_change", "converged"]
        table = table.join(rows[columns].add_prefix(f"{name}_"), how="inner")
        table["role"] = rows.role
    return table


def agreed(table: pd.DataFrame) -> pd.Series:
    """True where both relaxations converged and voltage and volume change pass the limits."""
    limits = table.working_ion.map(LIMITS)
    return (
        ((table.mace_voltage - table.voltage).abs() <= MAX_GAP)
        & ((table.mace_voltage - table.chgnet_voltage).abs() <= MAX_GAP)
        & (table.mace_volume_change.abs() <= MAX_VOLUME)
        & (table.chgnet_volume_change.abs() <= MAX_VOLUME)
        & (table.mace_converged == 1) & (table.chgnet_converged == 1)
        & (table.mace_voltage >= limits.map(lambda x: x["voltage_min"]))
        & (table.mace_voltage <= limits.map(lambda x: x["voltage_max"])))


def voltage_steps(removed: list[float], energies: list[float], metal: float,
                  z: int = 1) -> list[tuple[float, float]]:
    """Plateaus as (ions removed at the end, voltage), from the lower convex hull of the energies.

    `removed` counts ions taken out, starting at 0. Arrangements above the hull split into their
    neighbours, so they do not show up as a step.
    """
    hull: list[tuple[float, float]] = []
    for x, y in sorted(zip(removed, energies, strict=True)):
        while len(hull) > 1:
            (x1, y1), (x2, y2) = hull[-2:]
            if (y2 - y1) * (x - x1) < (y - y1) * (x2 - x1):
                break
            hull.pop()
        hull.append((x, y))
    return [(x2, ((y2 - y1) / (x2 - x1) + metal) / z)
            for (x1, y1), (x2, y2) in pairwise(hull)]


def _calculator(name: str):
    if name == "mace":
        from mace.calculators import MACECalculator

        path = RAW / POTENTIAL["path"]
        if download("mace-mpa-0", POTENTIAL)["sha256"] != POTENTIAL_SHA256:  # the file is unpickled, so check first
            raise RuntimeError(f"{path}: sha256 mismatch")
        return MACECalculator(str(path), device="cuda", default_dtype="float32")
    from chgnet.model.dynamics import CHGNetCalculator

    return CHGNetCalculator(use_device="cuda")


def _relax(atoms, calculator) -> tuple[float, float, bool]:
    from ase.filters import FrechetCellFilter
    from ase.optimize import FIRE

    atoms.calc = calculator
    done = FIRE(FrechetCellFilter(atoms), logfile=None).run(fmax=FMAX, steps=MAX_STEPS)
    return float(atoms.get_potential_energy()), float(atoms.get_volume()), bool(done)


def _remove_ions(atoms, ion: str, n_remove: int, calculator):
    """Take out ions. For a partial removal, keep the best of a few unrelaxed arrangements."""
    sites = [a.index for a in atoms if a.symbol == ion]
    rng, seen, best = np.random.default_rng(0), set(), None
    tries = 1 if n_remove == len(sites) else CONFIGURATIONS
    for _ in range(tries):
        chosen = tuple(sorted(rng.choice(sites, n_remove, replace=False)))
        if chosen in seen:
            continue
        seen.add(chosen)
        trial = atoms.copy()
        del trial[list(chosen)]
        if tries == 1:
            return trial
        trial.calc = calculator
        energy = trial.get_potential_energy()
        if best is None or energy < best[0]:
            best = (energy, trial)
    return best[1]


def _metal_energies(calculator) -> dict[str, float]:
    from ase.build import bulk

    out = {}
    for ion in V1_IONS:
        cell = bulk(ion, "bcc", a={"Li": 3.44, "Na": 4.19}[ion], cubic=True)
        out[ion] = _relax(cell, calculator)[0] / len(cell)
    return out


def dft_steps() -> pd.DataFrame:
    """Electrodes whose DFT voltage has several steps, as [share of ions removed, voltage]."""
    raw = pd.read_parquet(RAW / SOURCES["mp_insertion_electrodes"]["path"],
                          columns=["id_charge", "id_discharge", "working_ion", "adj_pairs"],
                          filters=[("num_steps", ">", 1)])
    raw["id"] = raw.id_charge + "_" + raw.id_discharge + "_" + raw.working_ion

    def steps(pairs) -> list[list[float]]:
        ratio = [(p["fracA_charge"] / (1 - p["fracA_charge"]),
                  p["fracA_discharge"] / (1 - p["fracA_discharge"]), p["average_voltage"])
                 for p in pairs]
        low, high = min(x[0] for x in ratio), max(x[1] for x in ratio)
        return sorted([(high - x[0]) / (high - low), float(x[2])] for x in ratio)

    return raw.set_index("id").adj_pairs.map(steps).rename("dft_steps").to_frame()


def profile_tasks(kind: str) -> pd.DataFrame:
    """`pool`: materials that passed every check. `benchmark`: electrodes with known DFT steps."""
    if kind == "pool":
        table = results()
        ids = table.index[agreed(table) & (table.role == "pool")]
        return tasks().set_index("id").loc[ids].reset_index()
    table = load_table()
    known = table[table.redox_realistic.astype(bool) & (table.ehull <= 0.1)
                  & (table.ehull_charge <= 0.15) & table.id.isin(dft_steps().index)]
    out = pd.concat([known[known.working_ion == ion].sample(frac=1, random_state=0).head(STEP_BENCHMARK)
                     for ion in V1_IONS])
    electrodes = pd.read_parquet(OUT / "electrodes.parquet").set_index("electrode_id")
    ratios = ["ion_ratio_charge", "ion_ratio_discharge"]
    out[ratios] = electrodes.loc[out.id, ratios].to_numpy()
    return out


def profile(kind: str = "pool") -> None:
    from ase import Atoms

    warnings.filterwarnings("ignore")
    log = INTERIM / f"atomistic_profile{'' if kind == 'pool' else '_benchmark'}.jsonl"
    done = {json.loads(line)["id"] for line in log.open(encoding="utf8")} if log.exists() else set()
    work = profile_tasks(kind)
    work = work[~work.id.isin(done)]
    structures = {k: rest for k, *rest in _structures(set(work.material_id), {})}
    calculator = _calculator("mace")
    metal = _metal_energies(calculator)
    print(f"{len(work)} to do", flush=True)
    with log.open("a", encoding="utf8") as out:
        for k, row in enumerate(work.itertuples()):
            start, ion = time.time(), row.working_ion
            matrix, numbers, frac = structures[row.material_id]
            if len(numbers) > MAX_SITES:
                print(f"{k + 1}/{len(work)} {row.formula} skipped, {len(numbers)} atoms", flush=True)
                continue
            full = Atoms(numbers=numbers, scaled_positions=frac, cell=matrix, pbc=True)
            taken = 1 - row.ion_ratio_charge / row.ion_ratio_discharge
            while full.get_chemical_symbols().count(ion) * taken < 3.5:  # too few for quarters
                repeat = [1, 1, 1]
                repeat[int(np.argmin(full.cell.lengths()))] = 2
                full = full.repeat(repeat)
            n = round(full.get_chemical_symbols().count(ion) * taken)
            counts, energies, volumes = [0], [], []
            energy, volume, ok = _relax(full, calculator)
            energies.append(energy)
            volumes.append(volume)
            for count in sorted({max(1, round(f * n)) for f in FRACTIONS}):
                part = _remove_ions(full, ion, count, calculator)
                energy, volume, converged = _relax(part, calculator)
                counts.append(count)
                energies.append(energy)
                volumes.append(volume)
                ok &= converged
            steps = voltage_steps(counts, energies, metal[ion], WORKING_IONS[ion][0])
            record = {"id": row.id, "steps": [[x / n, v] for x, v in steps], "converged": ok,
                      "volumes": [v / volumes[0] - 1 for v in volumes], "sites": len(full)}
            out.write(json.dumps(record) + "\n")
            out.flush()
            text = ", ".join(f"{x / n:.0%} {v:.2f} V" for x, v in steps)
            print(f"{k + 1}/{len(work)} {row.formula} {text} {time.time() - start:.0f}s", flush=True)


def run(name: str) -> None:
    from ase import Atoms

    warnings.filterwarnings("ignore")
    log = INTERIM / f"atomistic_{name}.jsonl"
    done = {json.loads(line)["id"] for line in log.open(encoding="utf8")} if log.exists() else set()
    work = tasks()
    work = work[~work.id.isin(done)]
    structures = {k: rest for k, *rest in _structures(set(work.material_id), {})}
    calculator = _calculator(name)
    metal = _metal_energies(calculator)
    print(f"{name}: {len(work)} to do, metal energies {metal}", flush=True)
    with log.open("a", encoding="utf8") as out:
        for k, row in enumerate(work.itertuples()):
            start = time.time()
            record = {"id": row.id, "role": row.role}
            matrix, numbers, frac = structures.get(row.material_id, (None, [], None))
            if 0 < len(numbers) <= MAX_SITES:
                full = Atoms(numbers=numbers, scaled_positions=frac, cell=matrix, pbc=True)
                n_ion = full.get_chemical_symbols().count(row.working_ion)
                n = max(1, round(n_ion * (1 - row.ion_ratio_charge / row.ion_ratio_discharge)))
                e_full, v_full, ok_full = _relax(full, calculator)
                empty = _remove_ions(full, row.working_ion, n, calculator)
                e_empty, v_empty, ok_empty = _relax(empty, calculator)
                z = WORKING_IONS[row.working_ion][0]
                record |= {
                    "voltage": (e_empty + n * metal[row.working_ion] - e_full) / (n * z),
                    "volume_change": v_empty / v_full - 1, "converged": ok_full and ok_empty,
                    "fraction_removed": n / n_ion, "sites": len(numbers)}
            out.write(json.dumps(record) + "\n")
            out.flush()
            print(f"{k + 1}/{len(work)} {row.role} {row.formula} ref {row.voltage:.2f} "
                  f"{record.get('voltage', float('nan')):.2f} V "
                  f"dV {record.get('volume_change', float('nan')):+.1%} "
                  f"{time.time() - start:.0f}s", flush=True)


def main(argv: list[str] | None = None) -> int:
    for step in (sys.argv[1:] if argv is None else argv) or STEPS:
        if step in ("profile", "steps"):
            profile("pool" if step == "profile" else "benchmark")
        else:
            run(step)
    return 0


if __name__ == "__main__":
    sys.exit(main())
