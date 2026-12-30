"""Stage 3 data: periodic crystal graphs of discharged phases, stored as flat arrays.

Usage: python -m cathodescreen.graphs
"""

from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq
from pymatgen.core import Composition, Lattice, Structure

from .chem import WORKING_IONS
from .clean import OUT
from .evaluate import load_usable
from .ingest import RAW, ROOT, SOURCES

INTERIM = ROOT / "data" / "interim"
CUTOFF, MAX_NEIGHBORS = 6.0, 12
MAX_PRETRAIN_SITES = 60


def host_formula(formula: str) -> str:
    """Reduced formula with every working ion stripped, so any (de)intercalated form matches."""
    rest = {str(e): n for e, n in Composition(formula).items() if str(e) not in WORKING_IONS}
    return Composition(rest).reduced_formula if rest else ""


def _graph(item: tuple) -> tuple:
    key, matrix, numbers, frac = item
    s = Structure(Lattice(matrix), numbers, frac)
    i, j, _, d = s.get_neighbor_list(CUTOFF)
    order = np.lexsort((d, i))
    i, j, d = i[order], j[order], d[order]
    rank = np.arange(len(i)) - np.searchsorted(i, i)
    keep = rank < MAX_NEIGHBORS
    return (key, np.asarray(numbers, np.uint8), i[keep].astype(np.int16), j[keep].astype(np.int16),
            d[keep].astype(np.float32))


def _structures(ids: set[str], ions: dict[str, set[str]]):
    from pymatgen.core import Element

    wanted = pd.Index(sorted(ids))
    f = pq.ParquetFile(RAW / SOURCES["mp_summary"]["path"])
    for batch in f.iter_batches(4000, columns=["material_id", "structure"]):
        batch = batch.filter(pc.is_in(batch["material_id"], value_set=pa_array(wanted)))
        for key, s in zip(batch["material_id"].to_pylist(), batch["structure"].to_pylist()):
            sites = s["sites"]
            if any(len(site["species"]) != 1 for site in sites):
                continue
            matrix = s["lattice"]["matrix"]
            numbers = [Element(site["species"][0]["element"]).Z for site in sites]
            frac = [site["abc"] for site in sites]
            yield key, matrix, numbers, frac
            for ion in ions.get(key, ()):
                kept = [k for k, z in enumerate(numbers) if z != Element(ion).Z]
                yield (empty_key(key, ion), matrix, [numbers[k] for k in kept],
                       [frac[k] for k in kept])


def pa_array(index: pd.Index):
    import pyarrow as pa

    return pa.array(index.to_list(), pa.string())


def select_pretraining(electrodes: pd.DataFrame, materials: pd.DataFrame) -> pd.DataFrame:
    """Materials for energy pretraining that share no host with ANY electrode.

    The voltage is a difference of energies, so letting a test host's energies into pretraining
    would leak the answer. Excluding every electrode host makes one pretraining run valid for all
    folds.
    """
    banned_ids = {m for ids in electrodes.material_ids for m in ids}
    banned_hosts = {host_formula(f) for f in electrodes.framework_formula}
    m = materials[(materials.nsites <= MAX_PRETRAIN_SITES)
                  & materials.formation_energy_per_atom.between(-6, 3)
                  & (materials.energy_above_hull <= 1.0)
                  & ~materials.material_id.isin(banned_ids)]
    return m[~m.formula_reduced.map(host_formula).isin(banned_hosts)]


def empty_key(material_id: str, ion: str) -> str:
    """Key of the graph of a material with every working ion removed and nothing relaxed."""
    return f"{material_id}|-{ion}"


def main() -> int:
    start = time.time()
    electrodes = pd.read_parquet(OUT / "electrodes.parquet")
    materials = pd.read_parquet(OUT / "materials.parquet")
    usable = load_usable()
    pretrain = select_pretraining(electrodes, materials)
    candidates = pd.read_parquet(OUT / "candidates.parquet")
    ids = set(usable.id_discharge) | set(pretrain.material_id) | set(candidates.material_id)
    ions: dict[str, set[str]] = {}
    for key, ion in [*zip(usable.id_discharge, usable.working_ion),
                     *zip(candidates.material_id, candidates.working_ion)]:
        ions.setdefault(key, set()).add(ion)
    print(f"{len(pretrain)} pretraining, {len(ids)} structures in total", flush=True)
    keys, z, src, dst, dist, n_atoms, n_edges = [], [], [], [], [], [], []
    with ProcessPoolExecutor(8) as pool:
        for key, numbers, i, j, d in pool.map(_graph, _structures(ids, ions), chunksize=200):
            keys.append(key)
            z.append(numbers)
            src.append(i)
            dst.append(j)
            dist.append(d)
            n_atoms.append(len(numbers))
            n_edges.append(len(i))
    INTERIM.mkdir(parents=True, exist_ok=True)
    np.savez(INTERIM / "graphs.npz", keys=np.array(keys), z=np.concatenate(z),
             src=np.concatenate(src), dst=np.concatenate(dst), dist=np.concatenate(dist),
             n_atoms=np.array(n_atoms), n_edges=np.array(n_edges),
             pretrain=pretrain.material_id.to_numpy(str),
             pretrain_y=pretrain.formation_energy_per_atom.to_numpy(np.float32),
             pretrain_gnome=(pretrain.license == "BY-NC").to_numpy())
    missing = ids - set(keys)
    print(f"{len(keys)} graphs, {sum(n_edges) / 1e6:.1f}M edges, {len(missing)} missing, "
          f"{time.time() - start:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
