"""Stage 3: crystal graph network versus the LightGBM baseline on identical framework folds.

The network (CGCNN-style gated convolutions) is pretrained on formation energies of materials that
share no host with any electrode, then fine-tuned on voltage inside each training fold. It sees the
same scalar descriptors as the `physics` baseline, so the comparison isolates what the graph adds.

Usage: python -m cathodescreen.gnn [pretrain|physics|cv|cv:SPLIT:SEED|final|score|finetune|all]
"""

from __future__ import annotations

import hashlib
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from .chem import element_table
from .clean import OUT, V1_IONS
from .evaluate import SPLITS, load_usable
from .features import PHYSICS, voltage_features
from .graphs import CUTOFF, INTERIM, empty_key
from .splits import grouped_folds
from .uncertainty import ARTIFACTS

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SCALARS = ["ion_charge", "ion_radius", "ion_potential", "ion_ratio_charge", "ion_ratio_discharge",
           "ion_ratio_change", "redox_state_charge", "redox_state_discharge", "redox_state_change",
           "host_density", "host_volume_per_atom", "host_formation_energy_per_atom",
           "host_energy_above_hull", "host_band_gap", "empty_host_energy", "voltage_from_energies"]
WIDTH, LAYERS, RBF = 192, 4, 48
CHECKPOINT = ARTIFACTS / "gnn_pretrained.pt"
# Design choices are made on the first setting. The second reshuffles the frameworks and only
# confirms them; the third holds out whole chemical systems.
SETTINGS = (("framework", 0), ("framework", 1), ("chemsys", 0))


def oof_path(split: str, fold_seed: int):
    return INTERIM / f"gnn_oof_{split}_{fold_seed}.npz"


class Graphs:
    """All graphs on the device as flat tensors; a batch is gathered by index, without a loader."""

    def __init__(self):
        raw = np.load(INTERIM / "graphs.npz")
        self.index = {k: n for n, k in enumerate(raw["keys"])}
        self.pretrain, self.pretrain_y = raw["pretrain"], raw["pretrain_y"]
        self.pretrain_gnome = raw["pretrain_gnome"]
        self.n_atoms = torch.tensor(raw["n_atoms"], device=DEVICE, dtype=torch.long)
        self.n_edges = torch.tensor(raw["n_edges"], device=DEVICE, dtype=torch.long)
        self.atom_start = self.n_atoms.cumsum(0) - self.n_atoms
        self.edge_start = self.n_edges.cumsum(0) - self.n_edges
        self.z = torch.tensor(raw["z"], device=DEVICE)
        self.src = torch.tensor(raw["src"], device=DEVICE)
        self.dst = torch.tensor(raw["dst"], device=DEVICE)
        self.dist = torch.tensor(raw["dist"], device=DEVICE)

    def batch(self, rows: torch.Tensor):
        na, ne = self.n_atoms[rows], self.n_edges[rows]
        graph = torch.repeat_interleave(torch.arange(len(rows), device=DEVICE), na)
        offset = na.cumsum(0) - na
        atoms = torch.arange(int(na.sum()), device=DEVICE) + (self.atom_start[rows] - offset)[graph]
        edge_graph = torch.repeat_interleave(torch.arange(len(rows), device=DEVICE), ne)
        edges = (torch.arange(int(ne.sum()), device=DEVICE)
                 + (self.edge_start[rows] - (ne.cumsum(0) - ne))[edge_graph])
        shift = offset[edge_graph]
        return (self.z[atoms].long(), graph, self.src[edges].long() + shift,
                self.dst[edges].long() + shift, self.dist[edges], len(rows))


def segment_sum(x: torch.Tensor, index: torch.Tensor, n: int) -> torch.Tensor:
    return torch.zeros(n, x.shape[1], device=x.device, dtype=x.dtype).index_add_(0, index, x)


class Conv(nn.Module):
    def __init__(self):
        super().__init__()
        self.message = nn.Linear(2 * WIDTH + RBF, 2 * WIDTH)
        self.norm = nn.LayerNorm(WIDTH)
        self.update = nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.SiLU(), nn.Linear(WIDTH, WIDTH))

    def forward(self, h, src, dst, rbf):
        gate, value = self.message(torch.cat([h[src], h[dst], rbf], 1)).chunk(2, 1)
        m = segment_sum(torch.sigmoid(gate) * nn.functional.silu(value), src, len(h)) / 12**0.5
        return h + self.update(self.norm(h + m))


class CrystalNet(nn.Module):
    def __init__(self):
        super().__init__()
        table = element_table()
        props = torch.zeros(len(table) + 1, table.shape[1])
        props[1:] = torch.tensor(((table - table.mean()) / table.std()).to_numpy(np.float32))
        self.register_buffer("props", props)
        self.register_buffer("centers", torch.linspace(0.8, CUTOFF, RBF))
        self.embed = nn.Embedding(len(table) + 1, WIDTH)
        self.project = nn.Linear(table.shape[1], WIDTH)
        self.convs = nn.ModuleList(Conv() for _ in range(LAYERS))
        self.energy = nn.Sequential(nn.Linear(WIDTH + 1, WIDTH), nn.SiLU(), nn.Linear(WIDTH, 1))
        self.voltage = nn.Sequential(
            nn.Linear(2 * WIDTH + len(SCALARS), WIDTH), nn.SiLU(), nn.Dropout(0.2),
            nn.Linear(WIDTH, WIDTH), nn.SiLU(), nn.Linear(WIDTH, 1))

    def atoms(self, z, src, dst, dist):
        width = CUTOFF / RBF
        rbf = torch.exp(-(((dist[:, None] - self.centers) / width) ** 2))
        h = self.embed(z) + self.project(self.props[z])
        for conv in self.convs:
            h = conv(h, src, dst, rbf)
        return h

    @staticmethod
    def pool(h, graph, n, weight=None):
        weight = torch.ones(len(h), 1, device=h.device) if weight is None else weight
        return segment_sum(h * weight, graph, n) / segment_sum(weight, graph, n).clamp(min=1)

    def formation_energy(self, batch, gnome):
        """`gnome` flags the r2SCAN functional, so both energy scales can be learned together."""
        z, graph, src, dst, dist, n = batch
        host = self.pool(self.atoms(z, src, dst, dist), graph, n)
        return self.energy(torch.cat([host, gnome[:, None]], 1)).squeeze(1)

    def forward(self, batch, scalars, ion_z):
        z, graph, src, dst, dist, n = batch
        h = self.atoms(z, src, dst, dist)
        host = self.pool(h, graph, n)
        ion = self.pool(h, graph, n, (z == ion_z[graph]).float()[:, None])
        return self.voltage(torch.cat([host, ion, scalars], 1)).squeeze(1)


def pretrain(graphs: Graphs, epochs: int = 24, size: int = 256) -> None:
    torch.manual_seed(0)
    rows = torch.tensor([graphs.index[k] for k in graphs.pretrain if k in graphs.index],
                        device=DEVICE)
    y = torch.tensor([v for k, v in zip(graphs.pretrain, graphs.pretrain_y) if k in graphs.index],
                     device=DEVICE)
    gnome = torch.tensor([float(v) for k, v in zip(graphs.pretrain, graphs.pretrain_gnome)
                          if k in graphs.index], device=DEVICE)
    mean, std = y.mean(), y.std()
    order = torch.randperm(len(rows), device=DEVICE)
    val, train = order[:4000], order[4000:]
    model = CrystalNet().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=1e-2)
    steps = epochs * (len(train) // size)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps, pct_start=0.1)
    # Saved after every epoch, so an interrupted run continues where it stopped.
    resume, run_id, first = INTERIM / "pretrain_resume.pt", [len(rows), epochs, size, WIDTH], 0
    if resume.exists():
        saved = torch.load(resume, map_location=DEVICE, weights_only=True)
        if saved["run_id"] == run_id:
            model.load_state_dict(saved["model"])
            opt.load_state_dict(saved["opt"])
            schedule.load_state_dict(saved["schedule"])
            first = saved["epoch"]
            print(f"resuming after epoch {first}", flush=True)
    for epoch in range(first, epochs):
        torch.manual_seed(epoch)
        start, model = time.time(), model.train()
        perm = train[torch.randperm(len(train), device=DEVICE)]
        for k in range(len(train) // size):
            idx = perm[k * size:(k + 1) * size]
            with torch.autocast(DEVICE, torch.bfloat16):
                loss = nn.functional.smooth_l1_loss(
                    model.formation_energy(graphs.batch(rows[idx]), gnome[idx]).float(), (y[idx] - mean) / std, beta=0.1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            schedule.step()
        model.eval()
        with torch.no_grad():
            p = torch.cat([model.formation_energy(graphs.batch(rows[i]), gnome[i])
                           for i in val.split(512)])
        error, g = (p * std + mean - y[val]).abs(), gnome[val] > 0
        print(f"pretrain {epoch + 1}/{epochs} val MAE {float(error.mean()):.4f} eV/atom "
              f"(MP {float(error[~g].mean()):.4f}, GNoME {float(error[g].mean()):.4f}) "
              f"{time.time() - start:.0f}s", flush=True)
        torch.save({"run_id": run_id, "epoch": epoch + 1, "model": model.state_dict(),
                    "opt": opt.state_dict(), "schedule": schedule.state_dict()},
                   resume.with_suffix(".tmp"))
        resume.with_suffix(".tmp").replace(resume)
    ARTIFACTS.mkdir(exist_ok=True)
    torch.save({"state": model.state_dict(), "target": (float(mean), float(std))}, CHECKPOINT)
    resume.unlink(missing_ok=True)


@torch.no_grad()
def physics(graphs: Graphs) -> None:
    """Energy of every host with its working ions pulled out, by the pretrained network.

    Together with the known DFT energy of the discharged phase this gives a voltage from
    thermodynamics. The network never saw a host of any electrode, so nothing leaks.
    """
    saved = torch.load(CHECKPOINT, map_location=DEVICE, weights_only=True)
    model = CrystalNet().to(DEVICE).eval()
    model.load_state_dict(saved["state"])
    mean, std = saved["target"]
    e, c = load_usable(), pd.read_parquet(OUT / "candidates.parquet")
    pairs = pd.concat([
        e[["id_discharge", "working_ion", "license"]].set_axis(["material_id", "working_ion", "license"], axis=1),
        c[["material_id", "working_ion", "license"]]]).drop_duplicates(["material_id", "working_ion"])
    keys = [empty_key(m, i) for m, i in zip(pairs.material_id, pairs.working_ion)]
    pairs = pairs[[k in graphs.index for k in keys]].reset_index(drop=True)
    rows = torch.tensor([graphs.index[k] for k in keys if k in graphs.index], device=DEVICE)
    gnome = torch.tensor((pairs.license == "BY-NC").to_numpy(np.float32), device=DEVICE)
    out = torch.cat([model.formation_energy(graphs.batch(rows[i]), gnome[i])
                     for i in torch.arange(len(rows), device=DEVICE).split(512)])
    pairs["empty_host_energy"] = (out * std + mean).cpu().numpy()
    pairs.drop(columns="license").to_parquet(PHYSICS, index=False)
    print(f"empty-host energies for {len(pairs)} materials")


def fine_tune(graphs, rows, scalars, ion_z, y, train, seed, use_pretrained=True, epochs=60,
              size=64) -> CrystalNet:
    """Fixed schedule, final weights: no test-fold early stopping anywhere."""
    torch.manual_seed(seed)
    model = CrystalNet().to(DEVICE)
    if use_pretrained:
        model.load_state_dict(torch.load(CHECKPOINT, map_location=DEVICE, weights_only=True)["state"])
        model.voltage.apply(lambda m: m.reset_parameters() if isinstance(m, nn.Linear) else None)
    head = list(model.voltage.parameters())
    ids = {id(p) for p in head}
    body = [p for p in model.parameters() if id(p) not in ids]
    rates = [4e-4 if use_pretrained else 1e-3, 1.5e-3]
    opt = torch.optim.AdamW([{"params": body}, {"params": head}], weight_decay=5e-2)
    steps = epochs * (len(train) // size)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, rates, total_steps=steps, pct_start=0.1)
    mean, std = y[train].mean(), y[train].std()
    model.train()
    for _ in range(epochs):
        perm = train[torch.randperm(len(train), device=DEVICE)]
        for k in range(len(train) // size):
            i = perm[k * size:(k + 1) * size]
            with torch.autocast(DEVICE, torch.bfloat16):
                p = model(graphs.batch(rows[i]), scalars[i], ion_z[i]).float()
            loss = nn.functional.smooth_l1_loss(p, (y[i] - mean) / std, beta=0.3)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            schedule.step()
    model.eval()
    model.target = (float(mean), float(std))
    return model


@torch.no_grad()
def predict(model, graphs, rows, scalars, ion_z) -> np.ndarray:
    # Full precision: under bfloat16 a prediction moves by ~0.01 V with the make-up of its batch.
    mean, std = model.target
    out = [model(graphs.batch(rows[i]), scalars[i], ion_z[i])
           for i in torch.arange(len(rows), device=DEVICE).split(512)]
    return (torch.cat(out) * std + mean).cpu().numpy()


def _inputs(graphs: Graphs, df: pd.DataFrame, x: pd.DataFrame, stats=None):
    s = x[SCALARS]
    stats = stats or (s.median(), s.std())
    s = ((s.fillna(stats[0]) - stats[0]) / stats[1]).clip(-6, 6)
    table = list(element_table().index)
    z = [table.index(ion) + 1 for ion in df.working_ion]
    return (torch.tensor([graphs.index[k] for k in df.id_discharge], device=DEVICE),
            torch.tensor(s.to_numpy(np.float32), device=DEVICE), torch.tensor(z, device=DEVICE))


def cross_validate(graphs: Graphs, split: str, fold_seed: int, seeds: int = 3,
                   ablation: bool = False) -> None:
    full = load_usable()
    x_full = voltage_features(full, "physics")
    present = full.id_discharge.isin(graphs.index).to_numpy()
    y_np = full.average_voltage.to_numpy(np.float32)
    v1 = full.working_ion.isin(V1_IONS).to_numpy()
    out = {"gnn": np.full((len(full), seeds), np.nan)}
    if ablation:
        out["gnn_scratch"] = np.full((len(full), 1), np.nan)
    runs = [("gnn", s, True) for s in range(seeds)] + [("gnn_scratch", 0, False)] * ablation
    y = torch.tensor(y_np[present], device=DEVICE)
    position = np.full(len(full), -1)
    position[np.flatnonzero(present)] = np.arange(present.sum())
    timing = []
    # Finished models are kept per pretrained checkpoint and data table, so a rerun only fills gaps.
    digest = hashlib.sha256(CHECKPOINT.read_bytes() + PHYSICS.read_bytes()
                            + "".join(full.electrode_id).encode()).hexdigest()[:12]
    cache = INTERIM / "finetune" / digest
    cache.mkdir(parents=True, exist_ok=True)
    for fold, (tr, te) in enumerate(grouped_folds(full[SPLITS[split]], 5, seed=fold_seed)):
        tr, te = tr[present[tr]], te[present[te] & v1[te]]
        # Scaling statistics come from the training rows only.
        stats = (x_full.iloc[tr][SCALARS].median(), x_full.iloc[tr][SCALARS].std())
        rows, scalars, ion_z = _inputs(graphs, full[present], x_full[present], stats)
        train = torch.tensor(position[tr], device=DEVICE)
        test = torch.tensor(position[te], device=DEVICE)
        for name, seed, pre in runs:
            cached = cache / f"{split}_{fold_seed}_{fold}_{name}_{seed}.npz"
            if cached.exists():
                done = np.load(cached)
                if np.array_equal(done["test"], te):
                    out[name][te, seed] = done["p"]
                    timing.append({"fit_s": done["fit_s"], "ms_per_1000": done["ms_per_1000"]})
                    continue
            start = time.time()
            model = fine_tune(graphs, rows, scalars, ion_z, y, train, seed, pre)
            fit_s, start = time.time() - start, time.time()
            p = predict(model, graphs, rows[test], scalars[test], ion_z[test])
            timing.append({"fit_s": fit_s, "ms_per_1000": 1e6 * (time.time() - start) / len(te)})
            out[name][te, seed] = p
            np.savez(cached, test=te, p=p, **timing[-1])
            print(f"{split}/{fold_seed} fold {fold} {name} seed {seed} "
                  f"MAE {np.abs(p - y_np[te]).mean():.3f} {fit_s:.0f}s", flush=True)
    np.savez(oof_path(split, fold_seed), electrode_id=full.electrode_id.to_numpy(str), **out,
             fit_s=np.mean([t["fit_s"] for t in timing]),
             ms_per_1000=np.mean([t["ms_per_1000"] for t in timing]))


def fit_final(graphs: Graphs, seeds: int = 3) -> None:
    """Train on every usable electrode and save the models."""
    df = load_usable()
    df = df[df.id_discharge.isin(graphs.index)].reset_index(drop=True)
    x = voltage_features(df, "physics")
    stats = (x[SCALARS].median(), x[SCALARS].std())
    rows, scalars, ion_z = _inputs(graphs, df, x, stats)
    y = torch.tensor(df.average_voltage.to_numpy(np.float32), device=DEVICE)
    everything = torch.arange(len(df), device=DEVICE)
    for seed in range(seeds):
        model = fine_tune(graphs, rows, scalars, ion_z, y, everything, seed)
        torch.save({"state": model.state_dict(), "target": model.target, "scalars": SCALARS,
                    "median": stats[0].to_dict(), "std": stats[1].to_dict()},
                   ARTIFACTS / f"gnn_voltage_{seed}.pt")
        print(f"final seed {seed} done", flush=True)


def score_candidates(graphs: Graphs) -> None:
    """Score every candidate with the saved models."""
    candidates = pd.read_parquet(OUT / "candidates.parquet")
    c = candidates[candidates.material_id.isin(graphs.index)].assign(
        id_discharge=lambda d: d.material_id)
    x, out = voltage_features(c, "physics"), []
    for path in sorted(ARTIFACTS.glob("gnn_voltage_*.pt")):
        saved = torch.load(path, map_location=DEVICE, weights_only=True)
        model = CrystalNet().to(DEVICE).eval()
        model.load_state_dict(saved["state"])
        model.target = saved["target"]
        stats = (pd.Series(saved["median"]), pd.Series(saved["std"]))
        out.append(predict(model, graphs, *_inputs(graphs, c, x, stats)))
    print(f"scored {len(c)} candidates with {len(out)} models")
    np.savez(INTERIM / "gnn_candidates.npz", candidate_id=c.candidate_id.to_numpy(str),
             pred=np.column_stack(out))


def main(argv: list[str] | None = None) -> int:
    stage = ((sys.argv[1:] if argv is None else argv) or ["all"])[0]
    if stage in ("pretrain", "all"):
        pretrain(Graphs())
    if stage in ("physics", "pretrain", "all"):
        physics(Graphs())
    for split, fold_seed in SETTINGS:
        if stage in ("cv", "finetune", "all", f"cv:{split}:{fold_seed}"):
            cross_validate(Graphs(), split, fold_seed, ablation=(split, fold_seed) == SETTINGS[0])
    if stage in ("final", "finetune", "all"):
        fit_final(Graphs())
    if stage in ("score", "final", "finetune", "all"):
        score_candidates(Graphs())
    return 0


if __name__ == "__main__":
    sys.exit(main())
