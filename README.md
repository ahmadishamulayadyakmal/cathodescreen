# CathodeScreen

**Which battery materials are worth testing next?** CathodeScreen uses machine learning to search
12,823 lithium and sodium materials and hands back a short list with reasons, error ranges and warnings.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/funnel-dark.png">
  <img src="docs/figures/funnel-light.png" width="800" alt="12,823 materials screened, 90 finalists, 42 passed a second check, 12 candidates.">
</picture>

## Why this matters

A battery's **cathode** is the side that stores the lithium or sodium. It largely decides how much energy
the battery holds and what it costs. Many of today's cathodes contain cobalt, which is expensive, and
testing one new material in a lab can take weeks. A computer can narrow thousands of options down to a
few first.

A good cathode needs a high **voltage** and room for a lot of **charge** (together they give the energy),
and it has to be **stable** enough to exist. Improving one often costs another, so this project shows the
trade-offs instead of naming a single "best" material.

## What it found

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/candidates-dark.png">
  <img src="docs/figures/candidates-light.png" width="800" alt="Bar chart of the 12 candidates. Lithium: Li2MnPO4F 220, Li3VF6 144, Li2VF4 381, Li4V3OF11 264, Li2VF5 252, Li4Mn3F10 210 and Li4MnF6 182 mAh per gram. Sodium: NaVF4 89, Na2CuVF7 91, Na2NiVF7 93, Na4Mn2Si3O10 240 and Na2NiMoF7 161. The first two lithium and first three sodium materials have been made before.">
</picture>

For scale, LiFePO₄, a common cathode, can hold at most about 170 mAh per gram.

- **Start with sodium: NaVF₄, Na₂CuVF₇ and Na₂NiVF₇.** They store less charge than the others here, but
  they have already been [made as crystals](https://onlinelibrary.wiley.com/doi/10.1002/zaac.19976231022),
  and I found no battery test of them.
- **Highest on paper: Li₂VF₄.** No recipe for it turned up, so nobody knows yet whether it can be made.
- **Already tested: Li₂MnPO₄F.** It reached about 140 mAh per gram, less than the 220 predicted.

The [full shortlist](docs/SHORTLIST.md) has the evidence for each material, and the ones that were
rejected.

> **These are leads, not discoveries.** Everything here is computed. Nothing was tested in a lab for this
> project, and "no recipe found" means one search, not proof that a material is new.

## How far to trust it

**The voltage predictions are close to the reference.** On average they are 0.26 V away from quantum
calculations (DFT), for materials whose family the model had never seen. The candidates lie between 3.3 and
4.1 V. Materials unlike anything in the training data can be further off.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/accuracy-dark.png">
  <img src="docs/figures/accuracy-light.png" width="800" alt="Predicted voltage against DFT voltage for 2,835 battery materials. Most points lie close to the diagonal. The average error is 0.26 V.">
</picture>

**The charge is optimistic.** For seven materials that others have already tested, real cells delivered
less than predicted here.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/reality-dark.png">
  <img src="docs/figures/reality-light.png" width="800" alt="Measured against predicted charge for seven known materials. Measured values are 41 to 86 percent of the predicted ones.">
</picture>

Not covered at all: how long a battery lasts, how fast it charges, how safe it is, and whether the material
can be made.

## How it works

1. **Collect.** Known battery materials and possible new ones come from open databases.
2. **Predict.** Two models estimate the voltage. One reads the formula and basic properties, the
   other reads the crystal structure. Their average comes with a range meant to hold the true DFT value 90%
   of the time. In tests it did so 90% of the time.
3. **Filter.** Keep materials with high energy that are close to stable. Leave out cobalt and toxic,
   radioactive or very expensive elements.
4. **Check again.** Two other models simulate the atoms as lithium or sodium leaves. A material stays only
   if all of them roughly agree.
5. **Read.** Search published experiments, and set aside materials that already disappointed.

## Explore it yourself

Choose the elements, voltage and stability you want, and see which materials are left.

<img src="docs/figures/explorer.png" width="800" alt="The web explorer: filters and a periodic table on top, with cobalt excluded, and a chart of energy against stability below.">

## Words used here

| Word | Meaning |
|---|---|
| **mAh/g** | How much charge one gram of cathode material stores |
| **V** | Voltage. Charge times voltage gives energy |
| **DFT** | Quantum calculation of a material's energy. The reference here, but not a measurement |
| **Above hull** | How far a material is from being stable. Zero is stable, small values may still be possible to make |
| **Electrolyte limit** | Voltage above which the liquid in the battery breaks down. Set to 4.5 V for lithium and 4.3 V for sodium |
| **Pareto front** | Materials that no other one beats on every goal at once |

More detail: [project brief](docs/PROJECT_BRIEF.md) (goals and scope),
[model card](docs/MODEL_CARD.md) (accuracy, tests, limits) and
[data card](docs/DATA_CARD.md) (sources, licences, known data problems).

**Non-commercial project.** The data and the trained models include GNoME (CC BY-NC 4.0). Use them for
research, study and publications with credit, not commercially.

---

# Run it

## Set up

Python 3.11 or later, and Node 20 or later for the web explorer. No API key is needed.

```sh
python -m venv .venv
.venv/Scripts/activate            # Linux and macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[dev,gnn]"
cathodescreen run all             # download, clean, train, calibrate, build the tables
cd web && npm install && npm run build
```

`run all` downloads about 560 MB and needs an NVIDIA GPU for the graph network, about an hour and a half
on a laptop RTX 5070. If it is interrupted, run it again: downloads, pretraining and finished models are
picked up where they stopped. Stages can also be run by name, for example
`cathodescreen run blend screen`.

The shortlist is separate, because it needs two extra packages and more GPU time:

```sh
pip install -e ".[atomistic]"
cathodescreen run atomistic shortlist figures
```

## Use it

Web explorer and API at http://127.0.0.1:8000 (API reference at `/docs`):

```sh
uvicorn cathodescreen.api:app --port 8000
```

Terminal:

```sh
cathodescreen screen --ion Li --exclude Co --vmin 3.2 --vmax 4.5 --cmin 120 --ehull 0.05 \
    --objectives energy_grav ehull --csv shortlist.csv
cathodescreen predict LiFe0.5Mn0.5PO4 --ion Li
```

SQL: open `data/processed/cathodescreen.duckdb` in DataGrip or DuckDB.

## Pipeline

| Stage name | What it does | Output |
|---|---|---|
| `ingest` | Download pinned files, check size and hash | `data/raw/` |
| `clean` | Clean, flag, group hosts, enforce the data contract | `data/processed/*.parquet`, DuckDB |
| `graphs`, `pretrain` | Crystal graphs, energy pretraining, reaction-energy voltage | `data/interim/`, `artifacts/` |
| `evaluate`, `explain` | Baselines on three splits, SHAP | `reports/voltage_*.csv` |
| `crossdb` | Materials Project and JARVIS cross-database test | `reports/cross_database.csv` |
| `formula` | Formula-only model with intervals | `reports/formula_model.json` |
| `finetune`, `blend` | Graph network on the same splits, final blend and intervals | `reports/voltage_model.json` |
| `screen`, `controls`, `cards` | Screening table, known cathodes, model and data cards | `data/processed/`, `docs/` |
| `atomistic` (extra) | Second opinion from MACE and CHGNet, voltage steps | `data/interim/atomistic_*.jsonl` |
| `shortlist` (extra) | Final Li and Na lists with literature evidence | `docs/SHORTLIST.md`, `reports/shortlist.csv` |
| `figures` (extra) | The charts on this page | `docs/figures/` |

## Tests

```sh
pytest
cd web && npm test && npm run typecheck
```

## Credit

Data: [Materials Project](https://materialsproject.org) (CC BY 4.0), GNoME by Google DeepMind
(CC BY-NC 4.0) and [JARVIS-DFT](https://jarvis.nist.gov) (CC BY 4.0). Element properties: Magpie, via
matminer. Atomistic potentials: [MACE-MPA-0](https://github.com/ACEsuit/mace-foundations) and
[CHGNet](https://github.com/CederGroupHub/chgnet).
