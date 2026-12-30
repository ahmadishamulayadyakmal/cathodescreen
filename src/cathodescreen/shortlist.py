"""Final Li and Na shortlists: screening model, two atomistic potentials, then the literature.

The numbers come from `atomistic.py`. The evidence from publications in `resources/literature.csv`
was collected by hand from abstracts and search excerpts, and its verdict column is a judgement.
`measured` is a reported capacity (mAh/g) for exactly that composition, where one was found.

Usage: python -m cathodescreen.shortlist
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .atomistic import (
    CUTOFF,
    MAX_GAP,
    MAX_SITES,
    MAX_VOLUME,
    POOL,
    agreed,
    dft_steps,
    load_table,
    results,
)
from .cards import DOCS, _table
from .clean import GNOME, V1_IONS
from .evaluate import REPORTS
from .graphs import INTERIM

LITERATURE = Path(__file__).parent / "resources" / "literature.csv"
STATUS = {"tested": "Made and tested", "made": "Made, no battery test found",
          "computed": "Only computed", "not_found": "Nothing found in one search",
          "similar_tested": "Close relative tested", "not_searched": "Not searched"}
ION_NAMES = {"Li": "Lithium", "Na": "Sodium"}


def usable(steps: list[list[float]], cutoff: float) -> tuple[float, float]:
    """Fraction of the ions that comes out below the cut-off, and the mean voltage of that part."""
    share, energy, last = 0.0, 0.0, 0.0
    for end, voltage in steps:
        if voltage > cutoff:
            break
        share, energy = end, energy + (end - last) * voltage
        last = end
    return share, energy / share if share else float("nan")


def errors(table: pd.DataFrame) -> list[dict]:
    """Accuracy of both potentials on electrodes with known DFT voltage and volume change."""
    bench = table[(table.role == "benchmark") & table.mace_voltage.notna()]
    rows = []
    for name, label in (("mace", "MACE-MPA-0"), ("chgnet", "CHGNet")):
        miss = (bench[f"{name}_voltage"] - bench.voltage).abs()
        volume = (bench[f"{name}_volume_change"].abs() - bench.delta_volume.abs()).abs()
        rows.append({"model": label, "n": len(bench), "mae": float(miss.mean()),
                     "median": float(miss.median()),
                     **{ion: float(miss[bench.working_ion == ion].mean()) for ion in V1_IONS},
                     "volume": float(volume.mean() * 100)})
    return rows


def step_errors() -> dict[str, float]:
    """Error of the voltage steps, on the same ranges of removed ions as the DFT steps."""
    ours = pd.read_json(INTERIM / "atomistic_profile_benchmark.jsonl", lines=True).set_index("id")
    known = ours.join(dft_steps()).join(load_table().set_index("id").working_ion)

    def charge(steps, x: float) -> float:  # area under the voltage curve up to x
        ends = [0.0] + [e for e, _ in steps]
        area = np.cumsum([0.0] + [(e - b) * v for b, (e, v) in zip(ends, steps, strict=False)])
        return float(np.interp(x, ends, area))

    misses, shares, above = [], [], 0
    for row in known.itertuples():
        start = 0.0
        for end, voltage in row.dft_steps:
            mean = (charge(row.steps, end) - charge(row.steps, start)) / (end - start)
            misses.append(mean - voltage)
            start = end
        cutoff = CUTOFF[row.working_ion]
        known_share = usable(row.dft_steps, cutoff)[0]
        shares.append(abs(usable(row.steps, cutoff)[0] - known_share))
        above += known_share < 0.999
    miss = np.array(misses)
    return {"n": len(known), "steps": len(miss), "mae": float(np.abs(miss).mean()),
            "median": float(np.median(np.abs(miss))), "bias": float(miss.mean()),
            "share_off": int(np.sum(np.array(shares) > 0.05)), "share_max": float(max(shares)),
            "above": above}


def build(table: pd.DataFrame) -> pd.DataFrame:
    """Materials that pass every check, with usable capacity and literature evidence."""
    keep = table[agreed(table) & (table.role == "pool")]
    steps = pd.read_json(INTERIM / "atomistic_profile.jsonl", lines=True).set_index("id")
    keep = keep.join(steps[["steps", "volumes"]].assign(profile_converged=steps.converged))
    if keep.steps.isna().any():
        raise RuntimeError("Voltage profiles are missing. Run: cathodescreen run atomistic")
    parts = [usable(s, CUTOFF[ion]) for s, ion in zip(keep.steps, keep.working_ion, strict=True)]
    keep["usable_share"], keep["usable_voltage"] = map(np.array, zip(*parts, strict=True))
    keep["usable_capacity"] = keep.usable_share * keep.capacity_grav
    keep["usable_energy"] = keep.usable_capacity * keep.usable_voltage
    keep["steps_text"] = [", ".join(f"{v:.2f}" for _, v in s) for s in keep.steps]
    literature = pd.read_csv(LITERATURE).fillna({"links": ""})
    keep = keep.reset_index().merge(literature, on="formula", how="left", validate="1:1")
    if keep.verdict.isna().any():
        missing = ", ".join(keep.formula[keep.verdict.isna()])
        raise RuntimeError(f"No literature entry for: {missing}")
    # A material that has been made before is a safer first try than one that only looks better.
    keep["was_made"] = keep.status.isin(["made", "tested"])
    return keep.sort_values(["was_made", "usable_energy"], ascending=False)


def _links(text: str) -> str:
    return " ".join(f"[{k}]({url})" for k, url in enumerate(text.split(), start=1))


def _picks(rows: pd.DataFrame) -> str:
    out = [{"formula": f"**{r.formula}**", "v": f"{r.usable_voltage:.2f}",
            "steps": r.steps_text, "cap": f"{r.usable_capacity:.0f} of {r.capacity_grav:.0f}",
            "energy": f"{r.usable_energy:.0f}", "volume": f"{r.mace_volume_change:+.0%}",
            "ehull": f"{r.ehull:.3f}" + ("*" if r.source == GNOME else ""),
            "status": STATUS[r.status], "note": f"{r.note} {_links(r.links)}".strip()}
           for r in rows.itertuples()]
    return _table(out, {
        "formula": "Material", "v": "Mean V", "steps": "Voltage steps (V)",
        "cap": "Usable of full mAh/g", "energy": "Wh/kg", "volume": "Volume",
        "ehull": "Above hull (eV/atom)", "status": "Status", "note": "Evidence"})


def _aside(rows: pd.DataFrame) -> str:
    out = [{"formula": r.formula, "cap": f"{r.usable_capacity:.0f}", "status": STATUS[r.status],
            "note": f"{r.note} {_links(r.links)}".strip()} for r in rows.itertuples()]
    return _table(out, {"formula": "Material", "cap": "Usable mAh/g", "status": "Status",
                        "note": "Why"})


def report(table: pd.DataFrame, final: pd.DataFrame) -> str:
    bench, step = errors(table), step_errors()
    pool = table[table.role == "pool"]
    real = (final.measured / final.usable_capacity).dropna()
    big = int(pool.mace_voltage.isna().sum())
    sections = []
    for ion in V1_IONS:
        mine = final[final.working_ion == ion]
        sections.append(f"""## {ION_NAMES[ion]}

{_picks(mine[mine.verdict == 'first'])}

Known materials, or close relatives of them, that passed the same checks:

{_picks(mine[mine.verdict == 'reference'])}

Set aside although the calculations look good, because of published results for the same or a closely
related material, or because the reaction it needs is doubtful:

{_aside(mine[mine.verdict == 'out'])}
""")
    joined = "\n".join(sections)
    return f"""# Shortlist: what to check first

Generated by `python -m cathodescreen.shortlist`. Do not edit by hand.

**Where to start**

- **Sodium: NaVF4, Na2CuVF7 and Na2NiVF7.** All three were made as crystals by 1997, so they can
  exist, and no battery test was found. The close relative Na2MnVF7 already works as a cathode. Expect about one
  sodium per formula, near 90 mAh/g: the second one lies near or above what electrolytes can take.
- **Lithium: Li2MnPO4F.** It has been made and tested, and is limited by the electrolyte at high voltage.
  Li2VF4, Li4V3OF11 and Li2VF5 look better on paper, but no recipe was found for them.

**These are leads, not discoveries.** Nothing here was calculated with new DFT or tested in a cell.
Lithium and sodium are ranked separately because they serve different uses.

## How it was made

1. **Screening.** The {POOL} best formulas per ion by energy density, close to stable (at most 0.05
   eV/atom above hull), without cobalt or toxic, radioactive and very expensive elements.
2. **Second opinion.** Two general atomistic models relax each material with and without its ions. A
   material stays if both agree with each other and with the screening model within {MAX_GAP} V, the
   volume changes by at most {MAX_VOLUME:.0%}, and the calculation converged. {len(final)} of
   {len(pool)} stayed. {big} were too large to calculate (more than {MAX_SITES} atoms) and are left
   out without a verdict.
3. **Voltage steps.** The ions are removed in quarters with MACE. *Usable* counts only the steps up to
   {CUTOFF['Li']} V for lithium and {CUTOFF['Na']} V for sodium, which ordinary electrolytes can
   roughly take. Each table lists materials that have been made before first, then the others, both
   by usable energy.
4. **Literature.** Abstracts and search excerpts, not full papers. "Nothing found" means one search,
   and does not make a material new.

{joined}
\\* GNoME material. Its stability comes from another DFT method and looks better than it should.

## How far to trust the second opinion

Error on electrodes with a known DFT voltage:

{_table(bench, {'model': 'Model', 'n': 'n', 'mae': 'Mean error (V)', 'median': 'Median error (V)',
                'Li': 'Li (V)', 'Na': 'Na (V)', 'volume': 'Volume error (points)'})}

The voltage steps were compared with DFT on {step['n']} electrodes with {step['steps']} DFT steps: mean
error {step['mae']:.2f} V, median {step['median']:.2f} V, bias {step['bias']:+.2f} V. The
usable share differs from DFT for {step['share_off']} of them, by up to {step['share_max']:.0%} of the
ions. This is a weak test, because only {step['above']} have a DFT step above the cut-off. A small error in one step can move a quarter or half of the capacity across the cut-off, so **treat
the usable capacity as a rough guide.**

Both models were trained on public DFT data that includes many of these structures. Their agreement is
a consistency check, not independent proof, and the errors above are likely flattering.

## Before anyone spends lab time

- **Usable capacity is still optimistic.** It assumes every ion below the cut-off comes out and goes
  back in. For the {len(real)} materials with a published value, the measured capacity is
  {real.min():.0%} to {real.max():.0%} of it (median {real.median():.0%}).
- **The steps are coarse.** Four removal levels and at most 12 ion arrangements each.
- **DFT itself is off for some materials.** Na3V2(PO4)3 has one flat step near 3.4 V when measured,
  while DFT splits it into 2.65, 3.22 and 3.51 V.
- **Not covered:** electronic and ionic conductivity, reaction with the electrolyte or with moisture,
  release of oxygen or fluorine, cycle life and whether the material can be made.
- **Next step without DFT access:** read the full papers for the first materials in each table, then
  offer the list to a group that has DFT or can make fluorides.
"""


def main() -> int:
    table = results()
    final = build(table)
    columns = ["formula", "working_ion", "verdict", "status", "usable_capacity", "usable_voltage",
               "usable_energy", "measured", "steps_text", "capacity_grav", "voltage", "voltage_low",
               "voltage_high", "voltage_source", "mace_voltage", "chgnet_voltage",
               "mace_volume_change", "chgnet_volume_change", "profile_converged", "ehull", "spacegroup",
               "theoretical", "source", "material_id", "note", "links"]
    order = pd.Categorical(final.verdict, ["first", "reference", "out"], ordered=True)
    out = final.assign(verdict=order).sort_values(
        ["working_ion", "verdict", "was_made", "usable_energy"], ascending=[True, True, False, False])
    out[columns].round(4).to_csv(REPORTS / "shortlist.csv", index=False)
    (DOCS / "SHORTLIST.md").write_text(report(table, final), "utf8")
    print(out[columns[:10] + ["ehull"]].round(2).to_string(index=False))
    print("wrote docs/SHORTLIST.md and reports/shortlist.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
