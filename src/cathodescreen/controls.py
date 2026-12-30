"""Stage 4: positive controls. Known cathodes, judged only on out-of-fold predictions.

Usage: python -m cathodescreen.controls
"""

from __future__ import annotations

import json
import sys

import pandas as pd
from pymatgen.core import Composition

from .evaluate import REPORTS
from .screen import Query, load_table, screen

# formula, ion, approximate experimental average voltage (V vs Li or Na metal), for orientation only
CONTROLS = [
    ("LiCoO2", "Li", 3.9), ("LiFePO4", "Li", 3.45), ("LiMnPO4", "Li", 4.1), ("LiNiO2", "Li", 3.8),
    ("LiMn2O4", "Li", 4.0), ("Li3V2(PO4)3", "Li", 3.8), ("NaFePO4", "Na", 2.9),
    ("NaCoO2", "Na", 2.8), ("Na3V2(PO4)3", "Na", 3.4),
]


def main() -> int:
    t = load_table()
    t = t[t.origin == "dft_electrode"]
    reduced = t.formula.map(lambda f: Composition(f).reduced_formula)
    rows = []
    for formula, ion, experiment in CONTROLS:
        hits = t[(reduced == Composition(formula).reduced_formula) & (t.working_ion == ion)]
        if hits.empty:
            rows.append({"formula": formula, "ion": ion, "found": False})
            continue
        best = hits.sort_values("ehull").iloc[0]
        passed = screen(hits, Query(voltage_min=2.5, voltage_max=4.6, capacity_min=70,
                                    ehull_max=0.1))
        rows.append({
            "formula": formula, "ion": ion, "found": True, "polymorphs": len(hits),
            "id": best.material_id, "v_experiment": experiment, "v_dft": best.voltage_dft,
            "v_out_of_fold": best.voltage_pred, "low": best.voltage_low, "high": best.voltage_high,
            "dft_in_interval": bool(best.voltage_low <= best.voltage_dft <= best.voltage_high),
            "ehull": best.ehull, "passes_filter": len(passed) > 0})
    table = pd.DataFrame(rows)
    # NMC spans many cation orderings, so the family is checked as a whole.
    nmc = t[t.elements.map(lambda e: set(e) == {"Li", "Ni", "Mn", "Co", "O"})]
    report = {"controls": json.loads(table.to_json(orient="records")), "nmc_family": {
        "n": len(nmc), "v_dft_median": float(nmc.voltage_dft.median()) if len(nmc) else None,
        "mae_out_of_fold": float((nmc.voltage_dft - nmc.voltage_pred).abs().mean())
        if len(nmc) else None}}
    (REPORTS / "positive_controls.json").write_text(json.dumps(report, indent=2), "utf8")
    print(table.round(3).to_string(index=False))
    print("NMC family:", report["nmc_family"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
