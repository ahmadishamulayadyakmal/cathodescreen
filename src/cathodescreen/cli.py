"""Command line: reproduce the pipeline, a screening, or a prediction from the terminal.

cathodescreen run all
cathodescreen screen --ion Li --exclude Co --vmin 3.2 --vmax 4.5 --cmin 120 --ehull 0.05
cathodescreen predict LiFePO4 --ion Li
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys

# Stage name -> (module, arguments), in the order they depend on each other.
STAGES = {
    "ingest": ("ingest", None), "clean": ("clean", None), "graphs": ("graphs", None),
    "pretrain": ("gnn", ["pretrain"]), "evaluate": ("evaluate", None),
    "explain": ("explain", None), "crossdb": ("crossdb", None), "formula": ("uncertainty", None),
    "finetune": ("gnn", ["finetune"]), "blend": ("blend", None), "screen": ("screen", None),
    "controls": ("controls", None), "cards": ("cards", None),
}
# Not part of "all": `atomistic` needs its own extra and a few more hours of GPU time, and the
# other two read its results.
EXTRA_STAGES = {"atomistic": ("atomistic", ["mace", "chgnet", "profile", "steps"]),
                "shortlist": ("shortlist", None), "figures": ("figures", None)}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cathodescreen", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run one pipeline stage, or all of them in order")
    run.add_argument("stage", nargs="+", choices=(*STAGES, *EXTRA_STAGES, "all"))
    s = sub.add_parser("screen", help="filter candidates and print the Pareto shortlist")
    s.add_argument("--ion", nargs="+", default=["Li", "Na"], choices=["Li", "Na"])
    s.add_argument("--origin", nargs="+", default=["dft_electrode", "ml_candidate"],
                   choices=["dft_electrode", "ml_candidate"])
    s.add_argument("--require", nargs="+", default=[], metavar="EL")
    s.add_argument("--any-of", nargs="+", default=[], metavar="EL")
    s.add_argument("--exclude", nargs="+", default=[], metavar="EL")
    s.add_argument("--vmin", type=float)
    s.add_argument("--vmax", type=float)
    s.add_argument("--cmin", type=float, help="minimum gravimetric capacity, mAh/g")
    s.add_argument("--ehull", type=float, help="maximum energy above hull, eV/atom")
    s.add_argument("--umax", type=float, help="maximum 90%% interval half-width, V")
    s.add_argument("--robust", action="store_true", help="whole interval must meet the V limits")
    s.add_argument("--any-redox", action="store_true",
                   help="keep DFT electrodes that need unrealistic oxidation states")
    s.add_argument("--no-gnome", action="store_true",
                   help="leave out GNoME materials, whose stability is not comparable")
    s.add_argument("--objectives", nargs="+", default=["voltage", "ehull"])
    s.add_argument("--all", action="store_true", help="all matches, not only the Pareto front")
    s.add_argument("--limit", type=int, default=30)
    s.add_argument("--csv", help="write every selected row to this file")
    p = sub.add_parser("predict", help="predict voltage from a discharged formula")
    p.add_argument("formula")
    p.add_argument("--ion", default="Li", choices=["Li", "Na"])
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "run":
        for stage in STAGES if "all" in args.stage else args.stage:
            print(f"== {stage}", flush=True)
            name, arguments = (STAGES | EXTRA_STAGES)[stage]
            module = importlib.import_module(f"cathodescreen.{name}")
            module.main(arguments) if arguments else module.main()
        return 0
    try:
        if args.command == "predict":
            from .predict import predict_formula

            print(json.dumps(predict_formula(args.formula, args.ion), indent=2))
            return 0
        from .screen import Query, load_table, screen

        hits = screen(load_table(), Query(
            working_ions=args.ion, origins=args.origin, require_all=args.require,
            require_any=args.any_of, exclude=args.exclude, voltage_min=args.vmin,
            voltage_max=args.vmax, capacity_min=args.cmin, ehull_max=args.ehull,
            uncertainty_max=args.umax, robust_voltage=args.robust,
            include_gnome=not args.no_gnome, realistic_redox=not args.any_redox,
            objectives=tuple(args.objectives)))
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    chosen = hits if args.all else hits[hits.pareto]
    print(f"{len(hits)} matches, {int(hits.pareto.sum())} on the Pareto front of "
          f"{' / '.join(args.objectives)}")
    show = ["formula", "working_ion", "origin", "voltage", "voltage_low", "voltage_high",
            "capacity_grav", "ehull", "ood_tier", "source", "material_id"]
    print(chosen[show].head(args.limit).round(3).to_string(index=False))
    if args.csv:
        chosen.assign(elements=chosen.elements.map("-".join)).to_csv(args.csv, index=False)
        print(f"wrote {len(chosen)} rows to {args.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
