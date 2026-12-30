"""Figures for the README, in a light and a dark version, drawn from the report files.

Usage: python -m cathodescreen.figures
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from .atomistic import results
from .cards import DOCS
from .clean import OUT
from .evaluate import REPORTS

FIGURES = DOCS / "figures"
THEMES = {
    "light": {"surface": "#ffffff", "ink": "#191919", "muted": "#666666", "grid": "#e7e7e7",
              "axis": "#c2c2c2", "blue": "#257de0", "orange": "#f47230",
              "ramp": ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]},
    "dark": {"surface": "#191919", "ink": "#efefef", "muted": "#9c9c9c", "grid": "#303030",
             "axis": "#474747", "blue": "#338ced", "orange": "#e76624",
             "ramp": ["#0e3d7e", "#1b64be", "#338ced", "#84b9f3", "#cce3fd"]},
}
# The usual way to write formulas that the database orders differently.
COMMON = {"Na2VNiF7": "Na2NiVF7", "Na2VCuF7": "Na2CuVF7", "Li2TiNiO4": "Li2NiTiO4",
          "Na3MnPCO7": "Na3MnPO4CO3"}
SUBSCRIPT = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")


def pretty(formula: str) -> str:
    return COMMON.get(formula, formula).translate(SUBSCRIPT)


def _title(fig, theme: dict, title: str, subtitle: str) -> None:
    height = fig.get_figheight()
    fig.text(0.03, 1 - 0.32 / height, title, size=15, weight="semibold", color=theme["ink"],
             va="center")
    fig.text(0.03, 1 - 0.64 / height, subtitle, size=10.5, color=theme["muted"], va="center")


def _axes(ax, theme: dict, grid: str) -> None:
    ax.set_facecolor(theme["surface"])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(theme["axis"])
    ax.tick_params(length=0, colors=theme["muted"], labelsize=10)
    ax.grid(axis=grid, color=theme["grid"], linewidth=0.8)
    ax.set_axisbelow(True)


def funnel(plt, theme: dict):
    table = pd.read_parquet(OUT / "screening.parquet", columns=["id"])
    pool = results()
    final = pd.read_csv(REPORTS / "shortlist.csv")
    stages = [(len(table), "materials screened", "Voltage predicted\nwith an error range"),
              (int((pool.role == "pool").sum()), "finalists", "Best energy, stable,\nno cobalt, toxic or\nvery expensive metals"),
              (len(final), "passed a second check", "Two other models\nagree on the voltage"),
              (int((final.verdict == "first").sum()), "candidates", "Left after checking\npublished experiments")]
    fig = plt.figure(figsize=(9, 2.9))
    _title(fig, theme, "From thousands of materials to a dozen",
           "How many materials were left after each step")
    for k, (count, label, note) in enumerate(stages):
        x = 0.03 + k * 0.245
        fig.text(x, 0.53, f"{count:,}", size=27, weight="semibold", color=theme["ink"], va="center")
        fig.text(x, 0.33, label, size=11.5, weight="semibold", color=theme["ink"], va="center")
        fig.text(x, 0.23, note, size=9.5, color=theme["muted"], va="top", linespacing=1.4)
        if k:
            fig.text(x - 0.035, 0.53, "→", size=17, color=theme["muted"], va="center", ha="center")
    return fig


def candidates(plt, theme: dict):
    table = pd.read_csv(REPORTS / "shortlist.csv")
    table = table[table.verdict == "first"]
    groups = [("Lithium", table[table.working_ion == "Li"]), ("Sodium", table[table.working_ion == "Na"])]
    fig, axes = plt.subplots(2, 1, figsize=(9, 6.9), sharex=True,
                             height_ratios=[len(g) for _, g in groups])
    fig.subplots_adjust(left=0.17, right=0.88, top=0.785, bottom=0.06, hspace=0.22)
    _title(fig, theme, "The 12 candidates",
           "Predicted charge that can be used below the electrolyte's voltage limit, in mAh per gram")
    for ax, (name, rows) in zip(axes, groups, strict=True):
        made = rows.status.isin(["made", "tested"]).to_numpy()
        y = np.arange(len(rows))[::-1]
        ax.barh(y, rows.usable_capacity, height=0.52,
                color=np.where(made, theme["blue"], theme["orange"]))
        for yy, value, volt in zip(y, rows.usable_capacity, rows.usable_voltage, strict=True):
            ax.text(value + 5, yy, f"{value:.0f}", va="center", size=10.5, color=theme["ink"])
            ax.text(1.09, yy, f"{volt:.1f} V", va="center", ha="right", size=10.5,
                    color=theme["ink"], transform=ax.get_yaxis_transform())
        _axes(ax, theme, "x")
        ax.set_yticks(y, [pretty(f) for f in rows.formula], color=theme["ink"], size=11)
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.set_xlim(0, 420)
        ax.set_title(name, loc="left", size=11.5, weight="semibold", color=theme["ink"], pad=5)
    axes[0].text(1.09, 1.03, "Mean voltage", ha="right", size=9.5, color=theme["muted"],
                 transform=axes[0].transAxes)
    for x, color, text in ((0.03, "blue", "Has been made before"),
                           (0.27, "orange", "No recipe found yet")):
        fig.patches.append(plt.Rectangle((x, 0.851), 0.013, 0.018, color=theme[color],
                                         transform=fig.transFigure, figure=fig))
        fig.text(x + 0.021, 0.860, text, size=10.5, color=theme["ink"], va="center")
    return fig


def accuracy(plt, theme: dict):
    from matplotlib.colors import LinearSegmentedColormap, LogNorm

    pred = pd.read_parquet(OUT / "voltage_oof_blend.parquet").set_index("electrode_id").voltage_pred
    truth = pd.read_parquet(OUT / "electrodes.parquet").set_index("electrode_id").average_voltage
    truth = truth.loc[pred.index]
    miss = (pred - truth).abs()
    fig, ax = plt.subplots(figsize=(7.2, 6.9))
    fig.subplots_adjust(left=0.11, right=0.97, top=0.80, bottom=0.09)
    _title(fig, theme, "Predictions follow the reference values",
           f"{len(pred):,} known battery materials, each predicted without seeing its own family")
    cmap = LinearSegmentedColormap.from_list("ramp", theme["ramp"])
    shown = ax.hexbin(truth, pred, gridsize=56, extent=(-1, 6.5, -1, 6.5), mincnt=1, cmap=cmap,
                      norm=LogNorm(), linewidths=0.6, edgecolors=theme["surface"])
    ax.plot([-1, 6.5], [-1, 6.5], color=theme["muted"], linewidth=1.5, dashes=(4, 2.7))
    ax.text(5.72, 5.95, "perfect\nprediction", size=9.5, color=theme["muted"], ha="right", va="bottom")
    ax.text(-0.7, 5.85, f"{miss.mean():.2f} V", size=22, weight="semibold", color=theme["ink"])
    ax.text(-0.7, 5.5, "average error", size=10.5, color=theme["muted"])
    _axes(ax, theme, "both")
    ax.set(xlim=(-1, 6.5), ylim=(-1, 6.5), aspect="equal", xticks=range(-1, 7), yticks=range(-1, 7))
    ax.set_xlabel("Voltage from quantum calculations (DFT), V", color=theme["muted"], size=10.5)
    ax.set_ylabel("Predicted voltage, V", color=theme["muted"], size=10.5)
    inset = ax.inset_axes([0.71, 1.045, 0.29, 0.02])
    bar = fig.colorbar(shown, cax=inset, orientation="horizontal")
    bar.outline.set_visible(False)
    top = int(shown.get_array().max())
    bar.set_ticks([1, 10, top], labels=["1", "10", str(top)])
    bar.ax.minorticks_off()
    bar.ax.tick_params(length=0, colors=theme["muted"], labelsize=9)
    bar.ax.text(-0.06, 0.5, "Materials per cell", size=9.5, color=theme["muted"], ha="right",
                va="center", transform=bar.ax.transAxes)
    return fig


def reality(plt, theme: dict):
    table = pd.read_csv(REPORTS / "shortlist.csv").dropna(subset="measured")
    table = table.sort_values("measured")
    y = np.arange(len(table))
    share = table.measured / table.usable_capacity
    fig, ax = plt.subplots(figsize=(9, 4.4))
    fig.subplots_adjust(left=0.17, right=0.96, top=0.71, bottom=0.14)
    _title(fig, theme, "Real batteries deliver less than predicted",
           f"Known materials reached {share.min():.0%} to {share.max():.0%} of the predicted charge. "
           "Expect something similar for the candidates.")
    ax.hlines(y, table.measured, table.usable_capacity, color=theme["axis"], linewidth=2, zorder=2)
    for values, color, label in ((table.measured, "orange", "Measured in published experiments"),
                                 (table.usable_capacity, "blue", "Predicted here")):
        ax.scatter(values, y, s=90, color=theme[color], edgecolors=theme["surface"], linewidths=2,
                   zorder=3, label=label)
    for yy, low, high in zip(y, table.measured, table.usable_capacity, strict=True):
        ax.text(low - 5, yy, f"{low:.0f}", ha="right", va="center", size=10, color=theme["ink"])
        ax.text(high + 5, yy, f"{high:.0f}", ha="left", va="center", size=10, color=theme["ink"])
    _axes(ax, theme, "x")
    ax.set_yticks(y, [pretty(f) for f in table.formula], color=theme["ink"], size=11)
    ax.set(xlim=(0, 250), ylim=(-0.6, len(table) - 0.4))
    ax.set_xlabel("Charge, mAh per gram", color=theme["muted"], size=10.5)
    legend = fig.legend(loc="upper left", bbox_to_anchor=(0.018, 0.835), ncols=2, frameon=False,
                        fontsize=10.5, handletextpad=0.2, columnspacing=1.6)
    for text in legend.get_texts():
        text.set_color(theme["ink"])
    return fig


def main() -> int:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "svg.hashsalt": "cathodescreen"})
    FIGURES.mkdir(parents=True, exist_ok=True)
    for name, theme in THEMES.items():
        for draw in (funnel, candidates, accuracy, reality):
            fig = draw(plt, theme)
            fig.patch.set_facecolor(theme["surface"])
            fig.savefig(FIGURES / f"{draw.__name__}-{name}.png", dpi=200, metadata={"Software": None})
            plt.close(fig)
    print(f"wrote {2 * len(THEMES) * 2} figures to {FIGURES}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
