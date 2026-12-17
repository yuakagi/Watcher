"""Fig. 3: event frequencies and code-occurrence prediction (and Supplementary Fig. 6 panels)"""

import os
import pickle
import numpy as np
import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from watcher.utils import set_figure_params, cm_to_inch, CUSTOM_PALETTES
from ..paths import NOTEBOOK_DATA, PANELS
from ..compose import compose
from .supp_fig14 import draw_figure3_panel_c

PLOT_DATA = os.path.join(
    NOTEBOOK_DATA, "codes/data/dimension_wise/dimension_wise_plot_data.pkl"
)
HORIZON = 7
MAX_HORIZON = 7
WIDTH_CM = 17.8
BIN_WIDTH = 0.02
CODE_TYPES = ("diagnosis", "drug", "lab")
TITLES = ("Diagnosis", "Medication orders", "Laboratory tests")
PALETTES = ("ac_yellow", "ac_blue", "ac_red")
VIEWS = (
    ("per_total", "fig3_a", "fig3_b"),
    ("per_simulation", "supp_fig6_a", "supp_fig6_b"),
)


def _load() -> dict:
    with open(PLOT_DATA, "rb") as f:
        return pickle.load(f)


def _stat_text(triple, digits: int = 5) -> str:
    point, low, high = triple
    return f"{point:.{digits}f} ({low:.{digits}f}–{high:.{digits}f})"


def _legend_box(ax, entry: dict, colour):
    lines = [f"Simulation ($r$ = {_stat_text(entry['r'])})"]
    handles = [
        plt.Line2D(
            [],
            [],
            marker="o",
            ls="",
            ms=2.6,
            color=colour,
            markerfacecolor=colour,
            markeredgecolor="white",
            markeredgewidth=0.3,
        )
    ]
    if "r_ctl" in entry and np.isfinite(entry["r_ctl"][0]):
        lines.append(f"Baseline ($r$ = {_stat_text(entry['r_ctl'])})")
        handles.append(
            plt.Line2D(
                [],
                [],
                marker="o",
                ls="",
                ms=2.6,
                color=CUSTOM_PALETTES["bg_gray"][3],
                markerfacecolor="none",
                markeredgewidth=0.5,
            )
        )
    ax.legend(
        handles,
        lines,
        loc="lower right",
        fontsize=5,
        frameon=True,
        framealpha=1.0,
        edgecolor="0.6",
        handletextpad=0.3,
        borderpad=0.3,
        labelspacing=0.3,
        handlelength=0.9,
    )


def draw_scatter_panel(data: dict, view: str, name: str):
    """Draws the 7-day real versus simulated prevalence of each code."""
    set_figure_params(dpi=700, font_medium=6)
    width = cm_to_inch(WIDTH_CM)
    fig, axes = plt.subplots(2, 3, figsize=(width, width * 2 / 3))
    axes = axes.flatten()
    for extra in axes[3:]:
        extra.remove()
    stats = data[f"{HORIZON}_days"][view]
    for ax, code_type, title, palette in zip(axes, CODE_TYPES, TITLES, PALETTES):
        entry = stats[code_type]
        colour = CUSTOM_PALETTES[palette][4]
        xs, ys, ys_ctl = entry["real"], entry["synthetic"], entry["control"]
        ax.scatter(
            xs, ys, color=colour, edgecolor="white", linewidth=0.3, s=10, zorder=3
        )
        ax.scatter(
            xs,
            ys_ctl,
            marker="o",
            facecolors="none",
            s=10,
            edgecolors=CUSTOM_PALETTES["bg_gray"][3],
            zorder=2,
            linewidth=0.5,
        )
        ax.plot(
            [0, 1],
            [0, 1],
            linestyle="--",
            color=CUSTOM_PALETTES["bg_gray"][4],
            zorder=1,
            linewidth=0.5,
        )
        ax.spines[["right", "top"]].set_visible(False)
        max_val = max(
            min(max(xs.max() * 1.05, ys.max() * 1.05), 1),
            min(max(xs.max() * 1.05, ys_ctl.max() * 1.05), 1),
        )
        ax.set_ylim(0, max_val)
        ax.set_xlim(0, max_val)
        ax.set_xlabel("Real prevalence")
        ax.set_ylabel("Prevalence in simulation")
        _legend_box(ax, entry, colour)
        ax.set_title(title)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(6))
    fig.tight_layout()
    fig.savefig(os.path.join(PANELS, f"{name}.png"), dpi=700, bbox_inches="tight")
    plt.close(fig)
    print(f"-> {name}")


def draw_bar_panel(data: dict, view: str, name: str):
    """Draws Pearson's r of simulation and baseline at each horizon."""
    set_figure_params(dpi=700, font_medium=6)
    width = cm_to_inch(WIDTH_CM)
    fig, axes = plt.subplots(2, 3, figsize=(width, width / 4))
    axes = axes.flatten()
    for extra in axes[3:]:
        extra.remove()
    baseline_colour = CUSTOM_PALETTES["bg_gray"][2]
    for ax, code_type, title, palette in zip(axes, CODE_TYPES, TITLES, PALETTES):
        colour = CUSTOM_PALETTES[palette][4]
        offset = 0
        x_ticks, x_tick_labels = [], []
        y_min = 1
        for horizon in range(1, MAX_HORIZON + 1):
            entry = data[f"{horizon}_days"][view][code_type]
            for key, bar_colour in (("r", colour), ("r_ctl", baseline_colour)):
                r, r_lo, r_up = entry[key]
                ax.bar(
                    offset,
                    r,
                    BIN_WIDTH,
                    yerr=[[r - r_lo], [r_up - r]],
                    color=bar_colour,
                    edgecolor="white",
                    linewidth=0.3,
                    error_kw={"elinewidth": 0.5},
                )
                y_min = min(y_min, r_lo)
                if key == "r":
                    x_ticks.append(offset + BIN_WIDTH * 0.5)
                    x_tick_labels.append(
                        f"{horizon} day" if horizon == 1 else f"{horizon} days"
                    )
                    offset += BIN_WIDTH
                else:
                    offset += BIN_WIDTH * 1.5
        ax.set_ylabel("Pearson’s r")
        ax.set_xticks(x_ticks)
        ax.set_xticklabels(x_tick_labels, rotation=30, ha="right")
        ax.spines[["right", "top"]].set_visible(False)
        ax.set_ylim(1 - (1 - y_min) * 1.3, 1)
        ax.set_title(title, pad=9)
        handles = [
            plt.Rectangle((0, 0), 1, 1, facecolor=colour, label="Simulation"),
            plt.Rectangle((0, 0), 1, 1, facecolor=baseline_colour, label="Baseline"),
        ]
        ax.legend(
            handles=handles,
            frameon=False,
            fontsize=5,
            ncol=2,
            loc="lower right",
            bbox_to_anchor=(1.0, 1.0),
            handlelength=0.9,
            handletextpad=0.3,
            columnspacing=0.6,
            borderpad=0.0,
            borderaxespad=0.15,
        )
    fig.tight_layout()
    fig.savefig(os.path.join(PANELS, f"{name}.png"), dpi=700, bbox_inches="tight")
    plt.close(fig)
    print(f"-> {name}")


def draw_figure3_panels():
    """Draws Fig. 3a and b and Supplementary Fig. 6a and b."""
    data = _load()
    for view, scatter_name, _ in VIEWS:
        draw_scatter_panel(data, view, scatter_name)
    for view, _, bar_name in VIEWS:
        draw_bar_panel(data, view, bar_name)


def main():
    """Draws the figure or writes the table."""
    draw_figure3_panels()
    draw_figure3_panel_c()
    compose("Figure3")
