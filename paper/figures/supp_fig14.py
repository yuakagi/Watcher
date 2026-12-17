"""Supplementary Fig. 14 and Fig. 3c: per-code Brier scores with the empirical persistence reference"""

import os
import io
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from watcher.utils.figure_utils import set_figure_params
from watcher.utils.paletes import CUSTOM_PALETTES
from ..analysis import code_brier
from ..paths import FIGURES, PANELS, out_dir

H = code_brier.H
SUPP_HORIZONS = code_brier.SUPP_HORIZONS
PANEL_GROUPS = code_brier.PANEL_GROUPS
CARRY = code_brier.CARRY
PERSIST_EDGE = CUSTOM_PALETTES["bg_gray"][3]
SERIES = ("simulator", "persistence", "carry_forward")


def _per_code_brier() -> pd.DataFrame:
    """Reads the per-code Brier scores with the persistence column."""
    return pd.read_csv(
        os.path.join(out_dir("code_brier/persistence"), "per_code_brier.csv")
    )


def _brier_skill() -> pd.DataFrame:
    """Reads the Brier skill scores relative to the population-rate reference."""
    table = pd.read_csv(
        os.path.join(out_dir("code_brier/persistence"), "brier_skill.csv")
    )
    return table.set_index(["group", "horizon"])


def _skill_text(row: pd.Series) -> str:
    """Formats the Brier skill scores of the simulation and persistence in one panel."""
    values = [round(row[f"bss_{s}"], 3) for s in SERIES[:2]]
    values = [v + 0.0 for v in values]
    return "BSS " + " / ".join(f"{v:.3f}".replace("-", "−") for v in values)


def _limits(rows: pd.DataFrame) -> tuple:
    """Gets common log-axis limits covering every series."""
    lo = min(rows["best_constant"].min(), rows["simulator"].replace(0, np.nan).min())
    hi = max(rows[["best_constant", *SERIES]].max())
    return lo / 2, hi * 2


def _scatter(ax, sub: pd.DataFrame, colour, size: float, width: float):
    """Draws carry-forward, persistence and simulation points of one panel."""
    ax.scatter(
        sub["best_constant"],
        sub["carry_forward"],
        s=size,
        facecolors="white",
        edgecolors=CARRY,
        linewidths=width,
        zorder=3,
    )
    ax.scatter(
        sub["best_constant"],
        sub["persistence"],
        s=size * 1.2,
        marker="^",
        facecolors="none",
        edgecolors=[PERSIST_EDGE],
        linewidths=width * 0.6,
        zorder=4,
    )
    ax.scatter(
        sub["best_constant"],
        sub["simulator"],
        s=size,
        color=colour,
        linewidths=0,
        zorder=2,
    )


def _below(sub: pd.DataFrame) -> list:
    """Gets the share of codes below the diagonal for each series."""
    return [np.mean(sub[s] < sub["best_constant"]) for s in SERIES]


def _legend_box(ax, colour, shares: list):
    """Draws the legend of one Fig. 3c panel."""
    style = dict(ls="", ms=2.6, markeredgewidth=0.5)
    handles = [
        plt.Line2D(
            [],
            [],
            marker="o",
            color=colour,
            markerfacecolor=colour,
            **{**style, "markeredgecolor": "white", "markeredgewidth": 0.3},
        ),
        plt.Line2D(
            [],
            [],
            marker="^",
            color=PERSIST_EDGE,
            markerfacecolor="none",
            **style,
        ),
        plt.Line2D([], [], marker="o", color=CARRY, markerfacecolor="none", **style),
    ]
    names = ("Simulation", "Persistence", "Carry-forward")
    lines = [f"{n} ({s:.1%})" for n, s in zip(names, shares)]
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


def draw_figure3_panel_c():
    """Draws the per-code Brier score at 7 days."""
    table = _per_code_brier()
    set_figure_params()
    fig, axes = plt.subplots(1, 3, figsize=(17.8 / 2.54, 5.6 / 2.54))
    for ax, (group, title, colour) in zip(axes, PANEL_GROUPS):
        at_h = table.loc[(table["horizon"] == H) & (table["group"] == group)]
        sub = at_h.loc[at_h["n_real"] > 0]
        n_missing = int((at_h["n_real"] == 0).sum())
        _scatter(ax, sub, colour, 5, 0.4)
        lo, hi = _limits(sub)
        ax.plot([lo, hi], [lo, hi], color="0.3", lw=0.6, ls=(0, (3, 2)), zorder=1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        _legend_box(ax, colour, _below(sub))
        ax.text(
            0.03,
            0.97,
            f"{len(sub):,} codes"
            + (f" ({n_missing} not recorded)" if n_missing else ""),
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=5,
            color="0.35",
        )
        ax.set_title(title)
        ax.set_xlabel("Brier score, population rate")
        ax.set_ylabel("Brier score")
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.tight_layout()
    fig.savefig(os.path.join(PANELS, "fig3_c.png"), dpi=700, bbox_inches="tight")
    plt.close(fig)
    print("-> fig3_c")


def draw_supplementary_figure14():
    """Draws the per-code Brier score at 1 to 6 days."""
    table = _per_code_brier()
    skill = _brier_skill()
    set_figure_params()
    fig, axes = plt.subplots(3, len(SUPP_HORIZONS), figsize=(17.6 / 2.54, 11.5 / 2.54))
    for r, (group, title, colour) in enumerate(PANEL_GROUPS):
        rows = table.loc[(table["group"] == group) & (table["n_real"] > 0)]
        lo, hi = _limits(rows)
        for c, h in enumerate(SUPP_HORIZONS):
            ax = axes[r, c]
            sub = rows.loc[rows["horizon"] == h]
            n_missing = int(
                (
                    (table["group"] == group)
                    & (table["horizon"] == h)
                    & (table["n_real"] == 0)
                ).sum()
            )
            _scatter(ax, sub, colour, 2, 0.3)
            ax.plot([lo, hi], [lo, hi], color="0.3", lw=0.5, ls=(0, (3, 2)), zorder=1)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            ax.text(
                0.97,
                0.04,
                " / ".join(f"{s:.1%}" for s in _below(sub)),
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=5,
            )
            ax.text(
                0.04,
                0.96,
                f"{len(sub):,} codes"
                + (f" ({n_missing})" if n_missing else "")
                + "\n"
                + _skill_text(skill.loc[(group, h)]),
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=5,
                color="0.35",
                linespacing=1.4,
            )
            ax.tick_params(labelsize=5)
            ax.spines[["top", "right"]].set_visible(False)
            if r == 0:
                ax.set_title(f"{h} day" + ("s" if h > 1 else ""))
            if c == 0:
                ax.set_ylabel(f"{title}\nBrier score", fontsize=6)
            else:
                ax.set_yticklabels([])
            if r == 2:
                ax.set_xlabel("Brier score, population rate", fontsize=6)
    fig.tight_layout(h_pad=0.6, w_pad=0.3)
    fig.tight_layout()
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=700, bbox_inches="tight")
    plt.close(fig)
    buffer.seek(0)
    image = Image.open(buffer).convert("RGB")
    image.save(os.path.join(FIGURES, "SupplementaryFigure14.png"), dpi=(700, 700))
    image.save(os.path.join(FIGURES, "SupplementaryFigure14.pdf"), resolution=700)
    print(f"SupplementaryFigure14 -> {FIGURES}")


def main():
    """Draws the figure or writes the table."""
    draw_supplementary_figure14()
