"""Supplementary Fig. 16: downstream treatment-order prediction with paired differences, negative control and attributions"""

import os
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from watcher.utils import set_figure_params, cm_to_inch
from watcher.utils.paletes import CUSTOM_PALETTES
from ..analysis import treatment_gru_panels
from ..style import panel_title
from ..analysis.treatment_gru import SUMMARY
from ..paths import FIGURES, out_dir

REAL = treatment_gru_panels.REAL
GENERATED = treatment_gru_panels.GENERATED
GENERATED_LIGHT = CUSTOM_PALETTES["ac_blue"][1]
KEY_BACKGROUND = treatment_gru_panels.KEY_BACKGROUND
NEGATIVE = "0.15"
MS = 2.4


def _key(colour, label, marker="o", filled=True, face=None):
    return plt.Line2D(
        [],
        [],
        color=colour,
        marker=marker,
        ls="none",
        ms=MS,
        mfc=face or (colour if filled else "white"),
        mew=0.7,
        label=label,
    )


def _legend(ax, handles, **kw):
    ax.legend(
        handles=handles,
        frameon=True,
        facecolor=KEY_BACKGROUND,
        edgecolor="none",
        framealpha=1.0,
        fontsize=5,
        borderaxespad=0.0,
        handletextpad=0.2,
        borderpad=0.4,
        **kw,
    )


def _differences(groups: list, metric: str) -> pd.DataFrame:
    """Gets the paired differences of one metric in the order of the groups."""
    table = pd.read_csv(
        os.path.join(out_dir("treatment_gru/differences"), "gru_paired_differences.csv")
    )
    table = table.set_index("group").loc[groups]
    return pd.DataFrame(
        {
            c: table[f"{metric}_difference{s}"]
            for c, s in (("estimate", ""), ("low", "_low"), ("high", "_high"))
        }
    )


def _ig(groups: list) -> pd.DataFrame:
    """Gets the Spearman correlation of mean absolute attributions per model pair."""
    table = pd.read_csv(
        os.path.join(out_dir("treatment_gru/attributions"), "ig_agreement.csv")
    )
    table = table.pivot(index="group", columns="pair", values="spearman_mean_abs")
    return table.loc[groups]


def _panel_ab(axes, groups, y, metrics):
    ax = axes[0]
    treatment_gru_panels._dots(
        ax,
        treatment_gru_panels._pick(metrics, groups, model="gru_real", metric="auroc"),
        y,
        REAL,
        -0.15,
    )
    treatment_gru_panels._dots(
        ax,
        treatment_gru_panels._pick(metrics, groups, model="gru_gen", metric="auroc"),
        y,
        GENERATED,
        0.15,
    )
    ax.axvline(0.5, color="0.7", lw=0.5, ls=(0, (3, 2)))
    ax.set_xlabel("AUROC")
    ax.legend(
        handles=[
            _key(REAL, "Trained on real"),
            _key(GENERATED, "Trained on generated"),
        ],
        frameon=False,
        fontsize=5,
        loc="lower left",
        handletextpad=0.2,
        borderpad=0.1,
    )
    panel_title(ax, "a", "Discrimination, GRU")
    ax = axes[1]
    treatment_gru_panels._dots(
        ax,
        treatment_gru_panels._pick(metrics, groups, model="gru_real", metric="brier"),
        y,
        REAL,
        -0.22,
    )
    treatment_gru_panels._dots(
        ax,
        treatment_gru_panels._pick(metrics, groups, model="gru_gen", metric="brier"),
        y,
        GENERATED,
        0.0,
    )
    treatment_gru_panels._dots(
        ax,
        treatment_gru_panels._pick(metrics, groups, model="constant", metric="brier"),
        y,
        NEGATIVE,
        0.22,
        filled=False,
        marker="D",
    )
    ax.set_xlim(left=0)
    ax.set_xlabel("Brier score")
    _legend(
        ax,
        [
            _key(REAL, "GRU, trained on real"),
            _key(GENERATED, "GRU, trained on generated"),
            _key(
                NEGATIVE,
                "Constant prediction\n(training prevalence)",
                marker="D",
                filled=False,
            ),
        ],
        loc="center right",
        bbox_to_anchor=(1.02, 0.5),
    )
    panel_title(ax, "b", "Overall accuracy, GRU and constant")


def _panel_c(axes, groups, y):
    ax = axes[0]
    treatment_gru_panels._dots(ax, _differences(groups, "auroc"), y, GENERATED, 0.0)
    ax.axvline(0, color="0.7", lw=0.5, ls=(0, (3, 2)))
    ax.set_xlabel("AUROC difference\n(generated − real)")
    panel_title(ax, "c", "Paired difference, AUROC")
    ax = axes[1]
    diff = _differences(groups, "brier") * 1e4
    treatment_gru_panels._dots(ax, diff, y, GENERATED, 0.0)
    ax.axvline(0, color="0.7", lw=0.5, ls=(0, (3, 2)))
    ax.set_xlabel("Brier score difference\n(generated − real, ×10$^{-4}$)")
    ax.set_title("Paired difference, Brier score", fontsize=7)


def _panel_d(ax, groups, y, xlim):
    negative = pd.read_csv(
        os.path.join(out_dir("treatment_gru/negative_control"), "metrics.csv")
    )
    treatment_gru_panels._dots(
        ax,
        treatment_gru_panels._pick(negative, groups, model="gru_neg", metric="auroc"),
        y,
        NEGATIVE,
        0.0,
        filled=False,
    )
    ax.axvline(0.5, color="0.7", lw=0.5, ls=(0, (3, 2)))
    ax.set_xlim(xlim)
    ax.set_xlabel("AUROC")
    panel_title(ax, "d", "Negative control")


def _panel_e(ax, groups, y):
    ig = _ig(groups)
    for pair, colour, face, shift, marker in (
        ("real_s0 vs gen_s0", GENERATED, GENERATED, -0.2, "o"),
        ("real_s1 vs gen_s1", GENERATED, GENERATED_LIGHT, -0.07, "o"),
        ("real_s0 vs real_s1", REAL, REAL, 0.07, "s"),
        ("gen_s0 vs gen_s1", GENERATED, "white", 0.2, "s"),
    ):
        ax.plot(
            ig[pair].to_numpy(),
            y + shift,
            marker=marker,
            ls="none",
            ms=MS,
            color=colour,
            mfc=face,
            mew=0.7,
            zorder=3,
        )
    ax.set_xlim(0.6, 1.0)
    ax.set_xlabel("Spearman correlation of\nmean absolute attributions")
    _legend(
        ax,
        [
            _key(GENERATED, "Real vs generated, seed 1"),
            _key(GENERATED, "Real vs generated, seed 2", face=GENERATED_LIGHT),
            _key(REAL, "Real, seed 1 vs seed 2", marker="s"),
            _key(GENERATED, "Generated, seed 1 vs seed 2", marker="s", filled=False),
        ],
        loc="center left",
    )
    panel_title(ax, "e", "Integrated gradients")


def draw_supplementary_figure16():
    """Draws the performance panels, paired differences, negative control and attributions."""
    set_figure_params()
    metrics = pd.read_csv(os.path.join(SUMMARY, "metrics.csv"))
    groups = list(treatment_gru_panels.LABELS)
    y = np.arange(len(groups))
    fig = plt.figure(figsize=(cm_to_inch(18.0), cm_to_inch(14.0)))
    grid = fig.add_gridspec(
        2, 4, wspace=0.14, hspace=0.32, left=0.14, right=0.99, top=0.95, bottom=0.1
    )
    top = [fig.add_subplot(grid[0, 0:2])]
    top.append(fig.add_subplot(grid[0, 2:4], sharey=top[0]))
    bottom = [fig.add_subplot(grid[1, i], sharey=top[0]) for i in range(4)]
    _panel_ab(top, groups, y, metrics)
    _panel_c(bottom[:2], groups, y)
    _panel_d(bottom[2], groups, y, top[0].get_xlim())
    _panel_e(bottom[3], groups, y)
    for ax in (top[0], bottom[0]):
        ax.set_yticks(y)
        ax.set_yticklabels([treatment_gru_panels.LABELS[g] for g in groups], fontsize=5)
    top[0].set_ylim(len(groups) - 0.5, -0.5)
    for ax in top + bottom:
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="x", labelsize=5)
        if ax not in (top[0], bottom[0]):
            ax.tick_params(axis="y", labelleft=False)
    for fmt, kw in (("pdf", {}), ("png", {"dpi": 700})):
        fig.savefig(
            os.path.join(FIGURES, f"SupplementaryFigure16.{fmt}"),
            format=fmt,
            facecolor="white",
            bbox_inches="tight",
            pad_inches=0.1,
            **kw,
        )
    plt.close(fig)
    print(f"SupplementaryFigure16 -> {FIGURES}")


def main():
    """Draws the figure or writes the table."""
    draw_supplementary_figure16()
