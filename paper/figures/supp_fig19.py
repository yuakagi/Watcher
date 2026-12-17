"""Supplementary Fig. 19: event prediction accounting for discharge, death and laboratory testing"""

import os
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from watcher.utils import set_figure_params, cm_to_inch
from ..analysis.competing_events import (
    COLOUR_OF,
    SUMMARY,
    TASKS,
    _panel_a,
    _panel_b,
    _panel_c,
    _panel_d,
)
from ..style import panel_label, panel_title
from ..paths import FIGURES, out_dir

TESTING_DIR = out_dir("competing_events/testing")
LAB_TASKS = ["Na <135", "K <3.5", "ANC <500"]
TEST_LABELS = {"Na <135": "Sodium", "K <3.5": "Potassium", "ANC <500": "ANC"}
QUANTITIES = [
    ("p_test_ratio", "Test"),
    ("p_abnormal_given_test_ratio", "Abnormal result\ngiven a test"),
    ("p_abnormal_ratio", "Abnormal result"),
]


def _panel_e(fig, slot, deciles, summary):
    """Replaces the slot with one square calibration panel per test."""
    box = slot.get_position()
    slot.remove()
    width, height = fig.get_size_inches()
    gap = 0.12
    side = min(box.height * height, (box.width * width - 2 * gap) / 3)
    y0 = box.y1 - (side + 0.14) / height
    axes = []
    for k, task in enumerate(LAB_TASKS):
        x0 = box.x0 + k * (side + gap) / width
        ax = fig.add_axes(
            [x0, y0, side / width, side / height], sharey=axes[0] if axes else None
        )
        axes.append(ax)
        block = deciles.loc[deciles["task"] == task].sort_values("bin")
        row = summary.set_index("task").loc[task]
        ax.plot([0, 1], [0, 1], color="0.4", lw=0.6, ls=(0, (3, 2)), zorder=1)
        ax.plot(
            block["mean_predicted"],
            block["observed_rate"],
            marker="o",
            ms=2.2,
            lw=0.8,
            color=COLOUR_OF[task],
            markerfacecolor="white",
            markeredgewidth=0.7,
            zorder=3,
        )
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.02)
        ax.set_xticks([0, 0.5, 1])
        ax.set_yticks([0, 0.5, 1])
        ax.set_xticklabels(["0", "0.5", "1"])
        ax.set_yticklabels(["0", "0.5", "1"])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.text(
            0.97,
            0.03,
            f"O/E {row['o_e']:.2f}\nAUROC {row['auroc']:.3f}",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=5,
            color="0.35",
            linespacing=1.35,
        )
        heading = "Calibration of the probability of testing" if k == 1 else ""
        ax.set_title(f"{heading}\n{TEST_LABELS[task]} test", fontsize=6)
        if k:
            ax.tick_params(axis="y", labelleft=False)
    panel_label([axes[0]], "e")
    axes[0].set_ylabel("Observed proportion\nwith a test")
    axes[1].set_xlabel("Predicted probability of a test within seven days")


def _panel_f(ax, parts):
    generated = parts.loc[parts["source"] == "generated"].set_index("task")
    ax.axhline(1, color="0.4", lw=0.6, ls=(0, (3, 2)), zorder=1)
    for index, task in enumerate(LAB_TASKS):
        offset = (index - (len(LAB_TASKS) - 1) / 2) * 0.16
        for x, (column, _) in enumerate(QUANTITIES):
            ax.vlines(
                x + offset,
                generated.loc[task, f"{column}_low"],
                generated.loc[task, f"{column}_high"],
                color=COLOUR_OF[task],
                lw=0.8,
                zorder=2,
            )
            ax.plot(
                x + offset,
                generated.loc[task, column],
                "o",
                ms=3.0,
                color=COLOUR_OF[task],
                markerfacecolor="white",
                markeredgewidth=0.8,
                zorder=3,
            )
    ax.set_xticks(range(len(QUANTITIES)))
    ax.set_xticklabels([label for _, label in QUANTITIES])
    ax.set_xlim(-0.5, len(QUANTITIES) - 0.5)
    ax.set_ylim(0.96, 1.24)
    ax.set_ylabel("Generated ÷ real")
    panel_title(ax, "f", "Testing and abnormal results, generated relative to real")


def draw_supplementary_figure19():
    """Draws the competing-event panels with the calibration and decomposition of testing."""
    set_figure_params()
    decomposition = pd.read_csv(os.path.join(SUMMARY, "decomposition.csv"))
    conditional = pd.read_csv(os.path.join(SUMMARY, "conditional.csv"))
    cause_specific = pd.read_csv(os.path.join(SUMMARY, "cause_specific.csv"))
    deciles = pd.read_csv(os.path.join(TESTING_DIR, "testing_calibration_deciles.csv"))
    summary = pd.read_csv(os.path.join(TESTING_DIR, "testing_calibration.csv"))
    parts = pd.read_csv(os.path.join(TESTING_DIR, "decomposition.csv"))
    fig, axes = plt.subplots(
        3,
        2,
        figsize=(cm_to_inch(18), cm_to_inch(16.5)),
        gridspec_kw={"height_ratios": [1, 1, 0.85]},
    )
    _panel_a(axes[0, 0], decomposition)
    _panel_b(axes[0, 1], decomposition)
    _panel_c(axes[1, 0], cause_specific)
    _panel_d(axes[1, 1], conditional)
    _panel_f(axes[2, 1], parts)
    for ax in axes.ravel():
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    handles = [
        plt.Line2D(
            [],
            [],
            marker="o",
            ls="",
            ms=2.6,
            color=COLOUR_OF[task],
            markerfacecolor="white",
            markeredgewidth=0.7,
            label=task,
        )
        for task in TASKS
    ]
    fig.legend(
        handles=handles,
        frameon=False,
        fontsize=5,
        ncol=8,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.005),
        handletextpad=0.3,
        columnspacing=1.2,
    )
    fig.tight_layout(w_pad=3.6, h_pad=2.2, rect=(0, 0.05, 1, 1))
    _panel_e(fig, axes[2, 0], deciles, summary)
    for fmt, dpi in (("pdf", None), ("png", 700)):
        fig.savefig(
            os.path.join(FIGURES, f"SupplementaryFigure19.{fmt}"),
            format=fmt,
            dpi=dpi,
            facecolor="white",
            bbox_inches="tight",
            pad_inches=0.02,
        )
    plt.close(fig)
    print(f"SupplementaryFigure19 -> {FIGURES}")


def main():
    """Draws the figure or writes the table."""
    draw_supplementary_figure19()
