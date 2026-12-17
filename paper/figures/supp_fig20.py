"""Supplementary Fig. 20: one prompt per admission or per patient, and patient weights"""

import os
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from watcher.utils import set_figure_params, cm_to_inch
from ..analysis import first_day
from ..style import panel_title
from ..paths import FIGURES, out_dir

RANDOM_DAY_PATH = os.path.join(
    out_dir("one_prompt/random_day"), "random_day_and_patient_weighted_7d.csv"
)
REFERENCE_PATH = os.path.join(out_dir("one_prompt/random_day"), "reference_o_e_7d.csv")
WEIGHTED_ARMS = [
    (
        "random_day_per_admission",
        "One random day per admission (11,717; mean of 200 draws)",
        "ext_green",
        "D",
    ),
    (
        "patient_weighted",
        "All prompts, weighted by 1 / prompts per patient",
        "ac_yellow",
        "v",
    ),
]
WEIGHTED_KEYS = [key for key, *_ in WEIGHTED_ARMS]
UNWEIGHTED_ARMS = [
    (
        key,
        "Primary analysis, all prompts (as in Fig. 6)" if key == "full" else label,
        colour,
        marker,
    )
    for key, label, colour, marker in first_day.ARMS
]
ARMS = UNWEIGHTED_ARMS + WEIGHTED_ARMS
REFERENCE_LABEL = (
    "Expected O/E ratio under the same weights if calibrated within each day "
    "since admission"
)
COMPARISON_LABEL = "Primary analysis, all prompts (as in a–c)"

REFERENCE_COLOUR = "0.3"
SPACING = 0.16


def _arm_rows() -> dict:
    """Adds the random-day and patient-weighted rows to the first-day rows."""
    rows = first_day._arm_rows()
    table = pd.read_csv(RANDOM_DAY_PATH)
    table["task_label"] = table["task"].map(first_day.RAW_TO_LABEL)
    for design, block in table.groupby("design"):
        block = block.set_index("task_label")
        for metric in ("auroc", "auprc", "o_e"):
            rows[metric][design] = pd.DataFrame(
                {
                    "value": block[metric],
                    "low": block[f"{metric}_low"],
                    "high": block[f"{metric}_high"],
                }
            )
    return rows


def _reference_rows() -> dict:
    """Gets the expected O/E ratios of the recalibrated simulation for the weighted designs."""
    table = pd.read_csv(REFERENCE_PATH)
    table["task_label"] = table["task"].map(first_day.RAW_TO_LABEL)
    return {
        design: block.set_index("task_label")["o_e_reference"]
        for design, block in table.groupby("design")
        if design in WEIGHTED_KEYS
    }


def _sensitivity_panel(
    ax, rows, arms, xlabel, letter, title, show_tasks, reference=None
):
    """Draws one metric for the given designs and every task."""
    y = np.arange(len(first_day.TASK_ORDER))[::-1]
    middle = (len(arms) - 1) / 2
    for offset, (key, label, colour_name, marker) in enumerate(arms):
        colour = first_day._palette(colour_name, 3)
        shift = (middle - offset) * SPACING
        block = rows[key].loc[first_day.TASK_ORDER]
        ax.hlines(
            y + shift, block["low"], block["high"], color=colour, lw=0.8, zorder=2
        )
        ax.plot(
            block["value"],
            y + shift,
            marker,
            ms=2.4,
            color=colour,
            markerfacecolor="white" if marker not in ("s", "D") else colour,
            markeredgewidth=0.8,
            zorder=3,
            label=label,
        )
        if reference is not None and key in reference:
            ax.plot(
                reference[key].loc[first_day.TASK_ORDER],
                y + shift,
                "|",
                ms=5,
                color=REFERENCE_COLOUR,
                markeredgewidth=1.0,
                zorder=4,
            )
    ax.set_yticks(y)
    ax.set_yticklabels(first_day.TASK_ORDER)
    ax.tick_params(axis="y", length=0, labelleft=show_tasks)
    ax.set_ylim(-0.6, len(first_day.TASK_ORDER) - 0.4)
    ax.set_xlabel(xlabel)
    ax.spines["left"].set_visible(False)
    panel_title(ax, letter, title)


def _o_e_axis(ax, perfect_line: bool = True):
    """Sets the log scale and, optionally, the line of perfect calibration."""
    ax.set_xscale("log")
    ax.set_xticks([0.5, 0.7, 1, 1.4, 2])
    ax.set_xticklabels(["0.5", "0.7", "1", "1.4", "2"])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlim(0.5, 2.4)
    if perfect_line:
        ax.axvline(1, color="0.4", lw=0.6, ls=(0, (3, 2)), zorder=1)


def _row(
    fig,
    axes,
    rows,
    arms,
    letters,
    heading,
    reference=None,
    comparison=None,
):
    """Draws AUROC, AUPRC and O/E for one group of designs."""
    arms = arms if comparison is None else [comparison] + arms
    _sensitivity_panel(
        axes[0],
        rows["auroc"],
        arms,
        "AUROC at seven days",
        letters[0],
        "Discrimination, AUROC",
        True,
    )
    axes[0].set_xlim(0.87, 1.005)
    _sensitivity_panel(
        axes[1],
        rows["auprc"],
        arms,
        "AUPRC at seven days",
        letters[1],
        "Discrimination, AUPRC",
        False,
    )
    axes[1].set_xlim(0.15, 1.005)
    _sensitivity_panel(
        axes[2],
        rows["o_e"],
        arms,
        "O/E ratio at seven days",
        letters[2],
        "Calibration, O/E ratio",
        False,
        reference,
    )
    _o_e_axis(axes[2], perfect_line=reference is None)
    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    if reference is not None:
        handles.append(
            Line2D(
                [],
                [],
                ls="",
                marker="|",
                ms=5,
                color=REFERENCE_COLOUR,
                markeredgewidth=1.0,
            )
        )
        labels.append(REFERENCE_LABEL)
    box = axes[1].get_position()
    fig.legend(
        handles,
        labels,
        frameon=False,
        fontsize=5,
        loc="upper center",
        ncol=1,
        bbox_to_anchor=(0.5, box.y0 - 0.045),
        handletextpad=0.4,
        title=heading,
        title_fontsize=6,
    )


def draw_supplementary_figure20():
    """Draws AUROC, AUPRC and O/E at seven days, unweighted designs above and weighted designs below."""
    set_figure_params()
    rows = _arm_rows()
    reference = _reference_rows()
    fig, axes = plt.subplots(
        2,
        3,
        figsize=(cm_to_inch(18), cm_to_inch(17)),
        sharey=True,
        gridspec_kw={"hspace": 0.62, "wspace": 0.12},
    )
    fig.subplots_adjust(left=0.1, right=0.98, top=0.96, bottom=0.15)
    _row(
        fig,
        axes[0],
        rows,
        UNWEIGHTED_ARMS,
        "abc",
        "Each prompt counted once",
    )
    _row(
        fig,
        axes[1],
        rows,
        WEIGHTED_ARMS,
        "def",
        "Prompts weighted by the inverse of the number of prompts per admission or patient",
        reference,
        (UNWEIGHTED_ARMS[0][0], COMPARISON_LABEL) + UNWEIGHTED_ARMS[0][2:],
    )
    _save(fig, "SupplementaryFigure20")
    plt.close(fig)


def _save(fig, stem: str):
    """Saves a figure as a 700-dpi PNG and a PDF."""
    for fmt, kwargs in (("pdf", {"transparent": False}), ("png", {"dpi": 700})):
        fig.savefig(
            os.path.join(FIGURES, f"{stem}.{fmt}"),
            format=fmt,
            facecolor="white",
            bbox_inches="tight",
            pad_inches=0.02,
            **kwargs,
        )
    print(f"{stem} -> {FIGURES}")


def main():
    """Draws the figure or writes the table."""
    draw_supplementary_figure20()
