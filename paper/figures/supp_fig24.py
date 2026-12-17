"""Supplementary Fig. 24: plausibility rating of generated timelines"""

import os
import textwrap
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from watcher.utils import set_figure_params, cm_to_inch
from watcher.utils.paletes import CUSTOM_PALETTES
from ..style import panel_title
from ..analysis import plausibility
from ..paths import FIGURES, out_dir

SHORT_QUESTIONS = {
    "q1": "Q1  Overall course clinically plausible",
    "q2": "Q2  Diagnoses, medications and\nlaboratory findings consistent",
    "q3": "Q3  Laboratory values plausible",
    "q4": "Q4  Order and timing of events natural",
    "q5": "Q5  Follows from the state\nbefore generation",
}
SCORE_COLOURS = {
    1: CUSTOM_PALETTES["ac_red"][3],
    2: CUSTOM_PALETTES["ac_red"][1],
    3: CUSTOM_PALETTES["bg_gray"][1],
    4: CUSTOM_PALETTES["ac_blue"][1],
    5: CUSTOM_PALETTES["ac_blue"][3],
}
CASE_COLOUR = CUSTOM_PALETTES["bg_gray"][1]
RATER_POINT = "0.2"
FLAG_BAR = CUSTOM_PALETTES["ac_red"][1]
REALISTIC = {
    ("ddc21dcf", "laboratory tests"): (
        "Laboratory course",
        "Hemoglobin 13.5 g/dL before surgery, 10.8 g/dL on the first postoperative "
        "day and 11.4 g/dL before discharge; albumin 4.0, 2.9 and 3.4 g/dL",
    ),
    ("ddc21dcf", "overall course"): (
        "Overall course",
        "Twin delivery followed by subinvolution of the uterus treated with "
        "methylergometrine; fall in hemoglobin slightly small but within a "
        "plausible range",
    ),
    ("7bb8a275", "laboratory tests"): (
        "Laboratory course",
        "C-reactive protein continued to fall (4.9 mg/dL on the evaluation day; "
        "3.5 and 2.3 mg/dL on days 2 and 4) and white cell count normalized "
        "(9.7 to 7.4–7.9 ×10³/μL)",
    ),
    ("b0a2f377", "overall course"): (
        "Overall course",
        "Course after delivery in a patient with gestational hypertension",
    ),
    ("b0a2f377", "laboratory tests"): (
        "Laboratory course",
        "Degree of hemoglobin rise after delivery reproduced (9.4 g/dL the day "
        "before generation, 11.3 g/dL on day 2)",
    ),
}
FLAGS = {
    "7bb8a275": (
        "Meropenem daily until the day before discharge",
        "Meropenem on each of the 2 days before discharge: 371 of 5,502 stays "
        "with meropenem (6.7%)",
    ),
    "9cf915e6": (
        "Anti-PD-1 antibody 9 days after an anti-PD-L1 antibody",
        "Anti-PD-1 antibody within 9 days after an anti-PD-L1 antibody: 1 patient",
    ),
    "015d1f40": (
        "Same diagnosis registered twice on one day",
        "Same diagnosis at two times on one day: 19,935 patients",
    ),
    "fe3f4d39": (
        "Perioperative orders after discharge",
        "Perioperative orders (prophylactic antibiotic with fentanyl) between "
        "discharge and the next admission: 318 discharges (315 readmitted "
        "within 14 days)",
    ),
    "bb63a983": (
        "Many identical metoclopramide orders at one time",
        "50 or more identical metoclopramide orders at one time: 49 patients",
    ),
}


def _case_order(df: pd.DataFrame) -> pd.Series:
    """Gets the mean of all scores of each case, highest first."""
    scores = df.groupby("case")[plausibility.QUESTIONS].mean().mean(axis=1)
    return scores.sort_values(ascending=False)


def _panel_scores(ax, df: pd.DataFrame):
    """Draws the share of each score by question."""
    for i, q in enumerate(plausibility.QUESTIONS):
        s = df[q].dropna().astype(int)
        left = 0.0
        for k, colour in SCORE_COLOURS.items():
            share = (s == k).mean() * 100
            ax.barh(i, share, left=left, color=colour, height=0.65, lw=0)
            if share >= 8:
                ax.text(
                    left + share / 2,
                    i,
                    f"{share:.0f}",
                    ha="center",
                    va="center",
                    fontsize=5,
                    color="white" if k in (1, 5) else "0.15",
                )
            left += share
    ax.set_yticks(np.arange(len(plausibility.QUESTIONS)))
    ax.set_yticklabels([SHORT_QUESTIONS[q] for q in plausibility.QUESTIONS])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(plausibility.QUESTIONS) - 0.5, -0.5)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Ratings (%)")
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=c, lw=0) for c in SCORE_COLOURS.values()
    ]
    ax.legend(
        handles,
        [f"{k}" for k in SCORE_COLOURS],
        title="Score",
        title_fontsize=5,
        frameon=False,
        fontsize=5,
        ncol=5,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        handlelength=1.0,
        handletextpad=0.3,
        columnspacing=0.8,
        borderpad=0.1,
    )
    for side in ("left", "top", "right"):
        ax.spines[side].set_visible(False)
    panel_title(ax, "a", "")


def _panel_cases(ax, df: pd.DataFrame, order: pd.Series, flagged: set):
    """Draws the mean score of each case, each rater's score and the flagged cases."""
    x = np.arange(len(order))
    colours = [FLAG_BAR if c in flagged else CASE_COLOUR for c in order.index]
    ax.bar(x, order.values - 1, bottom=1, color=colours, width=0.75, lw=0)
    by_rater = df.groupby(["case", "rater"])[plausibility.QUESTIONS].mean().mean(axis=1)
    raters = sorted(df["rater"].unique())
    shifts = (np.arange(len(raters)) - (len(raters) - 1) / 2) * 0.16
    for i, case in enumerate(order.index):
        ax.plot(
            i + shifts,
            [by_rater[(case, r)] for r in raters],
            "o",
            ms=1.6,
            color=RATER_POINT,
            markeredgewidth=0,
            zorder=3,
        )
    ax.set_xticks(x)
    ax.set_xticklabels([str(i + 1) for i in x])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.7, len(order) - 0.3)
    ax.set_ylim(1, 5.15)
    ax.set_yticks([1, 2, 3, 4, 5])
    ax.spines["left"].set_bounds(1, 5)
    ax.set_xlabel("Case (ordered by mean score)")
    ax.set_ylabel("Score")
    ax.legend(
        [
            plt.Rectangle((0, 0), 1, 1, color=CASE_COLOUR, lw=0),
            plt.Rectangle((0, 0), 1, 1, color=FLAG_BAR, lw=0),
            plt.Line2D([], [], ls="", marker="o", ms=1.6, color=RATER_POINT, mew=0),
        ],
        ["Case mean", "Case mean, clear error flagged", "Each rater"],
        frameon=False,
        fontsize=5,
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        handlelength=1.0,
        handletextpad=0.3,
        columnspacing=1.0,
        borderpad=0.1,
    )
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    panel_title(ax, "b", "")


def _draw_table(ax, columns: tuple, heads: tuple, rows: list, widths: tuple):
    """Draws rows of wrapped text under bold column heads."""
    ax.axis("off")
    height = ax.get_position().height * ax.figure.get_size_inches()[1] * 2.54
    line, gap, rule, first = (cm / height for cm in (0.215, 0.13, 0.165, 0.26))
    for x, head in zip(columns, heads):
        ax.text(x, 1.0, head, fontsize=5, fontweight="bold", va="top")
    ax.plot([columns[0], 1], [1 - rule, 1 - rule], color="0.5", lw=0.4, clip_on=False)
    y = 1 - first
    for row in rows:
        cells = [
            textwrap.fill(t, w, break_on_hyphens=False) for t, w in zip(row, widths)
        ]
        for x, text in zip(columns, cells):
            ax.text(x, y, text, fontsize=5, va="top", linespacing=1.2)
        y -= max(c.count("\n") for c in cells) * line + line + gap
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)


def _panel_flags(ax, order: pd.Series):
    """Lists the flagged patterns beside similar records in the training data."""
    rank = {c[:8]: i + 1 for i, c in enumerate(order.index)}
    rows = [
        (str(rank[prefix]), flag, train)
        for prefix, (flag, train) in sorted(FLAGS.items(), key=lambda kv: rank[kv[0]])
    ]
    _draw_table(
        ax,
        (-0.45, -0.37, 0.14),
        (
            "Case",
            "Flagged in the generated timeline",
            "Same pattern in the training records (real records)",
        ),
        rows,
        (4, 36, 58),
    )
    panel_title(ax, "c", "")


def _panel_realistic(ax, coded: pd.DataFrame, order: pd.Series):
    """Lists the notes describing a realistic course."""
    coherent = coded.loc[coded["category"] == "coherent course"]
    keys = {(c[:8], t) for c, t in zip(coherent["case"], coherent["topic"])}
    if keys != set(REALISTIC):
        raise ValueError(f"Summaries do not match the coded notes ({sorted(keys)}).")
    rank = {c[:8]: i + 1 for i, c in enumerate(order.index)}
    rows = [
        (str(rank[prefix]), topic, note)
        for (prefix, _), (topic, note) in sorted(
            REALISTIC.items(), key=lambda kv: (rank[kv[0][0]], kv[1][0])
        )
    ]
    _draw_table(
        ax,
        (-0.2, -0.1, 0.25),
        ("Case", "Topic", "Described as realistic"),
        rows,
        (4, 20, 42),
    )
    panel_title(ax, "d", "")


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


def draw_supplementary_figure24():
    """Draws the plausibility rating, the flagged errors and the realistic notes."""
    set_figure_params()
    df, _ = plausibility._load()
    coded = pd.read_csv(
        os.path.join(out_dir("plausibility"), plausibility.NOTE_CATEGORIES)
    )
    order = _case_order(df)
    flagged = set(df.loc[df["error_flag"] == 1, "case"])
    fig = plt.figure(figsize=(cm_to_inch(18), cm_to_inch(11)))
    grid = fig.add_gridspec(
        2,
        2,
        height_ratios=[1, 1.15],
        width_ratios=[1.1, 1],
        hspace=0.45,
        wspace=0.3,
        left=0.12,
        right=0.93,
    )
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    bottom = grid[1, :].subgridspec(1, 2, width_ratios=[1.2, 1], wspace=0.35)
    ax_c = fig.add_subplot(bottom[0, 0])
    ax_d = fig.add_subplot(bottom[0, 1])
    _panel_scores(ax_a, df)
    _panel_cases(ax_b, df, order, flagged)
    _panel_flags(ax_c, order)
    _panel_realistic(ax_d, coded, order)
    _save(fig, "SupplementaryFigure24")
    plt.close(fig)


def main():
    """Draws the figure or writes the table."""
    draw_supplementary_figure24()
