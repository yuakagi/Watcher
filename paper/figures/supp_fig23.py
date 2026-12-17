"""Supplementary Fig. 23: blinded discrimination between real and generated timelines"""

import os
import sqlite3
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from watcher.utils import set_figure_params, cm_to_inch
from ..analysis import blinded_test
from ..style import panel_title
from ..paths import FIGURES, RATING_DB, out_dir
from .supp_fig24 import _draw_table

BASES = {
    "first_test": [
        (
            "Continuations too similar to distinguish",
            ("dabec209", "c6731c29", "9e05eed7", "f9bda322", "7071fb4f", "5c6403a8"),
        ),
        ("Diagnosis recorded around midnight looked unnatural", ("37edc1a6",)),
        ("Dilated cardiomyopathy diagnosed at 23:00 looked unnatural", ("2f1984eb",)),
        (
            "No reason to measure luteinizing and follicle-stimulating hormone "
            "in a man",
            ("707ff7d1",),
        ),
        (
            "Duplicated diagnoses and additions after discharge, as in real records",
            ("ff45fe5d",),
        ),
    ],
    "repeated_test": [
        (
            "Continuations looked the same",
            ("d9e6b82a", "893bacb1", "143066ff", "b2413c5a", "61462259", "17f8a777"),
        ),
        ("Diagnosis of insomnia in a neonate", ("3ed1d8fb", "0f45e99c")),
        ("Aldosterone measured daily", ("be5f0ab9",)),
    ],
}
TESTS = {"first_test": "First test", "repeated_test": "Repeated test"}


def _load_bases() -> pd.DataFrame:
    """Reads the written reasons of both tests with the correctness of each judgement."""
    con = sqlite3.connect(f"file:{RATING_DB}?mode=ro", uri=True)
    df = pd.read_sql_query(
        """
        select c.name as case_set, a.case_id as "case", a.real_side, r.choice,
               r.basis
        from rating_ratingresponse r
        join rating_ratingassignment a on r.assignment_id = a.id
        join rating_ratingsession s on a.session_id = s.id
        join rating_ratingcaseset c on c.id = s.case_set_id
        where s.is_effective = 1 and s.submitted_at is not null
              and trim(coalesce(r.basis, '')) != ''
        """,
        con,
    )
    con.close()
    df["correct"] = (df["choice"] == df["real_side"]).astype(int)
    return df


def _panel_bases(ax):
    """Lists the written reasons of both tests with the correct judgements of all."""
    df = _load_bases()
    rows = []
    for case_set, reasons in BASES.items():
        block = df[df["case_set"] == case_set]
        summary = {p: text for text, prefixes in reasons for p in prefixes}
        unknown = set(block["case"].str[:8]) - set(summary)
        if unknown:
            raise ValueError(f"Reasons without a summary ({case_set}: {unknown}).")
        block = block.assign(reason=block["case"].str[:8].map(summary))
        for k, (text, _) in enumerate(reasons):
            hit = block[block["reason"] == text]
            rows.append(
                (
                    TESTS[case_set] if k == 0 else "",
                    text,
                    f"{int(hit['correct'].sum())} of {len(hit)}",
                )
            )
    _draw_table(
        ax,
        (0.0, 0.1, 0.6),
        ("Test", "Written reason", "Correct judgments"),
        rows,
        (16, 90, 8),
    )
    panel_title(ax, "e", "")


def _panel_repeat(ax, raters):
    """Draws the accuracy of the repeated test by rater and pooled."""
    table = pd.read_csv(
        os.path.join(out_dir("blinded_test/repeat"), "accuracy_table.csv")
    )
    table = table.set_index("analysis")
    labels = [f"Rater {i + 1}" for i in range(len(raters))] + ["Pooled"]
    ax.axvspan(0.4, 0.6, color="0.92", zorder=0)
    blinded_test._draw_points(
        ax,
        table.loc[[f"a: {r}" for r in raters]],
        np.arange(len(raters)),
        "o",
        blinded_test.POINT,
    )
    blinded_test._draw_points(
        ax,
        table.loc[["primary: pooled"]],
        [len(raters)],
        "D",
        blinded_test.POOLED,
        ms=3,
    )
    blinded_test._style_axis(ax, labels)
    panel_title(ax, "d", "Repeated test without diagnosis and discharge times")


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


def draw_supplementary_figure23():
    """Draws the blinded discrimination study."""
    set_figure_params()
    fig = plt.figure(figsize=(cm_to_inch(18), cm_to_inch(14.5)))
    grid = fig.add_gridspec(
        3,
        2,
        height_ratios=[1.3, 0.85, 0.6],
        width_ratios=[1.6, 1],
        hspace=0.42,
        wspace=0.35,
        left=0.045,
        right=0.977,
    )
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    middle = grid[1, :].subgridspec(1, 2, wspace=0.35)
    ax_c, ax_d = (fig.add_subplot(middle[0, i]) for i in range(2))
    ax_e = fig.add_subplot(grid[2, :])
    table, raters = blinded_test._load_accuracy()
    blinded_test._panel_interface(ax_a)
    blinded_test._panel_accuracy(ax_b, table, raters)
    blinded_test._panel_cue(ax_c, table, raters)
    ax_c.legend(
        frameon=False,
        fontsize=5,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=2,
        handletextpad=0.3,
        borderpad=0.1,
        columnspacing=1.0,
    )
    ax_c.set_title(ax_c.get_title(), fontsize=7, pad=12)
    _panel_repeat(ax_d, raters)
    _panel_bases(ax_e)
    for ax in (ax_b, ax_c, ax_d):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    _save(fig, "SupplementaryFigure23")
    plt.close(fig)


def main():
    """Draws the figure or writes the table."""
    draw_supplementary_figure23()
