"""Supplementary Fig. 18: laboratory values after treatment orders"""

import os
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from watcher.utils import set_figure_params, cm_to_inch
from watcher.utils.paletes import CUSTOM_PALETTES
from ..style import save_figure
from ..analysis.treatment_labs import CHAINS, DAILY_COURSE, PAIR_SUMMARY, DAILY_SUMMARY

REAL = CUSTOM_PALETTES["bg_gray"][4]
GENERATED = CUSTOM_PALETTES["ac_blue"][3]
COURSE_PANELS = [
    ("Hb<8_RBC", "Hb < 8 g/dL → PRBC", "g/dL"),
    ("Plt<2_PLT", "Platelets < 2 ×10$^4$/µL → platelets", "×10$^4$/µL"),
    ("K<3.5_supp", "K < 3.5 mmol/L → K replacement", "mmol/L"),
    ("K>5.5_lower", "K > 5.5 mmol/L → K binders", "mmol/L"),
    ("Mg<1.5_supp", "Mg < 1.5 mg/dL → Mg replacement", "mg/dL"),
    ("P<2.0_supp", "P < 2.0 mg/dL → P replacement", "mg/dL"),
    ("Glu>200_insulin", "Glucose > 200 mg/dL → insulin", "mg/dL"),
    ("CRP>10_antibiotic", "CRP > 10 mg/dL → antibacterials", "mg/dL"),
]
WINDOWS = ["0-24", "24-48", "48-72", "72-96"]
NEXT_DAY = [(pair, title) for pair, title, _ in COURSE_PANELS]
DRUG_EFFECTS = [
    (
        "corticosteroid -> glucose >= 200 -> insulin",
        "Corticosteroid →\nglucose ≥ 200 mg/dL\nwithin 72 h",
    ),
    (
        "cytotoxic -> neutrophils < 0.5 -> G-CSF",
        "Cytotoxic →\nneutrophils < 0.5 ×10³/µL\nin the window",
    ),
]


def _letter(ax, text: str, dx: float = -0.06, dy: float = 0.02):
    """Puts a panel letter above the top left corner of the axes."""
    box = ax.get_position()
    ax.figure.text(
        box.x0 + dx,
        box.y1 + dy,
        text,
        fontsize=8,
        fontweight="bold",
        va="bottom",
        ha="left",
    )


def _panel_a(axes, course: pd.DataFrame):
    """Draws the change from the pre-start value in each window after a start."""
    x = np.arange(len(WINDOWS))
    for ax, (pair, title, unit) in zip(axes, COURSE_PANELS):
        block = course[course["pair"] == pair]
        for arm, colour, marker, shift in (
            ("real", REAL, "o", -0.08),
            ("gen", GENERATED, "s", 0.08),
        ):
            b = block[block["arm"] == arm].set_index("window").loc[WINDOWS]
            est = b["estimate"].to_numpy(float)
            ax.errorbar(
                x + shift,
                est,
                yerr=[
                    est - b["low"].to_numpy(float),
                    b["high"].to_numpy(float) - est,
                ],
                fmt="none",
                ecolor=colour,
                elinewidth=0.6,
                capsize=1.6,
                capthick=0.6,
                zorder=2,
            )
            ax.plot(
                x + shift,
                est,
                marker=marker,
                ms=2.0,
                lw=0.9,
                color=colour,
                mfc="white",
                mew=0.6,
                zorder=3,
            )
        ax.axhline(0, color="0.6", lw=0.5, ls=(0, (3, 2)), zorder=1)
        real = block[block["arm"] == "real"].set_index("window").loc[WINDOWS]
        ax.set_xticks(x)
        ax.set_xticklabels(
            [f"{w}\nn = {int(n)}" for w, n in zip(WINDOWS, real["n_starts"])],
            fontsize=5,
            linespacing=1.1,
        )
        ax.set_xlim(-0.4, len(WINDOWS) - 0.6)
        ax.tick_params(axis="y", labelsize=5)
        ax.set_title(title, fontsize=6, pad=2)
        ax.set_ylabel(f"Change ({unit})", fontsize=6, labelpad=1)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[4:]:
        ax.set_xlabel("Hours after the treatment start", fontsize=6)
    handles = [
        plt.Line2D(
            [], [], color=REAL, marker="o", ms=2.0, mfc="white", lw=0.9, label="Real"
        ),
        plt.Line2D(
            [],
            [],
            color=GENERATED,
            marker="s",
            ms=2.0,
            mfc="white",
            lw=0.9,
            label="Generated",
        ),
    ]
    axes[3].legend(
        handles=handles, frameon=False, fontsize=5, loc="upper right", handletextpad=0.3
    )


def _panel_b(grid, next_day: pd.DataFrame):
    """Draws the next day after a day meeting the condition, with and without an order."""
    y = np.arange(len(NEXT_DAY))
    rows = (
        ("with order", "Treatment ordered"),
        ("without order", "No treatment order"),
    )
    cols = (
        ("moved towards", "Moved towards the threshold"),
        ("crossed", "Reached the threshold"),
    )
    for i, (order, row_title) in enumerate(rows):
        for j, (measure, col_title) in enumerate(cols):
            ax = grid[i][j]
            for arm, colour, shift in (("real", REAL, -0.14), ("gen", GENERATED, 0.14)):
                r = (
                    next_day[
                        (next_day["order"] == order)
                        & (next_day["measure"] == measure)
                        & (next_day["arm"] == arm)
                    ]
                    .set_index("pair")
                    .loc[[p for p, _ in NEXT_DAY]]
                )
                est, low, high = (
                    100 * r[c].to_numpy(float) for c in ("estimate", "low", "high")
                )
                ax.errorbar(
                    est,
                    y + shift,
                    xerr=[est - low, high - est],
                    fmt="o",
                    ms=2.0,
                    color=colour,
                    elinewidth=0.6,
                    capsize=0,
                    zorder=3,
                )
            ax.set_xlim(0, 100)
            ax.set_ylim(len(NEXT_DAY) - 0.5, -0.5)
            ax.set_yticks(y)
            ax.set_yticklabels([t for _, t in NEXT_DAY] if j == 0 else [], fontsize=5)
            ax.tick_params(axis="x", labelsize=5)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_title(col_title, fontsize=5, pad=2)
            if i == 1:
                ax.set_xlabel("Share of days (%)", fontsize=6)
        left, right = grid[i][0].get_position(), grid[i][1].get_position()
        fig = grid[i][0].figure
        head = fig.add_axes([left.x0, left.y1 + 0.045, right.x1 - left.x0, 0.012])
        head.axis("off")
        head.text(0.5, 1.0, row_title, ha="center", va="bottom", fontsize=6)
        handles = [
            plt.Line2D([], [], color=REAL, marker="o", ls="none", ms=2.0, label="Real"),
            plt.Line2D(
                [],
                [],
                color=GENERATED,
                marker="o",
                ls="none",
                ms=2.0,
                label="Generated",
            ),
        ]
        head.legend(
            handles=handles,
            frameon=False,
            fontsize=5,
            loc="upper center",
            ncol=2,
            bbox_to_anchor=(0.5, 0.2),
            handletextpad=0.2,
            columnspacing=0.8,
            borderpad=0.0,
        )


def _panel_c(ax, chains: pd.DataFrame):
    """Draws the laboratory change a drug is known to cause."""
    width = 0.36
    for i, (chain, _) in enumerate(DRUG_EFFECTS):
        for who, colour, offset in (
            ("real", REAL, -0.5),
            ("generated", GENERATED, 0.5),
        ):
            r = chains[
                (chains["chain"] == chain)
                & (chains["share"] == "step 1 / starts")
                & (chains["who"] == who)
            ].iloc[0]
            est, low, high = (100 * float(r[c]) for c in ("estimate", "low", "high"))
            pos = i + offset * width
            ax.bar(pos, est, width * 0.9, color=colour, linewidth=0, zorder=2)
            ax.errorbar(
                pos,
                est,
                yerr=[[est - low], [high - est]],
                color="0.15",
                lw=0.6,
                capsize=1.2,
                zorder=4,
            )
    ax.set_xticks(range(len(DRUG_EFFECTS)))
    ax.set_xticklabels(
        [label for _, label in DRUG_EFFECTS], fontsize=5, linespacing=1.2
    )
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 9.5)
    ax.set_yticks(range(0, 9))
    ax.spines["left"].set_bounds(0, 8)
    ax.set_ylabel("Share of drug starts (%)", fontsize=5)
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=REAL, label="Real records"),
        plt.Rectangle((0, 0), 1, 1, color=GENERATED, label="Generated"),
    ]
    ax.legend(
        handles=handles,
        frameon=False,
        fontsize=5,
        loc="upper center",
        ncol=2,
        handlelength=0.9,
        handletextpad=0.3,
        borderpad=0.1,
        columnspacing=0.8,
    )
    ax.set_title("Value after a drug start", fontsize=6, pad=2)
    ax.set_xticklabels(
        [label for _, label in DRUG_EFFECTS], fontsize=5, linespacing=1.15
    )


def _panel_d(ax, course: pd.DataFrame):
    """Draws the neutrophil count by day after the start of cytotoxic chemotherapy."""
    course = course[course["real_n"] >= 50]
    for who, colour in (("real", REAL), ("generated", GENERATED)):
        ax.plot(
            course["day"],
            course[f"{who}_median"],
            color=colour,
            lw=0.9,
            marker="o",
            ms=1.8,
            label="Real records" if who == "real" else "Generated",
        )
    ax.set_xlabel("Days after the start of cytotoxic chemotherapy", fontsize=5)
    ax.set_ylabel("Lowest neutrophil count of the day,\nmedian (×10³/µL)", fontsize=5)
    ax.set_xticks(range(0, 14, 2))
    ax.set_ylim(0, 5)
    ax.legend(frameon=False, fontsize=5, loc="lower left", handletextpad=0.3)
    ax.set_title("Neutrophils after chemotherapy", fontsize=6, pad=2)


def draw_supplementary_figure18():
    """Draws the course after a start, the next day, the chains and the neutrophils."""
    set_figure_params()
    after_start = pd.read_csv(os.path.join(DAILY_SUMMARY, "course.csv"))
    next_day = pd.concat(
        [
            pd.read_csv(os.path.join(PAIR_SUMMARY, "next_day.csv")),
            pd.read_csv(os.path.join(DAILY_SUMMARY, "next_day_crp.csv")),
        ],
        ignore_index=True,
    )
    chains = pd.read_csv(CHAINS)
    course = pd.read_csv(DAILY_COURSE)
    fig = plt.figure(figsize=(cm_to_inch(17.4), cm_to_inch(16.5)))
    top = fig.add_gridspec(
        2, 4, left=0.07, right=0.99, top=0.95, bottom=0.60, wspace=0.42, hspace=0.75
    )
    axes_a = [fig.add_subplot(top[i // 4, i % 4]) for i in range(8)]
    bottom = fig.add_gridspec(
        2, 2, left=0.20, right=0.60, top=0.40, bottom=0.06, wspace=0.12, hspace=0.95
    )
    grid_b = [[fig.add_subplot(bottom[i, j]) for j in range(2)] for i in range(2)]
    side = fig.add_gridspec(
        2, 1, left=0.72, right=0.99, top=0.44, bottom=0.06, hspace=0.65
    )
    ax_c, ax_d = fig.add_subplot(side[0, 0]), fig.add_subplot(side[1, 0])
    _panel_a(axes_a, after_start)
    _panel_b(grid_b, next_day)
    _panel_c(ax_c, chains)
    _panel_d(ax_d, course)
    for ax in (ax_c, ax_d):
        ax.spines[["top", "right"]].set_visible(False)
    _letter(axes_a[0], "a", dy=0.025)
    _letter(grid_b[0][0], "b", dx=-0.16, dy=0.06)
    _letter(ax_c, "c", dx=-0.07, dy=0.02)
    _letter(ax_d, "d", dx=-0.07, dy=0.02)
    save_figure(fig, "SupplementaryFigure18", bbox_inches="tight", pad_inches=0.1)


def main():
    """Draws the figure or writes the table."""
    draw_supplementary_figure18()
