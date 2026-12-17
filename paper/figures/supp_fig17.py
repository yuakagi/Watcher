"""Supplementary Fig. 17: treatment orders and laboratory testing for the eight pairs"""

import os
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from watcher.utils import set_figure_params, cm_to_inch
from watcher.utils.paletes import CUSTOM_PALETTES
from ..style import align_panel_labels, panel_title, save_figure
from ..analysis.treatment_labs import CHAINS, PAIR_SUMMARY

REAL = CUSTOM_PALETTES["bg_gray"][4]
GENERATED = CUSTOM_PALETTES["ac_blue"][3]
PAIRS = [
    ("Hb<8_RBC", "Hb < 8 g/dL → PRBC", "≥ 10 g/dL"),
    ("Plt<2_PLT", "Platelets < 2 ×10$^4$/µL → platelets", "≥ 5 ×10$^4$/µL"),
    ("K<3.5_supp", "K < 3.5 mmol/L → K replacement", "3.5–5.0 mmol/L"),
    ("K>5.5_lower", "K > 5.5 mmol/L → K-lowering", "3.5–5.0 mmol/L"),
    ("Mg<1.5_supp", "Mg < 1.5 mg/dL → Mg replacement", "1.5–2.5 mg/dL"),
    ("P<2.0_supp", "P < 2.0 mg/dL → P replacement", "2.0–4.5 mg/dL"),
    ("Glu>200_insulin", "Glucose > 200 mg/dL → insulin", "70–200 mg/dL"),
    ("CRP>10_antibiotic", "CRP > 10 mg/dL → antibiotic", "< 1 mg/dL"),
]
WINDOWS = (6, 24, 48, 72, 168)
TESTS = [
    ("Hb<8_RBC", "PRBC\n→ Hb\n24 h"),
    ("Plt<2_PLT", "Platelets\n→ platelets\n24 h"),
    ("K<3.5_supp", "K repl.\n→ K\n24 h"),
    ("K>5.5_lower", "K-lowering\n→ K\n24 h"),
    ("Mg<1.5_supp", "Mg repl.\n→ Mg\n24 h"),
    ("P<2.0_supp", "P repl.\n→ P\n24 h"),
    ("Glu>200_insulin", "Insulin\n→ glucose\n24 h"),
    ("CRP>10_antibiotic", "Antibiotic\n→ CRP\n72 h"),
    ("warfarin_INR", "Warfarin\n→ PT-INR\n72 h"),
    ("heparin_APTT", "Heparin\n→ APTT\n24 h"),
]
RETEST = [
    ("Hb", "Hb", ["<8", ">=8"]),
    ("Plt", "Platelets", ["<2", ">=2"]),
    ("K", "K", ["<3.5", ">5.5", "3.5-5.5"]),
    ("Mg", "Mg", ["<1.5", ">=1.5"]),
    ("P", "P", ["<2.0", ">=2.0"]),
    ("Glu", "Glucose", [">200", "<=200"]),
    ("CRP", "CRP", [">10", "<=10"]),
    ("Cr", "Creatinine", [">1.2", "<=1.2"]),
]
PRETTY = {
    "<8": "< 8",
    ">=8": "≥ 8",
    "<2": "< 2",
    ">=2": "≥ 2",
    "<3.5": "< 3.5",
    ">5.5": "> 5.5",
    "3.5-5.5": "3.5–5.5",
    "<1.5": "< 1.5",
    ">=1.5": "≥ 1.5",
    "<2.0": "< 2.0",
    ">=2.0": "≥ 2.0",
    ">200": "> 200",
    "<=200": "≤ 200",
    ">10": "> 10",
    "<=10": "≤ 10",
    ">1.2": "> 1.2",
    "<=1.2": "≤ 1.2",
}
CHAIN_BARS = [
    (
        "corticosteroid -> glucose >= 200 -> insulin",
        "step 2 / step 1",
        "Glucose\n≥ 200\n→ insulin",
    ),
    (
        "cytotoxic -> neutrophils < 0.5 -> G-CSF",
        "step 2 / step 1",
        "Neutrophils\n< 0.5\n→ G-CSF",
    ),
]


def _real_generated_key(ax):
    """Puts the real and generated colours in a key at the top of a bar panel."""
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=REAL, label="Real"),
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
        bbox_to_anchor=(0.5, 1.0),
    )


def _panel_a(axes, start: pd.DataFrame):
    """Draws the start of the treatment after the value shared at the prompt."""
    days = np.array(WINDOWS) / 24
    for ax, (pair, title, reference) in zip(axes, PAIRS):
        for group, ls in (("abnormal", "-"), ("reference", ":")):
            rows = start[(start["pair"] == pair) & (start["group"] == group)]
            for arm, colour in (("real", REAL), ("gen", GENERATED)):
                r = rows[rows["arm"] == arm].set_index("hours").loc[list(WINDOWS)]
                est = 100 * r["estimate"].to_numpy(float)
                ax.plot(
                    days,
                    est,
                    color=colour,
                    lw=0.8,
                    ls=ls,
                    marker="o" if group == "abnormal" else None,
                    ms=1.6,
                    zorder=3,
                )
                if group == "abnormal":
                    ax.fill_between(
                        days,
                        100 * r["low"].to_numpy(float),
                        100 * r["high"].to_numpy(float),
                        color=colour,
                        alpha=0.18,
                        lw=0,
                        zorder=2,
                    )
        ab = start[
            (start["pair"] == pair)
            & (start["group"] == "abnormal")
            & (start["arm"] == "real")
        ].iloc[0]
        ax.set_xlim(0, 7.3)
        ax.set_xticks(range(0, 8))
        ax.set_xticklabels([str(d) for d in range(0, 8)], fontsize=5)
        ax.set_xlabel("Days after the prompt", fontsize=6, labelpad=1)
        ax.set_ylim(bottom=0)
        ax.set_title(
            f"{title}\n(n = {int(ab['n_prompts']):,} prompts, "
            f"{int(ab['n_patients']):,} patients;\ncomparison {reference})",
            fontsize=6,
            pad=2,
            linespacing=1.15,
        )
        ax.tick_params(axis="y", labelsize=5)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[::4]:
        ax.set_ylabel("Treatment started (%)", fontsize=6)
    handles = [
        plt.Line2D(
            [],
            [],
            color=REAL,
            lw=0.8,
            marker="o",
            ms=1.6,
            label="Real, value meeting the condition",
        ),
        plt.Line2D(
            [],
            [],
            color=GENERATED,
            lw=0.8,
            marker="o",
            ms=1.6,
            label="Generated, value meeting the condition",
        ),
        plt.Line2D([], [], color=REAL, lw=0.8, ls=":", label="Real, comparison range"),
        plt.Line2D(
            [], [], color=GENERATED, lw=0.8, ls=":", label="Generated, comparison range"
        ),
    ]
    fig = axes[0].figure
    left = min(ax.get_position().x0 for ax in axes)
    right = max(ax.get_position().x1 for ax in axes)
    top = max(ax.get_position().y1 for ax in axes)
    head = fig.add_axes([left, top + 0.055, right - left, 0.02])
    head.axis("off")
    head.legend(
        handles=handles,
        frameon=False,
        fontsize=5,
        loc="center",
        ncol=4,
        handletextpad=0.3,
        columnspacing=1.2,
        borderpad=0.0,
    )
    panel_title(head, "a", "Treatment started after the value shared at the prompt")


def _bar(ax, pos, est, low, high, colour, width):
    """Draws one bar with its interval."""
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


def _panel_b(ax, test: pd.DataFrame):
    """Draws the test after a treatment start."""
    width = 0.36
    for i, (item, _) in enumerate(TESTS):
        for arm, colour, offset in (("real", REAL, -0.5), ("gen", GENERATED, 0.5)):
            r = test[(test["item"] == item) & (test["arm"] == arm)].iloc[0]
            est, low, high = (100 * float(r[c]) for c in ("estimate", "low", "high"))
            if not np.isfinite(est):
                continue
            _bar(ax, i + offset * width, est, low, high, colour, width)
    ax.set_xticks(range(len(TESTS)))
    counts = {
        item: int(
            test[(test["item"] == item) & (test["arm"] == "real")]["n_starts"].iloc[0]
        )
        for item, _ in TESTS
    }
    ax.set_xticklabels(
        [f"{label}\nn = {counts[item]:,}" for item, label in TESTS],
        fontsize=5,
        linespacing=1.1,
    )
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 112)
    ax.set_yticks(range(0, 101, 20))
    ax.spines["left"].set_bounds(0, 100)
    ax.set_ylabel("Followed by\nthe test (%)", fontsize=6)
    _real_generated_key(ax)
    panel_title(ax, "b", "Test after a treatment start")


def _panel_c(ax, retest: pd.DataFrame):
    """Draws the median interval to the next measurement by the earlier value."""
    labels, ticks, y = [], [], 0
    for lab, name, groups in RETEST:
        for g in groups:
            for arm, colour, shift in (("real", REAL, -0.15), ("gen", GENERATED, 0.15)):
                r = retest[
                    (retest["lab"] == lab)
                    & (retest["group"] == g)
                    & (retest["arm"] == arm)
                ]
                if r.empty:
                    continue
                r = r.iloc[0]
                est, low, high = (float(r[c]) for c in ("estimate", "low", "high"))
                ax.errorbar(
                    est,
                    y + shift,
                    xerr=[[est - low], [high - est]],
                    color=colour,
                    lw=0.6,
                    marker="o",
                    ms=2.2,
                    ls="none",
                    mfc=colour if g == groups[0] else "white",
                    capsize=0,
                    zorder=3,
                )
            ticks.append(y)
            labels.append(f"{name} {PRETTY[g]}")
            y += 1
        y += 0.5
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=5)
    ax.set_ylim(y - 0.5, -2.4)
    ax.set_xlabel("Median hours to the next measurement", fontsize=6)
    handles = [
        plt.Line2D([], [], color=REAL, lw=0.6, label="Real"),
        plt.Line2D([], [], color=GENERATED, lw=0.6, label="Generated"),
    ]
    ax.legend(
        handles=handles,
        frameon=False,
        fontsize=5,
        loc="upper center",
        ncol=2,
        handlelength=1.0,
        handletextpad=0.3,
        borderpad=0.1,
        columnspacing=0.8,
        bbox_to_anchor=(0.5, 1.0),
    )
    ax.spines[["top", "right"]].set_visible(False)
    panel_title(ax, "c", "Repeat testing by the earlier value")


def _panel_d(ax, chains: pd.DataFrame):
    """Draws the decision after a value a drug caused."""
    width = 0.36
    for i, (chain, share, _) in enumerate(CHAIN_BARS):
        for who, colour, offset in (
            ("real", REAL, -0.5),
            ("generated", GENERATED, 0.5),
        ):
            r = chains[
                (chains["chain"] == chain)
                & (chains["share"] == share)
                & (chains["who"] == who)
            ].iloc[0]
            est, low, high = (100 * float(r[c]) for c in ("estimate", "low", "high"))
            _bar(ax, i + offset * width, est, low, high, colour, width)
    ax.set_xticks(range(len(CHAIN_BARS)))
    ax.set_xticklabels(
        [label for _, _, label in CHAIN_BARS], fontsize=5, linespacing=1.1
    )
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Share (%)", fontsize=6)
    ax.set_ylim(0, 66)
    ax.set_yticks(range(0, 51, 10))
    ax.spines["left"].set_bounds(0, 50)
    _real_generated_key(ax)
    panel_title(ax, "d", "Post-drug value")


def draw_supplementary_figure17():
    """Draws starts, tests after a start, repeat testing and the chains."""
    set_figure_params()
    start = pd.read_csv(os.path.join(PAIR_SUMMARY, "start.csv"))
    test = pd.read_csv(os.path.join(PAIR_SUMMARY, "test.csv"))
    retest = pd.read_csv(os.path.join(PAIR_SUMMARY, "retest.csv"))
    chains = pd.read_csv(CHAINS)
    fig = plt.figure(figsize=(cm_to_inch(17.7), cm_to_inch(16.5)))
    top = fig.add_gridspec(
        2, 4, left=0.07, right=0.99, top=0.885, bottom=0.565, wspace=0.30, hspace=1.0
    )
    axes_a = [fig.add_subplot(top[i // 4, i % 4]) for i in range(len(PAIRS))]
    middle = fig.add_gridspec(1, 1, left=0.07, right=0.99, top=0.47, bottom=0.355)
    ax_b = fig.add_subplot(middle[0, 0])
    bottom = fig.add_gridspec(
        1,
        2,
        left=0.16,
        right=0.99,
        top=0.27,
        bottom=0.04,
        wspace=0.45,
        width_ratios=[1.6, 0.7],
    )
    ax_c, ax_d = fig.add_subplot(bottom[0, 0]), fig.add_subplot(bottom[0, 1])
    _panel_a(axes_a, start)
    _panel_b(ax_b, test)
    _panel_c(ax_c, retest)
    _panel_d(ax_d, chains)
    align_panel_labels(fig, "ab")
    for ax in (ax_b, ax_d):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save_figure(fig, "SupplementaryFigure17", bbox_inches="tight", pad_inches=0.1)


def main():
    """Draws the figure or writes the table."""
    draw_supplementary_figure17()
