"""Supplementary Fig. 15: error in the next observed laboratory value"""

import os
import ast
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from watcher.utils import set_figure_params, cm_to_inch
from watcher.utils.paletes import CUSTOM_PALETTES
from ..analysis.next_lab_value import LAB_ERROR
from ..paths import out_dir
from ..style import panel_title, save_figure

HORIZON = 7
WIDTH_CM, HEIGHT_CM = 16.0, 7.5
MODEL = CUSTOM_PALETTES["ac_blue"][3]
CARRY = CUSTOM_PALETTES["ext_orange"][3]
DIFF = CUSTOM_PALETTES["ac_blue"][3]
SHORT = {
    "whole blood hemoglobin": "Haemoglobin",
    "whole blood platelet count": "Platelet count",
    "whole blood white blood cell count": "White cell count",
    "serum albumin": "Albumin",
    "serum creatinine": "Creatinine",
    "serum sodium": "Sodium",
    "serum potassium": "Potassium",
    "serum chloride": "Chloride",
    "serum urea nitrogen": "Urea nitrogen",
    "serum total bilirubin": "Total bilirubin",
    "serum C-reactive protein": "C-reactive protein",
    "plasma glucose": "Glucose",
    "serum total calcium": "Calcium",
    "serum magnesium": "Magnesium",
    "serum phosphate": "Phosphate",
    "serum AST": "AST",
    "serum ALT": "ALT",
    "serum ALP": "ALP",
    "plasma PT (INR)": "PT-INR",
    "plasma APTT": "APTT",
}


def _table(lab_error: pd.DataFrame) -> pd.DataFrame:
    """Flattens the intervals and turns the difference to carry-forward minus simulator."""
    df = lab_error.copy()
    df.insert(1, "label", [SHORT.get(name, name) for name in df["analyte"]])
    for prefix, column in (
        ("model", "model_ci"),
        ("carry", "carry_ci"),
        ("difference", "difference_ci"),
    ):
        bounds = np.array([ast.literal_eval(v) for v in df[column]])
        df[f"{prefix}_ci_low"] = bounds[:, 0]
        df[f"{prefix}_ci_high"] = bounds[:, 1]
    df["difference"] = -df["difference"]
    df["difference_ci_low"], df["difference_ci_high"] = (
        -df["difference_ci_high"],
        -df["difference_ci_low"],
    )
    df["difference_ci_excludes_zero"] = (df["difference_ci_high"] < 0) | (
        df["difference_ci_low"] > 0
    )
    keep = [
        "analyte",
        "label",
        "horizon",
        "n_real",
        "n_comparable",
        "share_comparable",
        "n_patients_comparable",
        "model_error",
        "model_ci_low",
        "model_ci_high",
        "carry_error",
        "carry_ci_low",
        "carry_ci_high",
        "difference",
        "difference_ci_low",
        "difference_ci_high",
        "difference_ci_excludes_zero",
    ]
    df = df[keep]
    return df.rename(
        columns={
            c: c.replace("difference", "carry_minus_simulator")
            for c in keep
            if "difference" in c
        }
    )


def _panel_a(ax, lab_error: pd.DataFrame):
    """Draws the error of the simulator and of carrying the last value forward."""
    sub = lab_error.loc[lab_error["horizon"] == HORIZON].copy()
    sub = sub.sort_values("carry_error")
    positions = np.arange(len(sub))
    for position, (_, row) in zip(positions, sub.iterrows()):
        ax.hlines(
            position,
            row["model_error"],
            row["carry_error"],
            color="0.75",
            lw=0.6,
            zorder=1,
        )
        ax.plot(
            row["carry_error"],
            position,
            "s",
            ms=2.6,
            color=CARRY,
            markeredgewidth=0,
            zorder=3,
        )
        ax.plot(
            row["model_error"],
            position,
            "o",
            ms=2.8,
            color=MODEL,
            markerfacecolor="white",
            markeredgewidth=0.8,
            zorder=4,
        )
    ax.set_yticks(positions)
    ax.set_yticklabels([SHORT.get(name, name) for name in sub["analyte"]], fontsize=5)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(sub) - 0.4, -0.6)
    ax.set_xlim(0, 1.1)
    ax.set_xlabel(
        "Mean absolute error in the next observed value,\nin units of the analyte’s IQR"
    )
    panel_title(ax, "a", "Error in the next observed value")
    handles = [
        plt.Line2D(
            [],
            [],
            marker="o",
            ls="",
            ms=2.8,
            color=MODEL,
            markerfacecolor="white",
            markeredgewidth=0.8,
            label="Simulator",
        ),
        plt.Line2D(
            [],
            [],
            marker="s",
            ls="",
            ms=2.6,
            color=CARRY,
            label="Carry the last value forward",
        ),
    ]
    ax.legend(
        handles=handles,
        frameon=False,
        fontsize=5,
        loc="upper right",
        handletextpad=0.4,
        borderpad=0.2,
        labelspacing=0.35,
    )


def _panel_b(ax, sub: pd.DataFrame):
    """Draws the paired difference in the row order of panel a."""
    positions = np.arange(len(sub))
    ax.hlines(
        positions,
        sub["carry_minus_simulator_ci_low"],
        sub["carry_minus_simulator_ci_high"],
        color=DIFF,
        lw=0.8,
        zorder=2,
    )
    ax.plot(
        sub["carry_minus_simulator"],
        positions,
        "o",
        ms=2.6,
        color=DIFF,
        markeredgewidth=0,
        zorder=3,
    )
    ax.axvline(0, color="0.3", lw=0.5, ls=(0, (3, 2)), zorder=1)
    lo = min(sub["carry_minus_simulator_ci_low"].min(), 0)
    hi = max(sub["carry_minus_simulator_ci_high"].max(), 0)
    pad = 0.05 * (hi - lo)
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_yticks(positions)
    ax.tick_params(axis="y", length=0, labelleft=False)
    ax.set_ylim(len(sub) - 0.4, -0.6)
    ax.set_xlabel("MAE difference (carry-forward − simulator),\nin IQR units")
    panel_title(ax, "b", "Paired difference in MAE")


def draw_supplementary_figure15():
    """Draws the next-value error and its paired difference."""
    set_figure_params()
    lab_error = pd.read_csv(LAB_ERROR)
    df = _table(lab_error)
    sub = df.loc[df["horizon"] == HORIZON].sort_values("carry_error")
    fig, (ax_a, ax_b) = plt.subplots(
        1,
        2,
        figsize=(cm_to_inch(WIDTH_CM), cm_to_inch(HEIGHT_CM)),
        sharey=True,
        gridspec_kw={"width_ratios": [1, 1]},
    )
    _panel_a(ax_a, lab_error)
    _panel_b(ax_b, sub)
    ax_a.tick_params(axis="y", labelleft=True)
    for ax in (ax_a, ax_b):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
    fig.tight_layout(w_pad=2.0)
    save_figure(fig, "SupplementaryFigure15")
    out = out_dir("next_lab_value/figure")
    sub.to_csv(os.path.join(out, "lab_next_value_paired_7d.csv"), index=False)
    df.sort_values(["horizon", "analyte"]).to_csv(
        os.path.join(out, "lab_next_value_paired_all_horizons.csv"), index=False
    )


def main():
    """Draws the figure or writes the table."""
    draw_supplementary_figure15()
