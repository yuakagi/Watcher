"""Fig. 5: timeline length, temporal entries and length calibration"""

import os
import pickle
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from watcher.utils import set_figure_params, cm_to_inch, CUSTOM_PALETTES
from ..paths import PANELS, out_dir
from ..compose import compose

MAX_HORIZON = 7
ANNOTATION_SIZE = 5
TOP_PERCENTILE = 100 * (1 - 1 / 2**6)
PALETTE = [
    CUSTOM_PALETTES["ac_blue"][3],
    CUSTOM_PALETTES["ext_orange"][3],
    CUSTOM_PALETTES["bg_gray"][0],
]


def _boxen(frames, column, ylabel, log_scale):
    set_figure_params(dpi=500)
    fig_width = cm_to_inch(18)
    fig, ax = plt.subplots(1, 1, figsize=(fig_width, fig_width / 4), sharey=True)
    for frame in frames:
        sns.boxenplot(
            data=frame,
            x="horizon",
            y=column,
            hue="hue",
            ax=ax,
            palette=PALETTE,
            showfliers=False,
            k_depth=5,
            width=0.5,
        )
    legend = ax.get_legend()
    if legend is not None:
        legend.remove()
    if log_scale:
        ax.set_yscale("log")
    ax.spines[["right", "top"]].set_visible(False)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Time horizons")
    fig.tight_layout()
    return fig, ax


def _bracket(ax, x_left, x_right, y, text, log_scale, tick):
    foot = y / tick if log_scale else y - tick
    ax.plot(
        [x_left, x_left, x_right, x_right],
        [foot, y, y, foot],
        color="black",
        lw=0.5,
        solid_capstyle="butt",
        zorder=6,
        clip_on=False,
    )
    ax.text(
        (x_left + x_right) / 2,
        y * 1.08 if log_scale else y + tick * 0.6,
        text,
        ha="center",
        va="bottom",
        fontsize=ANNOTATION_SIZE,
        clip_on=False,
    )


def _ks_text(row, key):
    return f"KS={row[key]:.4f}\n({row[f'{key}_low']:.4f}–{row[f'{key}_up']:.4f})"


def _annotate_boxes(ax, frames, column, rows, log_scale):
    offset = 0.5 / 3
    tops = [
        frame.groupby("hue", observed=True)[column].quantile(TOP_PERCENTILE / 100).max()
        for frame in frames
    ]
    span = max(tops)
    for horizon, frame in enumerate(frames):
        row = rows.loc[horizon + 1]
        top = tops[horizon]
        if log_scale:
            y_base = top * 2.2
            y_sim = y_base * 5.5
            tick = 1.25
        else:
            y_base = top + 0.10 * span
            y_sim = y_base + 0.27 * span
            tick = 0.02 * span
        _bracket(
            ax,
            horizon - offset,
            horizon + offset,
            y_base,
            _ks_text(row, "ks_baseline"),
            log_scale,
            tick,
        )
        _bracket(
            ax, horizon - offset, horizon, y_sim, _ks_text(row, "ks"), log_scale, tick
        )
    low, high = ax.get_ylim()
    if log_scale:
        ax.set_ylim(low, span * 2.2 * 5.5 * 6.0)
    else:
        ax.set_ylim(low, span + 0.75 * span)
    handles = [Patch(facecolor=c, edgecolor="none") for c in PALETTE]
    ax.legend(
        handles,
        ["Real", "Simulation", "Baseline"],
        loc="upper left",
        ncol=3,
        frameon=False,
        fontsize=ANNOTATION_SIZE,
        handlelength=1.6,
        handletextpad=0.5,
        columnspacing=1.2,
        bbox_to_anchor=(0.0, 1.0),
    )


def _save(fig, stem):
    fig.savefig(
        os.path.join(PANELS, f"{stem}.png"),
        dpi=700,
        bbox_inches="tight",
        pad_inches=0.02,
        facecolor="white",
    )
    plt.close(fig)


def _plot_calibrations(curves, figsize):
    set_figure_params(dpi=500)
    fig, ax = plt.subplots(1, MAX_HORIZON, figsize=figsize, sharey=True)
    ax = ax.flatten()
    for i, horizon in enumerate(range(1, MAX_HORIZON + 1)):
        block = curves.loc[curves["horizon"] == horizon].sort_values("nominal")
        empirical = block["empirical"].to_numpy()
        bins = np.linspace(0, 100, len(empirical))
        ax[i].plot(
            [0, 100],
            [0, 100],
            linestyle="--",
            color=CUSTOM_PALETTES["ac_blue"][4],
            linewidth=1,
        )
        ax[i].plot(
            bins,
            empirical * 100,
            label="Median counts",
            color=CUSTOM_PALETTES["ext_orange"][4],
            linewidth=0.5,
            marker="o",
        )
        ax[i].set_title("1 day" if horizon == 1 else f"{horizon} days", fontsize=6)
        ax[i].spines[["right", "top"]].set_visible(False)
        ax[i].set_aspect("equal")
    return fig, ax


def draw_figure5_panels():
    """Draws the three panels of Fig. 5."""
    original = out_dir("timeline_length/original")
    summary = out_dir("timeline_length/summary")
    ks = pd.read_csv(os.path.join(original, "length_ks.csv"))
    ks["ks"] = ks["ks_median"]
    ks["ks_baseline"] = ks["ks_baseline_median"]
    calibration = pd.read_csv(
        os.path.join(summary, "length_calibration.csv")
    ).set_index("horizon")
    for kind, column, quantity, ylabel, log_scale, stem in (
        ("length", "length", "length", "Timeline length", True, "fig5_a"),
        ("age", "count", "entries", "Unique time points per timeline", False, "fig5_b"),
    ):
        with open(os.path.join(original, f"{kind}_plot_data.pkl"), "rb") as handle:
            frames = pickle.load(handle)
        fig, ax = _boxen(frames, column, ylabel, log_scale)
        rows = ks.loc[ks["quantity"] == quantity].set_index("horizon")
        _annotate_boxes(ax, frames, column, rows, log_scale)
        _save(fig, stem)
        del frames
    curves = pd.read_csv(os.path.join(summary, "coverage_curves.csv"))
    fig, ax = _plot_calibrations(curves, (cm_to_inch(18), cm_to_inch(3)))
    fig.supylabel("Empirical coverage (%)", fontsize=6)
    fig.supxlabel("Nominal coverage (%)", fontsize=6)
    for index, horizon in enumerate(range(1, MAX_HORIZON + 1)):
        row = calibration.loc[horizon]
        ax[index].text(
            0.995,
            0.005,
            f"MAE = {row['mae']:.4f}\n"
            f"({row['patient_low']:.4f}–{row['patient_high']:.4f})",
            transform=ax[index].transAxes,
            ha="right",
            va="bottom",
            fontsize=ANNOTATION_SIZE,
            linespacing=1.2,
        )
    handles = [
        Line2D([], [], ls="--", color=CUSTOM_PALETTES["ac_blue"][4], lw=1),
        Line2D(
            [],
            [],
            ls="",
            marker="o",
            color=CUSTOM_PALETTES["ext_orange"][4],
            markersize=3,
        ),
    ]
    fig.legend(
        handles,
        ["Ideal", "Simulation"],
        loc="lower left",
        bbox_to_anchor=(0.06, 0.92),
        ncol=2,
        frameon=False,
        fontsize=ANNOTATION_SIZE,
        handlelength=1.8,
        columnspacing=1.0,
    )
    _save(fig, "fig5_c")
    print(f"Fig. 5 panels -> {PANELS}")


def main():
    """Draws the figure or writes the table."""
    draw_figure5_panels()
    compose("Figure5")
