"""Fig. 6: discrimination and calibration of the eight tasks (and Supplementary Fig. 8)"""

import os
import pickle
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from watcher.utils import cm_to_inch, set_figure_params, plot_one_calib
from watcher.utils.paletes import CUSTOM_PALETTES
from ..paths import PANELS, out_dir
from ..compose import compose, flatten
from ..analysis import event_metrics

DPI = 700
MAX_HORIZON = 7
LEGEND_SIZE = 5
PLOT_DATA_FILE = os.path.join(
    out_dir("event_prediction"), "event_prediction_plot_data.pkl"
)
TASK_COLORS = [
    CUSTOM_PALETTES["ac_red"][4],
    CUSTOM_PALETTES["ac_red"][4],
    CUSTOM_PALETTES["ac_blue"][4],
    CUSTOM_PALETTES["ac_blue"][4],
    CUSTOM_PALETTES["ac_blue"][4],
    CUSTOM_PALETTES["ac_yellow"][4],
    CUSTOM_PALETTES["ac_yellow"][4],
    CUSTOM_PALETTES["ac_yellow"][4],
]
TASK_LABELS = [
    "Discharge",
    "Death",
    "PRBC",
    "PLTC",
    "anti-MRSA",
    "Na < 135",
    "K < 3.5",
    "ANC < 500",
]
CATEGORY_LEGEND = [
    ("Hospital events", CUSTOM_PALETTES["ac_red"][4]),
    ("Drug orders", CUSTOM_PALETTES["ac_blue"][4]),
    ("Laboratory test abnormalities", CUSTOM_PALETTES["ac_yellow"][4]),
]
QUANT_NAMES = ("o_e", "citl", "slope", "intercept")


def build_plot_data():
    """Writes the plot data of Fig. 6 from the cells and the unsubstituted O/E."""
    raw_oe = pd.read_csv(event_metrics.OE_PATH).set_index(["task", "horizon"])
    plot_data = {}
    for horizon in range(1, MAX_HORIZON + 1):
        horizon_key = f"{horizon}_days"
        plot_data[horizon_key] = {}
        for task_name in event_metrics.TASK_NAMES:
            cell = event_metrics.load_cell(task_name, horizon)
            calibration = cell["calibration"]
            quant_df = pd.DataFrame(
                {
                    "raw": [calibration[k][0] for k in QUANT_NAMES],
                    "low": [calibration[k][1] for k in QUANT_NAMES],
                    "high": [calibration[k][2] for k in QUANT_NAMES],
                },
                index=["oe", "citl", "slope", "intercept"],
                dtype=float,
            )
            row = raw_oe.loc[(task_name, horizon)]
            quant_df.loc["oe"] = [row["o_e"], row["o_e_low"], row["o_e_high"]]
            plot_data[horizon_key][task_name] = {
                "roc": {"auc": tuple(cell["auroc"])},
                "pr": {
                    "auc": tuple(cell["auprc"]),
                    "baseline": cell["baseline_precision"],
                },
                "calib": {
                    "loess_df": cell["calib_loess"],
                    "bins_df": cell["calib_bins"],
                    "quant_df": quant_df,
                },
            }
    with open(PLOT_DATA_FILE, "wb") as f:
        pickle.dump(plot_data, f)
    print(f"plot data -> {PLOT_DATA_FILE}")


def _metric_of(metric: str, task_data: dict):
    if metric == "AUROC":
        auroc, low, high = task_data["roc"]["auc"]
        return auroc, low, high, 0.5
    if metric == "AUPRC":
        auprc, low, high = task_data["pr"]["auc"]
        return auprc, low, high, task_data["pr"]["baseline"]
    quants = task_data["calib"]["quant_df"]
    return (
        quants.loc["oe", "raw"].item(),
        quants.loc["oe", "low"].item(),
        quants.loc["oe", "high"].item(),
        1.0,
    )


def _plot_metrics(plot_data: dict, metric: str, figsize: tuple, bin_width: float):
    fig, ax = plt.subplots(figsize=figsize)
    _ = set_figure_params(dpi=DPI)
    task_names = list(event_metrics.TASK_NAMES)
    bar_data = {}
    for horizon_key, horizon_data in plot_data.items():
        bar_data[horizon_key] = [[], [], [], []]
        for i, (task_name, task_data) in enumerate(horizon_data.items()):
            met, met_low, met_high, baseline = _metric_of(metric, task_data)
            bar_data[horizon_key][0].append(met)
            bar_data[horizon_key][1].append((met - met_low, met_high - met))
            bar_data[horizon_key][2].append(TASK_COLORS[i])
            bar_data[horizon_key][3].append(baseline)
    x = np.arange(len(task_names))
    offset = 0
    x_ticks = []
    x_tick_labels = []
    horizon = 1
    for attribute, measurement in bar_data.items():
        y = measurement[0]
        yerr = np.asarray(measurement[1]).T
        face_c = [(*ci, 0.3) for ci in measurement[2]]
        ax.bar(
            x + offset,
            y,
            bin_width,
            label=attribute,
            color=face_c,
            edgecolor=measurement[2],
            linewidth=0.5,
            zorder=2,
        )
        ax.errorbar(
            x + offset,
            y,
            yerr=yerr,
            fmt="none",
            lw=0.5,
            color="black",
            zorder=3,
            capsize=0,
        )
        if metric == "AUPRC":
            baseline = [d["pr"]["baseline"] for d in plot_data[attribute].values()]
        elif metric == "AUROC":
            baseline = [0.5 for _ in plot_data[attribute].values()]
        else:
            baseline = None
        if baseline is not None:
            ax.scatter(
                x + offset,
                baseline,
                color="black",
                marker="x",
                s=4,
                zorder=3,
                linewidths=0.4,
            )
        x_ticks.extend((x + offset).tolist())
        x_tick_labels.extend([str(horizon) for _ in range(len(task_names))])
        horizon += 1
        offset += bin_width * 1.3
    ax.set_ylabel(metric)
    ax.set_xticks(x_ticks)
    ax.set_xticklabels(x_tick_labels, rotation=0, ha="center")
    n_horizons = len(bar_data)
    for i, task in enumerate(TASK_LABELS):
        center_x = x[i] + (n_horizons - 1) * bin_width * 1.3 / 2
        ax.text(
            center_x,
            -0.15,
            task,
            ha="center",
            va="top",
            transform=ax.get_xaxis_transform(),
        )
    ax.spines[["right", "top"]].set_visible(False)
    if metric == "O/E":
        ax.axhline(y=1.0, color="black", linestyle="--", linewidth=0.5, zorder=1)
        ax.set_ylim(0.0, 2.00)
    else:
        ax.set_ylim(0.0, 1.00)
    return fig, ax


def _legend_style(legend):
    legend.get_title().set_horizontalalignment("right")
    legend.get_frame().set_facecolor(CUSTOM_PALETTES["bg_gray"][0])
    legend.get_frame().set_alpha(0.4)


def _calibration_one_horizon(plot_data: dict, figsize: tuple, horizon: int):
    _ = set_figure_params(dpi=DPI)
    fig, ax = plt.subplots(2, 4, figsize=figsize)
    fig.subplots_adjust(hspace=0.35)
    ax = ax.flatten()
    for i, (tn, tc, tl) in enumerate(
        zip(event_metrics.TASK_NAMES, TASK_COLORS, TASK_LABELS)
    ):
        calib_data = plot_data[f"{horizon}_days"][tn]["calib"]
        sub_ax, _ = plot_one_calib(
            label=tl,
            loess=calib_data["loess_df"],
            bins=calib_data["bins_df"],
            quants=calib_data["quant_df"],
            ax=ax[i],
            color=tc,
            show_bars=True,
            show_hist=True,
            show_tick_labels=True,
            hist_log_scale=True,
            plot_diagonal=True,
            verbose=False,
        )
        sub_ax.set_title(tl)
    for sub_ax in ax:
        sub_ax.get_legend().remove()
    return fig, ax


def _calibration_other_horizons(plot_data: dict, figsize: tuple):
    _ = set_figure_params(dpi=DPI)
    fig, ax = plt.subplots(3, 3, figsize=figsize)
    ax = ax.flatten()
    fig.subplots_adjust(hspace=0.4)
    horizons = list(range(1, MAX_HORIZON))
    colors = plt.cm.plasma(np.linspace(1, 0, len(horizons) + 2))[1:-1]
    for color, horizon in zip(colors, horizons):
        for i, (tn, tl) in enumerate(zip(event_metrics.TASK_NAMES, TASK_LABELS)):
            calib_data = plot_data[f"{horizon}_days"][tn]["calib"]
            sub_ax, _ = plot_one_calib(
                label=f"{horizon} days" if horizon > 1 else "1 day",
                loess=calib_data["loess_df"],
                bins=calib_data["bins_df"],
                quants=calib_data["quant_df"],
                ax=ax[i],
                color=color,
                show_bars=False,
                show_hist=False,
                show_tick_labels=True,
                hist_log_scale=True,
                plot_diagonal=True,
                verbose=False,
            )
            sub_ax.set_title(tl)
    for sub_ax in ax:
        legend = sub_ax.legend(
            loc="best",
            title="O/E (95% CI)",
            handletextpad=0.5,
            borderaxespad=0.3,
            labelspacing=0.2,
            fancybox=False,
            frameon=True,
            edgecolor="none",
        )
        _legend_style(legend)
    return fig, ax


def _category_legend(fig, extra=None, y=0.92):
    handles = [
        Patch(facecolor=c, edgecolor="none", alpha=0.6) for _, c in CATEGORY_LEGEND
    ]
    labels = [name for name, _ in CATEGORY_LEGEND]
    if extra is not None:
        handles = [extra[0]] + handles
        labels = [extra[1]] + labels
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, y),
        ncol=len(handles),
        frameon=False,
        fontsize=LEGEND_SIZE,
        handlelength=2.0,
        columnspacing=1.6,
        handletextpad=0.6,
    )


def _rewrite_oe_legends(axes, plot_data: dict):
    for ax, task_name in zip(axes, event_metrics.TASK_NAMES):
        legend = ax.get_legend()
        if legend is None:
            continue
        labels = []
        for horizon in range(1, MAX_HORIZON):
            quants = plot_data[f"{horizon}_days"][task_name]["calib"]["quant_df"]
            name = "1 day" if horizon == 1 else f"{horizon} days"
            labels.append(
                f"{name}: {quants.loc['oe', 'raw']:.3f} "
                f"({quants.loc['oe', 'low']:.3f}–{quants.loc['oe', 'high']:.3f})"
            )
        new = ax.legend(
            legend.legend_handles,
            labels,
            loc="upper left",
            title="O/E (95% CI)",
            handletextpad=0.5,
            borderaxespad=0.3,
            labelspacing=0.2,
            fancybox=False,
            frameon=True,
            edgecolor="none",
            fontsize=LEGEND_SIZE,
            title_fontsize=LEGEND_SIZE,
        )
        _legend_style(new)


def _save_panel(fig, stem: str):
    fig.savefig(
        os.path.join(PANELS, f"{stem}.png"),
        dpi=700,
        bbox_inches="tight",
        pad_inches=0.02,
        facecolor="white",
    )
    plt.close(fig)
    print(f"{stem} -> {PANELS}")


def draw_figure6_panels(plot_data: dict):
    """Draws the four Fig. 6 panels."""
    width = cm_to_inch(18)
    bar_width = cm_to_inch(21.4)
    fig, _ = _calibration_one_horizon(
        plot_data, (width, cm_to_inch(8.2)), horizon=MAX_HORIZON
    )
    _category_legend(fig, y=0.90)
    _save_panel(fig, "fig6_a")
    fig, _ = _plot_metrics(plot_data, "O/E", (bar_width, cm_to_inch(2.3)), 0.1)
    _category_legend(fig, extra=(Line2D([], [], ls="--", color="0.3", lw=0.7), "Ideal"))
    _save_panel(fig, "fig6_b")
    fig, _ = _plot_metrics(plot_data, "AUPRC", (bar_width, cm_to_inch(2.3)), 0.1)
    _category_legend(
        fig,
        extra=(
            Line2D(
                [],
                [],
                ls="",
                marker="x",
                color="black",
                markersize=3,
                markeredgewidth=0.6,
            ),
            "Baseline",
        ),
    )
    _save_panel(fig, "fig6_c_auprc")
    fig, _ = _plot_metrics(plot_data, "AUROC", (bar_width, cm_to_inch(2.3)), 0.1)
    _save_panel(fig, "fig6_c_auroc")


def draw_supplementary_figure8(plot_data: dict):
    """Draws Supplementary Fig. 8, the calibration at one to six days."""
    fig, ax = _calibration_other_horizons(plot_data, (cm_to_inch(18), cm_to_inch(17)))
    _rewrite_oe_legends(ax, plot_data)
    for spare in ax[len(event_metrics.TASK_NAMES) :]:
        fig.delaxes(spare)
    _save_panel(fig, "supp_fig8")
    flatten(os.path.join(PANELS, "supp_fig8.png"), "SupplementaryFigure8")


def load_plot_data() -> dict:
    """Loads the plot data written by run()."""
    with open(PLOT_DATA_FILE, "rb") as f:
        return pickle.load(f)


def run():
    """Computes the intermediate results."""
    build_plot_data()


def main():
    """Draws the figure or writes the table."""
    draw_figure6_panels(load_plot_data())
    compose("Figure6")
