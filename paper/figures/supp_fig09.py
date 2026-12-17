"""Supplementary Fig. 9 and Supplementary Table 9: Monte Carlo agreement and precision"""

import os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from watcher.utils import set_figure_params, cm_to_inch, roc, pr
from watcher.utils.paletes import CUSTOM_PALETTES
from ..paths import TABLES, MAX_WORKERS, out_dir
from ..style import panel_label, save_figure
from ..analysis.event_indicators import load_indicators
from ..analysis.calibration_tables import NAMES, sort_tasks, write_table

TOLERANCE = {"auroc": 0.005, "auprc": 0.005, "o_e": 0.02}
METRICS = tuple(TOLERANCE)
SIZES = (1, 2, 4, 8, 16, 32, 64, 128)
N_SPLITS = 200
N_BOOT = 1000
BASE_SEED = 20261006
N_TRAJ = 256
HALF = N_TRAJ // 2
MC_DIR = out_dir("mc_convergence")
TASKS = [
    ("discharge", "Discharge"),
    ("death", "Death"),
    ("RBC_transfusion", "PRBC"),
    ("PLT_transfusion", "PLTC"),
    ("anti-MRSA", "anti-MRSA"),
    ("serum_sodium_<_135_mmol/L", "Na <135"),
    ("serum_potassium_<_3.5_mmol/L", "K <3.5"),
    ("neutropenia_<_500_/μL", "ANC <500"),
]
COLOURS = list(CUSTOM_PALETTES["rotation_1"]) + [CUSTOM_PALETTES["ext_skin_tone"][3]]
METRIC_LABELS = [
    ("auroc", "AUROC", 0.005),
    ("auprc", "AUPRC", 0.005),
    ("o_e", "O/E ratio", 0.02),
]


def _metrics_of(y: np.ndarray, t: np.ndarray) -> list:
    expected = y.sum()
    o_e = float(t.sum() / expected) if expected > 0 else np.nan
    if t.sum() == 0 or t.sum() == t.size:
        return [np.nan, np.nan, o_e]
    auroc = roc(y, t, n_thresholds=None, percentile=None)[2][0]
    auprc = pr(y, t, n_thresholds=None, percentile=None)[2][0]
    return [float(auroc), float(auprc), o_e]


def _agreement_cell(cell: tuple, indicator: np.ndarray, outcome: np.ndarray) -> dict:
    deltas = np.full((N_SPLITS, len(SIZES), len(METRICS)), np.nan)
    references = np.full((N_SPLITS, len(METRICS)), np.nan)
    for split in range(N_SPLITS):
        rng = np.random.default_rng(BASE_SEED + split)
        order = np.argsort(rng.random((indicator.shape[0], N_TRAJ)), axis=1)
        evaluation = np.take_along_axis(indicator, order[:, :HALF], axis=1)
        reference = np.take_along_axis(indicator, order[:, HALF:], axis=1)
        ref = _metrics_of(reference.mean(axis=1), outcome)
        references[split] = ref
        cumulative = np.cumsum(evaluation, axis=1)
        for s_index, size in enumerate(SIZES):
            got = _metrics_of(cumulative[:, size - 1] / size, outcome)
            deltas[split, s_index] = np.asarray(got) - np.asarray(ref)
    return {"cell": cell, "deltas": deltas}


def _bootstrap_cell(cell: tuple, counts: np.ndarray, outcome: np.ndarray, seed: int):
    rng = np.random.default_rng(seed)
    original = _metrics_of(counts / N_TRAJ, outcome)
    values = np.full((N_BOOT, len(METRICS)), np.nan)
    p = counts / N_TRAJ
    for b in range(N_BOOT):
        values[b] = _metrics_of(rng.binomial(N_TRAJ, p) / N_TRAJ, outcome)
    return {"cell": cell, "original": original, "values": values}


def _summarise_agreement(results: list) -> pd.DataFrame:
    rows = []
    for r in results:
        task, horizon = r["cell"]
        for m_index, metric in enumerate(METRICS):
            eps = TOLERANCE[metric]
            stats = {}
            for s_index, size in enumerate(SIZES):
                d = r["deltas"][:, s_index, m_index]
                a = np.abs(d[np.isfinite(d)])
                stats[size] = {
                    "n_defined": int(a.size),
                    "mean_abs": float(a.mean()) if a.size else np.nan,
                    "se_partition": (
                        float(a.std(ddof=1) / np.sqrt(a.size)) if a.size > 1 else np.nan
                    ),
                }
            smallest = None
            for size in sorted(SIZES, reverse=True):
                v = stats[size]["mean_abs"]
                if np.isfinite(v) and v < eps and stats[size]["n_defined"] == N_SPLITS:
                    smallest = size
                else:
                    break
            boundary = any(
                np.isfinite(stats[s]["mean_abs"])
                and (
                    abs(stats[s]["mean_abs"] - eps) <= 2 * stats[s]["se_partition"]
                    or stats[s]["se_partition"] > 0.05 * eps
                )
                for s in SIZES
                if (smallest is None or s >= smallest)
            )
            row = {
                "task": task,
                "horizon": horizon,
                "metric": metric,
                "smallest_n": smallest,
                "near_boundary": bool(boundary),
            }
            for size in SIZES:
                row[f"mean_abs_at_{size}"] = stats[size]["mean_abs"]
            rows.append(row)
    return pd.DataFrame(rows)


def _precision(cells, matrix, real):
    rows = []
    for task, horizon, ti, hi in cells:
        k = matrix[:, hi, ti, :].sum(axis=1)
        p = k / N_TRAJ
        se = np.sqrt(p * (1 - p) / N_TRAJ)
        inner = (k > 0) & (k < N_TRAJ)
        rows.append(
            {
                "task": task,
                "horizon": horizon,
                "mean_predicted": float(p.mean()),
                "share_k0": float((k == 0).mean()),
                "se_median_inner": float(np.median(se[inner])),
                "se_q1_inner": float(np.quantile(se[inner], 0.25)),
                "se_q3_inner": float(np.quantile(se[inner], 0.75)),
            }
        )
    pd.DataFrame(rows).to_csv(
        os.path.join(MC_DIR, "per_prompt_precision.csv"), index=False
    )


def _mcse(cells, matrix, real):
    with ProcessPoolExecutor(MAX_WORKERS) as executor:
        futures = [
            executor.submit(
                _bootstrap_cell,
                (t, h),
                matrix[:, hi, ti, :].sum(axis=1).astype(np.int64),
                real[:, hi, ti].astype(float),
                BASE_SEED + 100000 + 10 * ti + hi,
            )
            for t, h, ti, hi in cells
        ]
        results = [future.result() for future in futures]
    rows = []
    for r in results:
        task, horizon = r["cell"]
        for m_index, metric in enumerate(METRICS):
            rows.append(
                {
                    "task": task,
                    "horizon": horizon,
                    "metric": metric,
                    "original_256": r["original"][m_index],
                    "mcse_256": float(np.nanstd(r["values"][:, m_index], ddof=1)),
                    "bootstrap_mean": float(np.nanmean(r["values"][:, m_index])),
                }
            )
    frame = pd.DataFrame(rows)
    frame.to_csv(os.path.join(MC_DIR, "mcse_256.csv"), index=False)
    shift = (frame["original_256"] - frame["bootstrap_mean"]).groupby(frame["metric"])
    print(
        "MCSE written; bootstrap mean below the 256-trajectory value by up to "
        + ", ".join(f"{m} {v:.4f}" for m, v in shift.max().items()),
        flush=True,
    )


def _agreement(cells, matrix, real):
    with ProcessPoolExecutor(MAX_WORKERS) as executor:
        futures = [
            executor.submit(
                _agreement_cell,
                (t, h),
                matrix[:, hi, ti, :].copy(),
                real[:, hi, ti].astype(float),
            )
            for t, h, ti, hi in cells
        ]
        results = [future.result() for future in futures]
    _summarise_agreement(results).to_csv(
        os.path.join(MC_DIR, "agreement_summary.csv"), index=False
    )
    print("agreement written", flush=True)


def run_mc_convergence():
    """Writes the per-prompt precision, the Monte Carlo SE and the disjoint-half agreement."""
    tasks, horizons, matrix, real, _, dropped = load_indicators()
    print(f"{matrix.shape[0]:,} prompts, {dropped} left out", flush=True)
    cells = [
        (t, h, ti, hi) for ti, t in enumerate(tasks) for hi, h in enumerate(horizons)
    ]

    _precision(cells, matrix, real)
    _mcse(cells, matrix, real)
    _agreement(cells, matrix, real)


def _load_records() -> list:
    table = pd.read_csv(os.path.join(MC_DIR, "agreement_summary.csv"))
    records = []
    for (task, horizon), block in table.groupby(["task", "horizon"]):
        by_metric = block.set_index("metric")
        records.append(
            {
                "task": task,
                "horizon": int(horizon),
                "deltas": {
                    n: {
                        m: by_metric.loc[m, f"mean_abs_at_{n}"] for m in by_metric.index
                    }
                    for n in SIZES
                },
            }
        )
    return records


def draw_supplementary_figure9():
    """Draws the mean deviation from the disjoint reference against the number of timelines."""
    set_figure_params()
    records = _load_records()
    fig, axes = plt.subplots(
        3,
        7,
        figsize=(cm_to_inch(17.6), cm_to_inch(12)),
        sharex=True,
        sharey="row",
    )
    for row, ((key, label, tolerance), letter) in enumerate(zip(METRIC_LABELS, "abc")):
        for column, horizon in enumerate(range(1, 8)):
            ax = axes[row, column]
            cells = {r["task"]: r for r in records if r["horizon"] == horizon}
            for (task, name), colour in zip(TASKS, COLOURS):
                cell = cells.get(task)
                if cell is None:
                    continue
                sizes = sorted(cell["deltas"])
                ax.plot(
                    sizes,
                    [cell["deltas"][n][key] for n in sizes],
                    color=colour,
                    lw=0.7,
                    marker="o",
                    ms=1.2,
                    label=name,
                )
            ax.axhline(tolerance, color="0.4", lw=0.6, ls=(0, (3, 2)))
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.set_xticks([1, 8, 128])
            ax.set_xticklabels(["1", "8", "128"])
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            if row == 0:
                ax.set_title("1 day" if horizon == 1 else f"{horizon} days", fontsize=6)
            if row == 2:
                ax.set_xlabel("Timelines")
        axes[row, 0].set_ylabel(f"Mean |Δ{label}|")
        panel_label([axes[row, 0]], letter)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout(w_pad=0.4, h_pad=0.8)
    fig.legend(
        handles,
        labels,
        frameon=False,
        fontsize=5,
        loc="upper center",
        ncol=len(labels),
        handletextpad=0.3,
        columnspacing=1.2,
        borderpad=0.1,
        bbox_to_anchor=(0.5, -0.005),
    )
    fig.tight_layout()
    save_figure(fig, "SupplementaryFigure9", bbox_inches="tight")
    plt.close(fig)


def make_supplementary_table9():
    """Writes the Monte Carlo agreement and precision table."""
    a = pd.read_csv(os.path.join(MC_DIR, "agreement_summary.csv")).set_index(
        ["task", "horizon", "metric"]
    )
    b = pd.read_csv(os.path.join(MC_DIR, "mcse_256.csv")).set_index(
        ["task", "horizon", "metric"]
    )
    c = pd.read_csv(os.path.join(MC_DIR, "per_prompt_precision.csv"))

    def smallest(task, horizon, metric):
        r = a.loc[(task, horizon, metric)]
        text = (
            "not met (1–128)" if pd.isna(r["smallest_n"]) else f"{int(r['smallest_n'])}"
        )
        return text + ("*" if r["near_boundary"] else "")

    rows = []
    for _, r in c.iterrows():
        task, horizon = r["task"], int(r["horizon"])
        rows.append(
            {
                "Task": NAMES[task],
                "Horizon (days)": horizon,
                "Smallest N, AUROC": smallest(task, horizon, "auroc"),
                "Smallest N, AUPRC": smallest(task, horizon, "auprc"),
                "Smallest N, O/E": smallest(task, horizon, "o_e"),
                "MCSE at 256, AUROC": f"{b.loc[(task, horizon, 'auroc'), 'mcse_256']:.4f}",
                "MCSE at 256, AUPRC": f"{b.loc[(task, horizon, 'auprc'), 'mcse_256']:.4f}",
                "MCSE at 256, O/E": f"{b.loc[(task, horizon, 'o_e'), 'mcse_256']:.4f}",
                "Mean predicted risk (%)": f"{100 * r['mean_predicted']:.2f}",
                "Prompts with no event in 256 (%)": f"{100 * r['share_k0']:.1f}",
                "Per-prompt MCSE, prompts with an event (percentage points), median [IQR]": (
                    f"{100 * r['se_median_inner']:.2f} "
                    f"[{100 * r['se_q1_inner']:.2f}–{100 * r['se_q3_inner']:.2f}]"
                ),
            }
        )
    write_table(
        sort_tasks(pd.DataFrame(rows)), os.path.join(TABLES, "SupplementaryTable09.csv")
    )


def run():
    """Computes the intermediate results."""
    run_mc_convergence()


def main():
    """Draws the figure or writes the table."""
    draw_supplementary_figure9()
