"""Patient-level intervals of the eight event-prediction tasks at every horizon"""

import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from datetime import timedelta
import numpy as np
import pandas as pd
from watcher.utils import roc, pr, calib
from watcher.utils.stats_utils import cluster_bootstrap_indexes
from ..paths import MC_RUN, MAX_WORKERS, out_dir

RESULT_FILE = os.path.join(MC_RUN, "set_results", "adm_set_results.pkl")
TASK_NAMES = [
    "discharge",
    "death",
    "RBC_transfusion",
    "PLT_transfusion",
    "anti-MRSA",
    "serum_sodium_<_135_mmol/L",
    "serum_potassium_<_3.5_mmol/L",
    "neutropenia_<_500_/μL",
]
HORIZONS = list(range(1, 8))
MAX_DAYS = 30
CALIB_BINS = 10
LOESS_FRAC = 0.2
PERCENTILE = 95
N_SIM = 256
N_RESAMPLING = 500
BASE_SEED = 20260918
INTERVAL_DIR = out_dir("event_metrics/intervals")
OE_PATH = os.path.join(
    out_dir("event_metrics/oe_unsubstituted"), "oe_unsubstituted.csv"
)


def load_results() -> dict:
    """Loads the stored Monte Carlo evaluation."""
    with open(RESULT_FILE, "rb") as f:
        return pickle.load(f)


def collect(data: dict, task: str, horizon: int):
    """Collects the proportion, outcome and patient of every prompt of one cell."""
    sim, act, pid, last_obs = [], [], [], []
    for n_days in range(0, MAX_DAYS + 1):
        key = f"day{n_days}"
        if key in data:
            sub = data[key][f"{horizon}_days_prediction"]
            sim += sub["simulation_event"][task]
            act += sub["actual_event"][task]
            pid += sub["patient_number"][task]
            last_obs += sub["last_observation"][task]
    df = pd.DataFrame({"sim": sim, "act": act, "pid": pid, "lo": last_obs})
    df = df.loc[(df["lo"] > timedelta(0)) | df["lo"].isna()]
    return (
        df["sim"].astype(float).values,
        df["act"].astype(float).values,
        df["pid"].values,
    )


def cell_seed(task: str, horizon: int) -> int:
    """Gets the bootstrap seed of one cell."""
    return BASE_SEED + 1000 * horizon + TASK_NAMES.index(task)


def cell_path(task: str, horizon: int) -> str:
    """Gets the stored result of one cell."""
    safe = task.replace("/", "_").replace("<", "lt").replace(" ", "_")
    return os.path.join(INTERVAL_DIR, f"{safe}__{horizon}d.pkl")


def load_cell(task: str, horizon: int) -> dict:
    """Reads the stored result of one cell."""
    with open(cell_path(task, horizon), "rb") as f:
        return pickle.load(f)


def _unit(y, t, cluster_ids, seed: int) -> dict:
    kwargs = {
        "percentile": PERCENTILE,
        "n_resampling": N_RESAMPLING,
        "max_workers": 1,
        "cluster_ids": cluster_ids,
        "seed": seed,
    }
    fpr, tpr, auroc, _ = roc(y, t, n_thresholds=None, **kwargs)
    recalls, precisions, auprc = pr(y, t, n_thresholds=None, **kwargs)
    loess_df, bins_df, quant_df = calib(
        y,
        t,
        n_bins=CALIB_BINS,
        loess_frac=LOESS_FRAC,
        n_sim=N_SIM,
        **kwargs,
    )
    names = ["o_e", "citl", "slope", "intercept"]
    return {
        "auroc": auroc,
        "roc_curve": {"fpr": fpr, "tpr": tpr},
        "auprc": auprc,
        "pr_curve": {"recall": recalls, "precision": precisions},
        "baseline_precision": precisions[-1],
        "calibration": {
            name: tuple(quant_df.iloc[i][["raw", "low", "high"]])
            for i, name in enumerate(names)
        },
        "calib_loess": loess_df,
        "calib_bins": bins_df,
    }


def _interval_cell(task: str, horizon: int, y, t, pid):
    seed = cell_seed(task, horizon)
    record = {
        "task": task,
        "horizon": horizon,
        "n_rows": int(len(y)),
        "event_rate": float(t.mean()),
        **_unit(y, t, pid, seed),
    }
    row = _unit(y, t, None, seed)
    record["row_level"] = {k: row[k] for k in ("auroc", "auprc", "calibration")}
    with open(cell_path(task, horizon), "wb") as f:
        pickle.dump(record, f)
    return task, horizon, record["auroc"][0]


def run_intervals(data: dict):
    """Writes AUROC, AUPRC and calibration with patient-level intervals per cell."""
    jobs = [
        (task, horizon, *collect(data, task, horizon))
        for horizon in HORIZONS
        for task in TASK_NAMES
    ]
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [executor.submit(_interval_cell, *job) for job in jobs]
        for future in futures:
            task, horizon, auroc = future.result()
            print(f"{task} / {horizon}d: AUROC {auroc:.4f}", flush=True)


def _ratio(t: np.ndarray, y: np.ndarray):
    expected = y.sum()
    return float(t.sum() / expected) if expected > 0 else np.nan


def run_oe_unsubstituted(data: dict):
    """Writes the O/E ratio with no floor on the predictions, per cell."""
    rows = []
    for task in TASK_NAMES:
        for horizon in HORIZONS:
            y, t, pid = collect(data, task, horizon)
            boot = np.asarray(
                [
                    _ratio(t[index], y[index])
                    for index in cluster_bootstrap_indexes(
                        y.size,
                        cluster_ids=pid,
                        n_resampling=N_RESAMPLING,
                        seed=cell_seed(task, horizon),
                    )
                ],
                dtype=float,
            )
            lower_p = (100 - PERCENTILE) / 2
            low, high = np.nanpercentile(boot, [lower_p, 100 - lower_p])
            rows.append(
                {
                    "task": task,
                    "horizon": horizon,
                    "o_e": _ratio(t, y),
                    "o_e_low": float(low),
                    "o_e_high": float(high),
                }
            )
    pd.DataFrame(rows).to_csv(OE_PATH, index=False)
    print(f"O/E unsubstituted -> {OE_PATH}")


def run_interval_widths():
    """Writes the patient-level over prompt-level interval width of every cell and metric."""
    rows = []
    for task in TASK_NAMES:
        for horizon in HORIZONS:
            cell = load_cell(task, horizon)
            row = cell["row_level"]
            for name in ("auroc", "auprc", "o_e", "citl", "slope"):
                if name in ("auroc", "auprc"):
                    patient, prompt = cell[name], row[name]
                else:
                    patient = cell["calibration"][name]
                    prompt = row["calibration"][name]
                width = prompt[2] - prompt[1]
                rows.append(
                    {
                        "task": task,
                        "horizon": horizon,
                        "metric": name,
                        "widening": (
                            (patient[2] - patient[1]) / width if width > 0 else np.nan
                        ),
                    }
                )
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(INTERVAL_DIR, "interval_widths.csv"), index=False)
    widening = table["widening"].replace([np.inf, -np.inf], np.nan).dropna()
    print(
        f"interval widths: {len(widening)} cells, patient-level "
        f"{widening.median():.2f}x prompt-level "
        f"({widening.min():.2f}-{widening.max():.2f})"
    )


def run():
    """Computes the intermediate results."""
    data = load_results()
    run_oe_unsubstituted(data)
    run_intervals(data)
    run_interval_widths()
