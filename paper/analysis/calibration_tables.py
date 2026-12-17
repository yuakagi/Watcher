"""Calibration hierarchy and design effect of the event predictions"""

import os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from watcher.utils import calib
from ..paths import TABLES, MAX_WORKERS, out_dir
from .prompt_predictions import load_predictions
from . import event_metrics

TASK_ORDER = [
    "Discharge",
    "In-hospital death",
    "PRBC transfusion",
    "PLTC transfusion",
    "Anti-MRSA agent",
    "Hyponatremia",
    "Hypokalemia",
    "Neutropenia",
]
NAMES = {
    "discharge": "Discharge",
    "death": "In-hospital death",
    "RBC_transfusion": "PRBC transfusion",
    "PLT_transfusion": "PLTC transfusion",
    "anti-MRSA": "Anti-MRSA agent",
    "serum_sodium_<_135_mmol/L": "Hyponatremia",
    "serum_potassium_<_3.5_mmol/L": "Hypokalemia",
    "neutropenia_<_500_/μL": "Neutropenia",
}
CALIBRATION_SEED = 20260920
DEFF_BOOT = 2000
DEFF_SEED = 20261023
CALIBRATION_PATH = os.path.join(
    out_dir("calibration_hierarchy"), "resolved_calibration.csv"
)
DEFF_PATH = os.path.join(out_dir("design_effect"), "design_effect_bootstrap.csv")


def ci(x, lo, hi, d=3) -> str:
    """Formats a value with its interval."""
    if pd.isna(x):
        return ""
    return f"{x:.{d}f} ({lo:.{d}f} to {hi:.{d}f})"


def sort_tasks(frame: pd.DataFrame) -> pd.DataFrame:
    """Orders the rows by task and horizon."""
    frame["_o"] = frame["Task"].map({t: i for i, t in enumerate(TASK_ORDER)})
    return frame.sort_values(["_o", "Horizon (days)"]).drop(columns="_o")


def write_table(frame: pd.DataFrame, path: str):
    """Writes a submission table."""
    frame.to_csv(path, index=False, lineterminator="\r\n")
    print(f"{os.path.basename(path)}: {len(frame)} rows")


def _calibration_cell(task: str, horizon: int, y, t, pid) -> dict:
    resolved = np.rint(y * event_metrics.N_SIM).astype(int) >= 1
    _, _, quant_df = calib(
        y[resolved],
        t[resolved],
        n_bins=event_metrics.CALIB_BINS,
        loess_frac=event_metrics.LOESS_FRAC,
        percentile=event_metrics.PERCENTILE,
        n_resampling=event_metrics.N_RESAMPLING,
        max_workers=1,
        n_sim=None,
        cluster_ids=pid[resolved],
        seed=CALIBRATION_SEED + 1000 * horizon + event_metrics.TASK_NAMES.index(task),
    )
    record = {"task": task, "horizon": horizon, "n_resolved": int(resolved.sum())}
    for i, name in ((1, "citl"), (2, "slope")):
        record[name], record[f"{name}_low"], record[f"{name}_high"] = quant_df.iloc[i][
            ["raw", "low", "high"]
        ]
    return record


def run_calibration_hierarchy(data: dict):
    """Writes calibration-in-the-large and the slope among the prompts with a simulated event."""
    jobs = [
        (task, horizon, *event_metrics.collect(data, task, horizon))
        for task in event_metrics.TASK_NAMES
        for horizon in event_metrics.HORIZONS
    ]
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        rows = [
            f.result()
            for f in [executor.submit(_calibration_cell, *job) for job in jobs]
        ]
    pd.DataFrame(rows).to_csv(CALIBRATION_PATH, index=False)
    print(f"calibration -> {CALIBRATION_PATH}")


def run_deff_bootstrap():
    """Writes the design effect of each event rate from patient-level bootstrap weights."""
    predictions = load_predictions()
    names, index_all = np.unique(predictions["patients"], return_inverse=True)
    rng = np.random.default_rng(DEFF_SEED)
    weights = np.stack(
        [
            rng.multinomial(names.size, np.full(names.size, 1 / names.size))
            for _ in range(DEFF_BOOT)
        ]
    )
    rows = []
    for task_i, task in enumerate(predictions["tasks"]):
        keep = predictions["keep"][:, task_i]
        index = index_all[keep]
        counts = np.bincount(index, minlength=names.size).astype(float)
        for horizon_i, horizon in enumerate(predictions["horizons"]):
            t = predictions["t"][keep, horizon_i, task_i].astype(float)
            events = np.bincount(index, weights=t, minlength=names.size)
            n, k = counts.sum(), events.sum()
            p = k / n
            rates = (weights @ events) / (weights @ counts)
            deff = rates.var(ddof=1) / (p * (1 - p) / n)
            rows.append(
                {
                    "task": task,
                    "horizon": horizon,
                    "n_events": int(k),
                    "deff": deff,
                    "n_eff": n / deff,
                }
            )
    pd.DataFrame(rows).to_csv(DEFF_PATH, index=False)
    print(f"design effect -> {DEFF_PATH}")


def run_deff_trend():
    """Writes whether the design effect rises with the horizon for every task."""
    d = pd.read_csv(DEFF_PATH)
    rising = d.groupby("task", sort=False)["deff"].apply(
        lambda v: bool(np.all(np.diff(v.to_numpy()) > 0))
    )
    rising.rename("rises_with_horizon").to_csv(
        os.path.join(out_dir("design_effect"), "deff_trend.csv")
    )
    print(
        f"design effect rises with the horizon for {int(rising.sum())}/{len(rising)} tasks"
    )


def calibration_table() -> pd.DataFrame:
    """Gets the calibration hierarchy of every task and horizon."""
    raw = pd.read_csv(event_metrics.OE_PATH).set_index(["task", "horizon"])
    resolved = pd.read_csv(CALIBRATION_PATH).set_index(["task", "horizon"])
    rows = []
    for task in event_metrics.TASK_NAMES:
        for horizon in event_metrics.HORIZONS:
            o, c = raw.loc[(task, horizon)], resolved.loc[(task, horizon)]
            rows.append(
                {
                    "Task": NAMES[task],
                    "Horizon (days)": horizon,
                    "Event rate": f"{event_metrics.load_cell(task, horizon)['event_rate']:.4f}",
                    "O/E ratio (95% CI), all prompts": ci(
                        o["o_e"], o["o_e_low"], o["o_e_high"]
                    ),
                    "Prompts with at least one simulated event": f"{int(c['n_resolved']):,}",
                    "Calibration-in-the-large (95% CI)": ci(
                        c["citl"], c["citl_low"], c["citl_high"]
                    ),
                    "Calibration slope (95% CI)": ci(
                        c["slope"], c["slope_low"], c["slope_high"]
                    ),
                }
            )
    return sort_tasks(pd.DataFrame(rows))


def make_supplementary_table8():
    """Writes the design effect table."""
    d = pd.read_csv(DEFF_PATH)
    out = pd.DataFrame(
        {
            "Task": d["task"].map(NAMES),
            "Horizon (days)": d["horizon"],
            "Event-positive prompts": d["n_events"],
            "Design effect": d["deff"].map(lambda v: f"{v:.2f}"),
            "Effective sample size": d["n_eff"].round(0).astype(int),
        }
    )
    write_table(out, os.path.join(TABLES, "SupplementaryTable08.csv"))


def run():
    """Computes the intermediate results."""
    run_calibration_hierarchy(event_metrics.load_results())
    run_deff_bootstrap()
    run_deff_trend()
