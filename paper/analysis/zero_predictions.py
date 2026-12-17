"""Prompts predicted at zero and continuity-corrected calibration of the eight tasks"""

import os
import numpy as np
import pandas as pd
from watcher.utils.figure_utils import _quantify_calibration
from . import event_metrics
from ..paths import out_dir

OUT_DIR = out_dir("zero_predictions")
CELLS_PATH = os.path.join(OUT_DIR, "zero_predictions_and_corrected_calibration.csv")


def _cell(data: dict, task: str, horizon: int) -> dict:
    y, t, _ = event_metrics.collect(data, task, horizon)
    zero = y == 0
    stored = event_metrics.load_cell(task, horizon)["calibration"]
    _, citl, slope, _ = _quantify_calibration(
        np.clip(y, 1e-4, 1 - 1e-4), t, n_sim=event_metrics.N_SIM
    )
    record = {
        "task": task,
        "horizon": horizon,
        "n_prompts": int(y.size),
        "n_events": int(t.sum()),
        "n_zero": int(zero.sum()),
        "share_zero": float(zero.mean()),
        "n_events_zero": int(t[zero].sum()),
        "event_rate_zero": float(t[zero].mean()) if zero.any() else np.nan,
        "event_rate_nonzero": float(t[~zero].mean()) if (~zero).any() else np.nan,
        "share_events_in_zero": float(t[zero].sum() / t.sum()) if t.sum() else np.nan,
        "citl_corrected_check": citl,
        "slope_corrected_check": slope,
    }
    for name in ("citl", "slope"):
        (
            record[f"{name}_corrected"],
            record[f"{name}_corrected_low"],
            record[f"{name}_corrected_high"],
        ) = stored[name]
    return record


def run_cells():
    """Writes the zero-prediction counts and the corrected calibration of every cell."""
    data = event_metrics.load_results()
    rows = [
        _cell(data, task, horizon)
        for task in event_metrics.TASK_NAMES
        for horizon in event_metrics.HORIZONS
    ]
    table = pd.DataFrame(rows)
    table.to_csv(CELLS_PATH, index=False)
    gap = np.abs(
        table[["citl_corrected", "slope_corrected"]].to_numpy()
        - table[["citl_corrected_check", "slope_corrected_check"]].to_numpy()
    ).max()
    print(f"cells -> {CELLS_PATH} (stored vs recomputed point estimates: {gap:.2e})")
    death = table.loc[table["task"] == "death", "share_zero"]
    print(f"death, share of prompts at zero: {death.min():.3f}-{death.max():.3f}")
    print(
        table[
            ["task", "horizon", "share_zero", "event_rate_zero", "share_events_in_zero"]
        ]
        .round(4)
        .to_string(index=False)
    )


def run():
    """Computes the intermediate results."""
    run_cells()
