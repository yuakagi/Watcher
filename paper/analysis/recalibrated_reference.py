"""O/E ratio that the simulation would give under each design if recalibrated within each day since admission"""

import os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from . import first_day
from . import event_metrics
from ..paths import MC_RUN, out_dir
from .random_day import N_DRAWS, BASE_SEED, MAX_WORKERS

N_BINS = 10
RESULT_PATH = os.path.join(out_dir("one_prompt/random_day"), "reference_o_e_7d.csv")
EVENTS_PATH = os.path.join(
    out_dir("one_prompt/random_day"), "events_by_day_group_7d.csv"
)
STATE = {}


def _day_group(day: np.ndarray) -> np.ndarray:
    """Groups days since admission, keeping the first week as single days."""
    return np.where(day < 7, day, 7 + 7 * ((np.minimum(day, 27) - 7) // 7))


def recalibrate(pred, actual, day, n_bins: int = N_BINS):
    """Replaces each prediction with the observed rate among prompts of the same day group and prediction bin."""
    group = _day_group(day)
    bins = np.zeros(pred.size, dtype=int)
    for g in np.unique(group):
        rows = np.flatnonzero((group == g) & (pred > 0))
        if rows.size == 0:
            continue
        ranks = pd.Series(pred[rows]).rank(method="average").to_numpy()
        bins[rows] = 1 + np.minimum((ranks - 1) * n_bins // rows.size, n_bins - 1)
    keys = pd.MultiIndex.from_arrays([group, bins])
    return pd.Series(actual).groupby(keys).transform("mean").to_numpy()


def _task(task: str) -> list:
    frame = first_day._admission_frame(STATE["data"], STATE["patient_paths"], task)
    frame = frame.sort_values(
        ["patient_number", "admission_id", "day_key"]
    ).reset_index(drop=True)
    y = frame["sim"].astype(float).to_numpy()
    t = frame["act"].astype(float).to_numpy()
    day = frame["day_key"].str[3:].astype(int).to_numpy()
    _, patient_index = np.unique(frame["patient_number"], return_inverse=True)
    admission_keys = frame["patient_number"] + "/" + frame["admission_id"]
    _, admission_start, admission_size = np.unique(
        admission_keys, return_index=True, return_counts=True
    )
    prompts_per_patient = np.bincount(patient_index)
    patient_weight = 1.0 / prompts_per_patient[patient_index]
    first_prompt = np.zeros(y.size)
    first_prompt[admission_start] = 1.0
    rng = np.random.default_rng(BASE_SEED + event_metrics.TASK_NAMES.index(task))
    draws = []
    for _ in range(N_DRAWS):
        offsets = np.floor(rng.random(admission_start.size) * admission_size)
        draws.append(
            np.bincount(admission_start + offsets.astype(int), minlength=y.size).astype(
                float
            )
        )
    predictions = {"simulation": y, "reference": recalibrate(y, t, day)}
    events = pd.Series(t).groupby(_day_group(day)).sum()
    records = [
        {"task": task, "day_group": int(g), "events": int(n)} for g, n in events.items()
    ]
    for design, weights in (
        ("full", [np.ones(y.size)]),
        ("first_day_per_admission", [first_prompt]),
        ("random_day_per_admission", draws),
        ("patient_weighted", [patient_weight]),
    ):
        record = {"task": task, "design": design}
        for name, p in predictions.items():
            record[f"o_e_{name}"] = float(
                np.mean([(w * t).sum() / (w * p).sum() for w in weights])
            )
        records.append(record)
    return records


def run():
    """Computes the intermediate results."""
    STATE["data"] = event_metrics.load_results()
    patient_list = pd.read_pickle(os.path.join(MC_RUN, "patient_list.pkl"))
    STATE["patient_paths"] = {
        index: os.path.join(MC_RUN, path)
        for index, path in patient_list["path"].items()
    }
    records = []
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        for rows in executor.map(_task, event_metrics.TASK_NAMES):
            records += rows
    frame = pd.DataFrame(records)
    events = frame.loc[frame["day_group"].notna(), ["task", "day_group", "events"]]
    events = events.astype({"day_group": int, "events": int})
    events.to_csv(EVENTS_PATH, index=False)
    table = frame.loc[frame["design"].notna()].drop(columns=["day_group", "events"])
    table.to_csv(RESULT_PATH, index=False)
    print(f"-> {RESULT_PATH}")
    print(table.round(3).to_string(index=False))
    print(events.loc[events["task"] == "death"].to_string(index=False))
