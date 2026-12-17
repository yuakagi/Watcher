"""Seven-day metrics on one random day per admission and with patient weights"""

import os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from watcher.utils.figure_utils import _thresholds_for, _roc, _pr
from . import first_day
from . import event_metrics
from ..paths import MC_RUN, out_dir

HORIZON = first_day.HORIZON
N_DRAWS = 200
N_RESAMPLING = 1000
PERCENTILE = 95
BASE_SEED = 20261201
MAX_WORKERS = min(int(os.environ.get("MAX_WORKERS", 8)), 8)
RESULT_PATH = os.path.join(
    out_dir("one_prompt/random_day"), "random_day_and_patient_weighted_7d.csv"
)
STATE = {}


def _counts(y, t, w, thresholds):
    values, inverse = np.unique(y, return_inverse=True)
    positive = np.bincount(inverse, weights=w * t, minlength=values.size)
    negative = np.bincount(inverse, weights=w * (1 - t), minlength=values.size)
    tp = np.concatenate([np.cumsum(positive[::-1])[::-1], [0.0]])
    fp = np.concatenate([np.cumsum(negative[::-1])[::-1], [0.0]])
    assert tp.size == thresholds.size
    return tp, positive.sum() - tp, negative.sum() - fp, fp


def _roc_area(tp, fn, tn, fp, epsilon: float = 1e-8) -> float:
    df = pd.DataFrame(
        {"fpr": fp / (fp + tn + epsilon), "tpr": tp / (tp + fn + epsilon)}
    )
    df = df.sort_values(["fpr", "tpr"], kind="stable")
    df["base"] = (df["fpr"] - df["fpr"].shift(1)).fillna(0)
    df["shifted tpr"] = df["tpr"].shift(1, fill_value=0)
    df["higher height"] = df[["tpr", "shifted tpr"]].max(axis=1)
    df["lower height"] = df[["tpr", "shifted tpr"]].min(axis=1)
    return (
        df["base"] * df["lower height"]
        + 0.5 * (df["base"] * (df["higher height"] - df["lower height"]))
    ).sum()


def _pr_area(tp, fn, fp) -> float:
    denom_p, denom_r = tp + fp, tp + fn
    precision = np.divide(
        tp, denom_p, out=np.full_like(tp, np.nan, dtype=float), where=denom_p > 0
    )
    recall = np.divide(
        tp, denom_r, out=np.full_like(tp, np.nan, dtype=float), where=denom_r > 0
    )
    df = pd.DataFrame({"rc": recall, "pr": precision}).dropna(subset=["rc", "pr"])
    df = df.sort_values(["rc", "pr"], ascending=[True, False], kind="stable")
    df["base"] = (df["rc"] - df["rc"].shift(1)).fillna(0)
    df["shifted pr"] = df["pr"].shift(1, fill_value=0)
    df["higher height"] = df[["pr", "shifted pr"]].max(axis=1)
    df["lower height"] = df[["pr", "shifted pr"]].min(axis=1)
    auc = (
        df["base"] * df["lower height"]
        + 0.5 * (df["base"] * (df["higher height"] - df["lower height"]))
    ).sum()
    if df["rc"].min() > 0:
        auc += df["rc"].min() * 1.0
    return auc


def metrics(y, t, w) -> tuple:
    """Gets the exact AUROC, AUPRC and O/E ratio with row weights."""
    keep = w > 0
    y, t, w = y[keep], t[keep], w[keep]
    order = y.argsort()
    y, t, w = y[order], t[order], w[order]
    thresholds = _thresholds_for(y, None)
    tp, fn, tn, fp = _counts(y, t, w, thresholds)
    return (
        _roc_area(tp, fn, tn, fp),
        _pr_area(tp, fn, fp),
        (w * t).sum() / (w * y).sum(),
    )


def _check_unweighted(y, t) -> float:
    order = y.argsort()
    ys, ts = y[order], t[order]
    thresholds = _thresholds_for(ys, None)
    reference = (_roc(ys, ts, thresholds)[2], _pr(ys, ts, thresholds)[2])
    mine = metrics(y, t, np.ones_like(y))[:2]
    return float(np.max(np.abs(np.subtract(reference, mine))))


def _interval(values: np.ndarray) -> tuple:
    lower_p = (100 - PERCENTILE) / 2
    return tuple(np.nanpercentile(values, [lower_p, 100 - lower_p], axis=0))


def _task(task: str) -> list:
    frame = first_day._admission_frame(STATE["data"], STATE["patient_paths"], task)
    frame = frame.sort_values(
        ["patient_number", "admission_id", "day_key"]
    ).reset_index(drop=True)
    y = frame["sim"].astype(float).to_numpy()
    t = frame["act"].astype(float).to_numpy()
    patients, patient_index = np.unique(frame["patient_number"], return_inverse=True)
    admission_keys = frame["patient_number"] + "/" + frame["admission_id"]
    _, admission_start, admission_size = np.unique(
        admission_keys, return_index=True, return_counts=True
    )
    admission_patient = patient_index[admission_start]
    prompts_per_patient = np.bincount(patient_index)
    seed = BASE_SEED + event_metrics.TASK_NAMES.index(task)
    rng = np.random.default_rng(seed)

    def draw_days(copies):
        repeated = np.repeat(np.arange(admission_start.size), copies)
        offsets = np.floor(rng.random(repeated.size) * admission_size[repeated])
        rows = admission_start[repeated] + offsets.astype(int)
        return np.bincount(rows, minlength=y.size).astype(float)

    single = np.ones(admission_start.size, dtype=int)
    draws = np.array([metrics(y, t, draw_days(single)) for _ in range(N_DRAWS)])
    patient_weight = 1.0 / prompts_per_patient[patient_index]
    weighted = metrics(y, t, patient_weight)
    boot_day, boot_weighted = [], []
    for _ in range(N_RESAMPLING):
        multiplicity = rng.multinomial(
            patients.size, np.full(patients.size, 1 / patients.size)
        )
        boot_day.append(metrics(y, t, draw_days(multiplicity[admission_patient])))
        boot_weighted.append(
            metrics(y, t, patient_weight * multiplicity[patient_index])
        )
    records = []
    for design, point, boot, n in (
        (
            "random_day_per_admission",
            draws.mean(axis=0),
            np.array(boot_day),
            admission_start.size,
        ),
        ("patient_weighted", np.array(weighted), np.array(boot_weighted), y.size),
    ):
        low, high = _interval(boot)
        record = {
            "task": task,
            "design": design,
            "n": int(n),
            "n_patients": int(patients.size),
        }
        for i, name in enumerate(("auroc", "auprc", "o_e")):
            record[name], record[f"{name}_low"], record[f"{name}_high"] = (
                float(point[i]),
                float(low[i]),
                float(high[i]),
            )
        if design == "random_day_per_admission":
            record["auroc_draw_sd"] = float(draws[:, 0].std(ddof=1))
        records.append(record)
    print(f"{task}: unweighted check {_check_unweighted(y, t):.2e}", flush=True)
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
    table = pd.DataFrame(records)
    table.to_csv(RESULT_PATH, index=False)
    print(f"-> {RESULT_PATH}")
    print(table.round(3).to_string(index=False))
