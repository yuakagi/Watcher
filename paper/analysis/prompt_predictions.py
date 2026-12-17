"""Per-prompt predictions, outcomes and stratification axes"""

import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from datetime import timedelta
import numpy as np
import pandas as pd
from watcher.general_params import watcher_config as config
from ..paths import MC, MAX_WORKERS, out_dir
from .event_indicators import IND_DIR, TIME_OF_EVAL_HOURS, load_shard_rows
from . import event_metrics
from .cohort import DEPARTMENTS

SPECIALTY_LABELS = {
    "medical": "medical",
    "surgical": "surgical",
    "pediatrics": "paediatrics",
    "obgyn": "obstetrics & gynaecology",
    "er": "emergency",
    "others": "other",
}
OUT = out_dir("prompt_predictions")
COV_PATH = os.path.join(OUT, "prompt_covariates.pkl")
AXES_PATH = os.path.join(OUT, "axes.pkl")
PRED_PATH = os.path.join(OUT, "prompt_predictions.pkl")
MAX_ROWS = 2048
DEMOGRAPHIC_ROWS = 2


def _covariate_shard(shard: str) -> list:
    rows = []
    shard_dir = os.path.join(MC, shard)
    for patient in sorted(os.listdir(shard_dir)):
        patient_dir = os.path.join(shard_dir, patient)
        timeline_path = os.path.join(patient_dir, "full_timeline.pkl")
        if not os.path.exists(timeline_path):
            continue
        timeline = pd.read_pickle(timeline_path)
        timeline = timeline.sort_values(config.COL_AGE, kind="stable")
        ages = timeline[config.COL_AGE].to_numpy()
        codes = timeline[config.COL_CODE].astype(str).to_numpy()
        for admission in sorted(
            d for d in os.listdir(patient_dir) if d.startswith("admission")
        ):
            admission_dir = os.path.join(patient_dir, admission)
            info_path = os.path.join(admission_dir, "admission_info.pkl")
            if not os.path.exists(info_path):
                continue
            with open(info_path, "rb") as f:
                info = pickle.load(f)
            admission_age = info[0]
            department = info[3] if len(info) > 3 else ""
            for day_file in sorted(
                f
                for f in os.listdir(admission_dir)
                if f.startswith("day") and f.endswith(".pkl")
            ):
                day_index = int(day_file[3:-4])
                eval_time = admission_age.floor("D") + timedelta(
                    days=day_index, hours=TIME_OF_EVAL_HOURS
                )
                hi = np.searchsorted(
                    ages, pd.Timedelta(eval_time).to_timedelta64(), side="right"
                )
                rows.append(
                    {
                        "patient_number": patient,
                        "admission_id": admission,
                        "day_index": day_index,
                        "eval_window_id": f"{patient}::{admission}::day{day_index}",
                        "department": str(department),
                        "day_of_admission": day_index,
                        "n_events_history": int(hi),
                        "n_codes_history": (
                            int(pd.unique(codes[:hi]).size) if hi > 0 else 0
                        ),
                    }
                )
    return rows


def run_prompt_covariates():
    """Writes the specialty, admission day and record size of every prompt."""
    rows = []
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        for part in executor.map(_covariate_shard, sorted(os.listdir(MC))):
            rows += part
    table = pd.DataFrame(rows)
    table = table.sort_values("eval_window_id").reset_index(drop=True)
    table.to_pickle(COV_PATH)
    print(f"covariates: {len(table):,} prompts")


def _department_groups() -> dict:
    """Maps each departmental code prefix to its specialty group."""
    return {prefix: group for group, codes in DEPARTMENTS.items() for prefix in codes}


def _classify_department(code: str, mapping: dict):
    hits = [group for prefix, group in mapping.items() if code.startswith(prefix)]
    if len(hits) > 1:
        raise ValueError(f"department {code} matches {hits}")
    return hits[0] if hits else None


def run_stratification_axes():
    """Writes the specialty group and the complexity quartile of every prompt."""
    axes = pd.read_pickle(COV_PATH)
    mapping = _department_groups()
    groups = {
        code: _classify_department(code, mapping)
        for code in axes["department"].astype(str).unique()
    }
    missing = [code for code, group in groups.items() if group is None]
    if missing:
        raise ValueError(f"no specialty group for {missing}")
    axes["specialty"] = axes["department"].astype(str).map(groups).map(SPECIALTY_LABELS)
    axes["complexity_quartile"] = pd.qcut(
        axes["n_codes_history"].rank(method="first"),
        q=4,
        labels=False,
        duplicates="drop",
    )
    axes.to_pickle(AXES_PATH)
    print(f"axes: {axes['specialty'].nunique()} specialties")


def _excluded_prompts(data: dict, task: str, horizons: list) -> list:
    records = []
    for n_days in range(0, event_metrics.MAX_DAYS + 1):
        key = f"day{n_days}"
        if key not in data:
            continue
        day_key = data[key]
        reference = day_key[f"{event_metrics.HORIZONS[0]}_days_prediction"]
        last_obs = pd.Series(reference["last_observation"][task])
        dropped = (~((last_obs > timedelta(0)) | last_obs.isna())).to_numpy()
        if not dropped.any():
            continue
        patients = np.array(reference["patient_number"][task])
        values = np.stack(
            [
                np.array(
                    day_key[f"{h}_days_prediction"]["simulation_event"][task],
                    dtype=float,
                )
                for h in horizons
            ]
            + [
                np.array(
                    day_key[f"{h}_days_prediction"]["actual_event"][task], dtype=float
                )
                for h in horizons
            ],
            axis=1,
        )
        for position in np.flatnonzero(dropped):
            records.append(
                {
                    "day": n_days,
                    "patient": patients[position],
                    "vector": values[position],
                }
            )
    return records


def run_prompt_predictions(data: dict):
    """Writes the predicted proportion and outcome of every prompt, flagging those excluded in the main evaluation."""
    payload, rows = load_shard_rows(IND_DIR)
    tasks, horizons = payload["tasks"], payload["horizons"]
    ids = np.array([r["eval_window_id"] for r in rows])
    patients = np.array([r["patient_number"] for r in rows])
    n_sim = np.array([r["n_trajectories"] for r in rows], dtype=np.int32)
    counts = np.unpackbits(np.stack([r["indicators"] for r in rows]), axis=-1).sum(-1)
    y = counts.astype(np.int32) / n_sim[:, None, None]
    t = np.stack([r["real"] for r in rows])
    covariates = pd.read_pickle(COV_PATH)
    index = pd.Series(np.arange(len(ids)), index=ids)
    keep = np.ones((len(ids), len(tasks)), dtype=bool)
    for task_i, task in enumerate(tasks):
        dropped_ids = []
        for record in _excluded_prompts(data, task, horizons):
            candidates = covariates.loc[
                (covariates["patient_number"] == record["patient"])
                & (covariates["day_index"] == record["day"])
            ]
            if len(candidates) == 1:
                dropped_ids.append(candidates.iloc[0]["eval_window_id"])
                continue
            positions = index.loc[candidates["eval_window_id"]].to_numpy()
            here = np.concatenate(
                [y[positions, :, task_i], t[positions, :, task_i].astype(float)],
                axis=1,
            )
            hit = np.flatnonzero(
                np.isclose(here, record["vector"], atol=1e-9).all(axis=1)
            )
            dropped_ids.append(candidates.iloc[hit[0]]["eval_window_id"])
        if dropped_ids:
            keep[index.loc[dropped_ids].to_numpy(), task_i] = False
    with open(PRED_PATH, "wb") as f:
        pickle.dump(
            {
                "ids": ids,
                "patients": patients,
                "y": y.astype(np.float64),
                "t": t,
                "keep": keep,
                "tasks": tasks,
                "horizons": horizons,
            },
            f,
        )
    print(f"predictions: {len(ids):,} prompts, {int((~keep).sum())} dropped rows")


def run_truncation_check():
    """Writes how often the history exceeds the model's context, overall and by complexity quartile."""
    axes = pd.read_pickle(AXES_PATH)
    axes["rows"] = axes["n_events_history"] + DEMOGRAPHIC_ROWS
    axes["truncated"] = axes["rows"] > MAX_ROWS
    grouped = axes.groupby("complexity_quartile").agg(
        n=("rows", "size"),
        median_rows=("rows", "median"),
        share_truncated=("truncated", "mean"),
    )
    grouped.index = [f"Q{int(level) + 1}" for level in grouped.index]
    grouped.loc["all"] = [
        len(axes),
        axes["rows"].median(),
        axes["truncated"].mean(),
    ]
    grouped.to_csv(
        os.path.join(OUT, "truncation.csv"), index_label="complexity_quartile"
    )
    print(
        f"truncation: {100 * axes['truncated'].mean():.1f}% of prompts, "
        f"{100 * grouped.loc['Q4', 'share_truncated']:.1f}% in Q4"
    )


def load_predictions() -> dict:
    """Reads the per-prompt predictions."""
    with open(PRED_PATH, "rb") as f:
        return pickle.load(f)


def load_axes(ids: np.ndarray) -> pd.DataFrame:
    """Reads the axes in the order of the given prompts."""
    axes = pd.read_pickle(AXES_PATH).set_index("eval_window_id").loc[ids]
    return axes.reset_index()


def run():
    """Computes the intermediate results."""
    run_prompt_covariates()
    run_stratification_axes()
    run_prompt_predictions(event_metrics.load_results())
    run_truncation_check()
