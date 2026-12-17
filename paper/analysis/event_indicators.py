"""Per-trajectory task indicators of every prompt"""

import os
import glob
import pickle
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import timedelta
import numpy as np
import pandas as pd
from watcher.general_params import watcher_config as config
from watcher.tasks.src.mc_all_admissions.mc_adm_evaluations import (
    ATC_RECORD_TYPES,
    TARGET_ATC_CODES,
    TARGET_LAB_CODES,
    _compute_anc,
    _extract_lab_values,
)
from ..paths import MC, MAX_WORKERS, out_dir

TIME_OF_EVAL_HOURS = 12
HORIZONS = (1, 2, 3, 4, 5, 6, 7)
TASKS = [
    "discharge",
    "death",
    "RBC_transfusion",
    "PLT_transfusion",
    "anti-MRSA",
    "serum_sodium_<_135_mmol/L",
    "serum_potassium_<_3.5_mmol/L",
    "neutropenia_<_500_/μL",
]
LAB_TASKS = {
    "serum_sodium_<_135_mmol/L": ("serum_sodium", 135.0),
    "serum_potassium_<_3.5_mmol/L": ("serum_potassium", 3.5),
}
NEUTROPENIA_THRESHOLD = 500.0
EXPECTED_TRAJECTORIES = 256
IND_DIR = out_dir("event_indicators")


def walk_prompts(shard: str):
    """Yields every prompt of one shard with its generated and real futures."""
    shard_dir = os.path.join(MC, shard)
    for patient in sorted(os.listdir(shard_dir)):
        patient_dir = os.path.join(shard_dir, patient)
        timeline_path = os.path.join(patient_dir, "full_timeline.pkl")
        if not os.path.exists(timeline_path):
            continue
        timeline = pd.read_pickle(timeline_path)
        demographic = timeline.loc[timeline[config.COL_TYPE] == 0]
        ages = timeline[config.COL_AGE]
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
            for day_file in sorted(
                f
                for f in os.listdir(admission_dir)
                if f.startswith("day") and f.endswith(".pkl")
            ):
                day_index = int(day_file[3:-4])
                eval_time = admission_age.floor("D") + timedelta(
                    days=day_index, hours=TIME_OF_EVAL_HOURS
                )
                window_end = eval_time + timedelta(days=max(HORIZONS))
                future = pd.concat(
                    [
                        demographic,
                        timeline.loc[(ages > eval_time) & (ages <= window_end)],
                    ]
                )
                sim = pd.read_pickle(os.path.join(admission_dir, day_file))
                sim = sim.loc[
                    (sim[config.COL_TYPE] == 0)
                    | (
                        (sim[config.COL_AGE] > eval_time)
                        & (sim[config.COL_AGE] <= window_end)
                    )
                ]
                if sim.empty:
                    continue
                yield patient, admission, day_index, eval_time, sim, future


def hit_positions(frame: pd.DataFrame, task: str, position: dict):
    """Gets the trajectory column and age of every row that satisfies a task."""
    empty = (np.empty(0, dtype=np.int64), np.empty(0, dtype="timedelta64[ns]"))
    if frame.empty:
        return empty
    if task == "discharge":
        sub = frame.loc[(frame[config.COL_CODE] == "[DSC]").to_numpy()]
    elif task == "death":
        sub = frame.loc[(frame[config.COL_RESULT] == "[DSC_EXP]").to_numpy()]
    elif task in TARGET_ATC_CODES:
        prefixes, n_order_days = TARGET_ATC_CODES[task]
        if n_order_days != 1:
            raise NotImplementedError(f"{task} needs orders on {n_order_days} days")
        codes = frame[config.COL_CODE]
        hit = np.zeros(len(frame), dtype=bool)
        for prefix in prefixes:
            hit |= codes.str.startswith(prefix).to_numpy()
        hit &= frame[config.COL_TYPE].isin(ATC_RECORD_TYPES).to_numpy()
        sub = frame.loc[hit]
    elif task in LAB_TASKS:
        name, threshold = LAB_TASKS[task]
        spec = TARGET_LAB_CODES[name]
        labs = _extract_lab_values(frame, spec[config.COL_CODE], spec["unit"])
        sub = labs.loc[labs["numeric"] < threshold] if not labs.empty else labs
    elif task.startswith("neutropenia"):
        ancs = _compute_anc(frame)
        sub = ancs.loc[ancs["anc"] < NEUTROPENIA_THRESHOLD] if not ancs.empty else ancs
    else:
        raise KeyError(task)
    if len(sub) == 0:
        return empty
    positions = np.fromiter(
        (position[p] for p in sub[config.COL_PID]), dtype=np.int64, count=len(sub)
    )
    return positions, sub[config.COL_AGE].to_numpy()


def _indicators_for_prompt(sim: pd.DataFrame, real_future: pd.DataFrame, eval_time):
    identifiers = pd.unique(sim[config.COL_PID])
    position = {identifier: i for i, identifier in enumerate(identifiers)}
    n_traj = len(identifiers)
    matrix = np.zeros((len(HORIZONS), len(TASKS), n_traj), dtype=bool)
    real = np.zeros((len(HORIZONS), len(TASKS)), dtype=bool)
    real_position = {p: 0 for p in pd.unique(real_future[config.COL_PID])}
    for t_index, task in enumerate(TASKS):
        positions, ages = hit_positions(sim, task, position)
        _, real_ages = hit_positions(real_future, task, real_position)
        for h_index, horizon in enumerate(HORIZONS):
            end = np.timedelta64(eval_time + timedelta(days=horizon))
            if positions.size:
                inside = positions[ages <= end]
                if inside.size:
                    matrix[h_index, t_index] = np.bincount(inside, minlength=n_traj) > 0
            if real_ages.size:
                real[h_index, t_index] = bool((real_ages <= end).any())
    return identifiers, matrix, real


def _indicator_shard(shard: str):
    rows = []
    for patient, admission, day_index, eval_time, sim, future in walk_prompts(shard):
        identifiers, matrix, real = _indicators_for_prompt(sim, future, eval_time)
        rows.append(
            {
                "patient_number": patient,
                "admission_id": admission,
                "day_index": day_index,
                "eval_window_id": f"{patient}::{admission}::day{day_index}",
                "n_trajectories": int(len(identifiers)),
                "indicators": np.packbits(matrix, axis=-1),
                "n_bits": int(matrix.shape[-1]),
                "real": real,
            }
        )
    with open(os.path.join(IND_DIR, f"shard_{shard}.pkl"), "wb") as f:
        pickle.dump(
            {"tasks": TASKS, "horizons": list(HORIZONS), "rows": rows}, f, protocol=4
        )
    return shard, len(rows)


def run_indicators():
    """Writes the boolean outcome of every trajectory, task and horizon."""
    shards = sorted(os.listdir(MC))
    total = 0
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [executor.submit(_indicator_shard, s) for s in shards]
        for future in as_completed(futures):
            total += future.result()[1]
    print(f"indicators: {len(shards)} shards, {total:,} prompts")


def load_shard_rows(folder: str) -> tuple:
    """Concatenates the rows of every shard in a folder."""
    rows = []
    payload = {}
    for path in sorted(glob.glob(os.path.join(folder, "shard_*.pkl"))):
        with open(path, "rb") as f:
            payload = pickle.load(f)
        rows += payload.pop("rows")
    return payload, rows


def load_indicators():
    """Loads the unpacked indicators of the prompts with 256 trajectories."""
    tasks = horizons = None
    blocks, reals, patients = [], [], []
    dropped = 0
    for path in sorted(glob.glob(os.path.join(IND_DIR, "shard_*.pkl"))):
        with open(path, "rb") as f:
            payload = pickle.load(f)
        tasks = payload["tasks"]
        horizons = payload["horizons"]
        for row in payload["rows"]:
            if row["n_bits"] != EXPECTED_TRAJECTORIES:
                dropped += 1
                continue
            blocks.append(
                np.unpackbits(row["indicators"], axis=-1, count=row["n_bits"]).astype(
                    bool
                )
            )
            reals.append(row["real"])
            patients.append(row["patient_number"])
        del payload
    return (
        tasks,
        horizons,
        np.asarray(blocks),
        np.asarray(reals),
        np.asarray(patients),
        dropped,
    )


def run():
    """Computes the intermediate results."""
    run_indicators()
