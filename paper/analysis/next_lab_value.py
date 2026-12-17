"""Next observed laboratory value: the simulator against the value available at the prompt"""

import os
import glob
import json
import pickle
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import timedelta
import numpy as np
import pandas as pd
from watcher.general_params import watcher_config as config
from watcher.tasks.src.mc_all_admissions.general_ivds import GENERAL_IVDS
from watcher.tasks.src.mc_all_admissions.mc_adm_evaluations import (
    _extract_lab_values,
)
from watcher.utils import extract_numeric_from_text
from .code_brier import availability
from ..paths import MC, MAX_WORKERS, out_dir

PANEL = [
    "whole blood hemoglobin",
    "whole blood white blood cell count",
    "whole blood platelet count",
    "serum sodium",
    "serum potassium",
    "serum chloride",
    "serum creatinine",
    "serum urea nitrogen",
    "serum albumin",
    "serum total bilirubin",
    "serum C-reactive protein",
    "plasma glucose",
    "serum total calcium",
    "serum magnesium",
    "serum phosphate",
    "serum AST",
    "serum ALT",
    "serum ALP",
    "plasma PT (INR)",
    "plasma APTT",
]
TIME_OF_EVAL_HOURS = 12
HORIZONS = (1, 2, 3, 4, 5, 6, 7)
MAX_HORIZON = max(HORIZONS)
CARRY_BACK_DAYS = 7
N_RESAMPLING = 1000
SEED = 20261008
DAY = np.timedelta64(1, "D")
T_LAB = config.RECORD_TYPE_NUMBERS[config.LAB_R]
PANEL_PATH = os.path.join(out_dir("next_lab_value/panel"), "panel.json")
NEXT_VALUE_DIR = out_dir("next_lab_value/next_values")
CARRY_PATH = os.path.join(out_dir("next_lab_value/carry"), "carry.pkl")
LAB_ERROR = os.path.join(
    out_dir("next_lab_value/error"), "lab_error_available_carry.csv"
)
AVAILABILITY = {}


def _scan_shard(shard: str, codes: set) -> dict:
    """Collects the unit strings and values of the panel in the real timelines."""
    merged = {}
    shard_dir = os.path.join(MC, shard)
    for patient in sorted(os.listdir(shard_dir)):
        path = os.path.join(shard_dir, patient, "full_timeline.pkl")
        if not os.path.exists(path):
            continue
        timeline = pd.read_pickle(path)
        subset = timeline.loc[timeline[config.COL_CODE].astype(str).isin(codes)]
        if subset.empty:
            continue
        results = subset[config.COL_RESULT].astype(str)
        numbers = extract_numeric_from_text(results)
        for code, text, value in zip(
            subset[config.COL_CODE].astype(str), results, numbers
        ):
            unit = text.split(" ", 1)[1] if " " in text else ""
            record = merged.setdefault(code, {"units": Counter(), "values": []})
            record["units"][unit] += 1
            if np.isfinite(value):
                record["values"].append(float(value))
    return merged


def build_lab_panel():
    """Fixes the unit string and the interquartile range of each analyte."""
    codes = {GENERAL_IVDS[name]: name for name in PANEL}
    shards = sorted(os.listdir(MC))
    merged = {}
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        for part in executor.map(_scan_shard, shards, [set(codes)] * len(shards)):
            for code, record in part.items():
                into = merged.setdefault(code, {"units": Counter(), "values": []})
                into["units"].update(record["units"])
                into["values"] += record["values"]
    panel = []
    for code, name in codes.items():
        record = merged.get(code)
        if record is None or not record["values"]:
            continue
        values = np.asarray(record["values"])
        unit, unit_count = record["units"].most_common(1)[0]
        q1, median, q3 = np.quantile(values, [0.25, 0.5, 0.75])
        panel.append(
            {
                "name": name,
                "code": code,
                "unit": unit,
                "unit_share": unit_count / sum(record["units"].values()),
                "n_results": int(values.size),
                "q1": float(q1),
                "median": float(median),
                "q3": float(q3),
                "iqr": float(q3 - q1),
            }
        )
    pd.DataFrame(panel).to_csv(
        os.path.join(os.path.dirname(PANEL_PATH), "panel.csv"), index=False
    )
    with open(PANEL_PATH, "w") as f:
        json.dump(panel, f, indent=2)
    print(f"lab panel: {len(panel)} analytes")


def _load_panel() -> list:
    """Loads the analyte panel."""
    with open(PANEL_PATH) as f:
        return json.load(f)


def _values_by_trajectory(frame, code, unit, eval_time) -> dict:
    """Gets every result of one analyte by trajectory, in days after the prompt."""
    if frame.empty:
        return {}
    subset = _extract_lab_values(frame, code, unit)
    if len(subset) == 0:
        return {}
    days = (
        (subset[config.COL_AGE].to_numpy() - np.timedelta64(eval_time)) / DAY
    ).astype(np.float64)
    out = {}
    for trajectory, group in pd.DataFrame(
        {
            "pid": subset[config.COL_PID].to_numpy(),
            "day": days,
            "value": subset["numeric"].to_numpy(),
        }
    ).groupby("pid", sort=False):
        group = group.sort_values("day", kind="stable")
        out[trajectory] = (group["day"].to_numpy(), group["value"].to_numpy())
    return out


def _next_values(sim, future, eval_time, panel) -> dict:
    """Gets the real next value and the median first generated value per horizon."""
    labs = {}
    for entry in panel:
        name, code, unit = entry["name"], entry["code"], entry["unit"]
        real_series = next(
            iter(_values_by_trajectory(future, code, unit, eval_time).values()), None
        )
        if real_series is None:
            continue
        simulated = _values_by_trajectory(sim, code, unit, eval_time)
        per_horizon = {}
        for horizon in HORIZONS:
            inside = real_series[0] <= horizon
            if not inside.any():
                continue
            firsts = []
            for days, values in simulated.values():
                mask = days <= horizon
                if mask.any():
                    firsts.append(float(values[np.argmax(mask)]))
            per_horizon[horizon] = (
                float(real_series[1][np.argmax(inside)]),
                float(np.median(firsts)) if firsts else np.nan,
            )
        if per_horizon:
            labs[name] = per_horizon
    return labs


def _prompts(patient_dir: str):
    """Yields the admission, day index and prompt time of every prompt of a patient."""
    for admission in sorted(
        d for d in os.listdir(patient_dir) if d.startswith("admission")
    ):
        admission_dir = os.path.join(patient_dir, admission)
        info_path = os.path.join(admission_dir, "admission_info.pkl")
        if not os.path.exists(info_path):
            continue
        with open(info_path, "rb") as f:
            admission_age = pickle.load(f)[0]
        for day_file in sorted(
            f
            for f in os.listdir(admission_dir)
            if f.startswith("day") and f.endswith(".pkl")
        ):
            day_index = int(day_file[3:-4])
            eval_time = admission_age.floor("D") + timedelta(
                days=day_index, hours=TIME_OF_EVAL_HOURS
            )
            yield admission, day_index, eval_time, os.path.join(admission_dir, day_file)


def _shard_next_values(shard: str) -> int:
    """Collects the next values of every prompt of one shard."""
    panel = _load_panel()
    rows = []
    shard_dir = os.path.join(MC, shard)
    for patient in sorted(os.listdir(shard_dir)):
        patient_dir = os.path.join(shard_dir, patient)
        timeline_path = os.path.join(patient_dir, "full_timeline.pkl")
        if not os.path.exists(timeline_path):
            continue
        timeline = pd.read_pickle(timeline_path)
        ages = timeline[config.COL_AGE]
        for admission, day_index, eval_time, day_path in _prompts(patient_dir):
            window_end = eval_time + timedelta(days=MAX_HORIZON)
            future = timeline.loc[(ages > eval_time) & (ages <= window_end)]
            sim = pd.read_pickle(day_path)
            sim = sim.loc[
                (sim[config.COL_TYPE] == 0)
                | (
                    (sim[config.COL_AGE] > eval_time)
                    & (sim[config.COL_AGE] <= window_end)
                )
            ]
            if sim.empty:
                continue
            rows.append(
                {
                    "patient_number": patient,
                    "eval_window_id": f"{patient}::{admission}::day{day_index}",
                    "labs": _next_values(sim, future, eval_time, panel),
                }
            )
    with open(os.path.join(NEXT_VALUE_DIR, f"shard_{shard}.pkl"), "wb") as f:
        pickle.dump(rows, f, protocol=4)
    return len(rows)


def run_next_values():
    """Collects the real next value and the simulator estimate of every prompt."""
    shards = sorted(os.listdir(MC))
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        n_rows = sum(executor.map(_shard_next_values, shards))
    print(f"next values: {n_rows:,} prompts")


def _shard_carry(shard: str) -> dict:
    """Gets, per prompt and analyte, the last value available in the 7 days before it."""
    panel = _load_panel()
    out = {}
    shard_dir = os.path.join(MC, shard)
    for patient in sorted(os.listdir(shard_dir)):
        patient_dir = os.path.join(shard_dir, patient)
        path = os.path.join(patient_dir, "full_timeline.pkl")
        if not os.path.exists(path):
            continue
        timeline = pd.read_pickle(path).sort_values(config.COL_AGE, kind="stable")
        pid = timeline[config.COL_PID].iloc[0]
        labs = timeline.loc[timeline[config.COL_TYPE] == T_LAB]
        known = AVAILABILITY.get(pid)
        fallback = labs[config.COL_AGE]
        reported = (
            labs[config.COL_AGE].map(known).fillna(fallback)
            if known is not None
            else fallback
        )
        timeline = timeline.copy()
        timeline["reported"] = timeline[config.COL_AGE]
        timeline.loc[labs.index, "reported"] = reported
        ages = timeline[config.COL_AGE]
        for admission, day_index, eval_time, _ in _prompts(patient_dir):
            tail = timeline.loc[
                (ages <= eval_time)
                & (ages > eval_time - timedelta(days=CARRY_BACK_DAYS))
                & (timeline["reported"] <= eval_time)
            ]
            carried = {}
            for entry in panel:
                series = next(
                    iter(
                        _values_by_trajectory(
                            tail, entry["code"], entry["unit"], eval_time
                        ).values()
                    ),
                    None,
                )
                if series is not None:
                    carried[entry["name"]] = (
                        float(series[1][-1]),
                        float(-series[0][-1]),
                    )
            out[f"{patient}::{admission}::day{day_index}"] = carried
    return out


def run_available_carry():
    """Gets the carry-forward value available at every prompt."""
    avail = availability()
    AVAILABILITY.update({pid: s.droplevel(0) for pid, s in avail.groupby(level=0)})
    carried = {}
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        for part in executor.map(_shard_carry, sorted(os.listdir(MC))):
            carried.update(part)
    with open(CARRY_PATH, "wb") as f:
        pickle.dump(carried, f)
    print(f"carry: {len(carried):,} prompts")


def _interval(draws: np.ndarray) -> list:
    """Gets the 95% percentile interval."""
    return [float(x) for x in np.nanpercentile(draws, [2.5, 97.5])]


def run_lab_error_summary():
    """Summarises the next-value error of both estimates with patient-level intervals."""
    with open(CARRY_PATH, "rb") as f:
        carried = pickle.load(f)
    scales = {e["name"]: e["iqr"] for e in _load_panel()}
    lab_rows, all_patients = [], set()
    for path in sorted(glob.glob(os.path.join(NEXT_VALUE_DIR, "shard_*.pkl"))):
        with open(path, "rb") as f:
            rows = pickle.load(f)
        for row in rows:
            patient = row["patient_number"]
            all_patients.add(patient)
            carry = carried[row["eval_window_id"]]
            for name, per_horizon in row["labs"].items():
                c = carry.get(name, (np.nan, np.nan))[0]
                for horizon, (real, model) in per_horizon.items():
                    lab_rows.append(
                        {
                            "patient": patient,
                            "analyte": name,
                            "horizon": horizon,
                            "model_error": abs(model - real) / scales[name],
                            "carry_error": abs(c - real) / scales[name],
                        }
                    )
    labs = pd.DataFrame(lab_rows)
    patients = np.array(sorted(all_patients))
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, patients.size, size=(N_RESAMPLING, patients.size))
    out = []
    for (analyte, horizon), group in labs.groupby(["analyte", "horizon"]):
        both = group.loc[group["model_error"].notna() & group["carry_error"].notna()]
        index = np.searchsorted(patients, both["patient"].to_numpy())
        n = np.bincount(index, minlength=patients.size).astype(float)
        sums = {
            k: np.bincount(index, weights=both[k].to_numpy(), minlength=patients.size)
            for k in ("model_error", "carry_error")
        }
        rep = {k: s[draws].sum(1) / n[draws].sum(1) for k, s in sums.items()}
        out.append(
            {
                "analyte": analyte,
                "horizon": horizon,
                "n_real": int(len(group)),
                "n_comparable": int(len(both)),
                "share_comparable": len(both) / len(group),
                "n_patients_comparable": int(both["patient"].nunique()),
                "model_error": both["model_error"].mean(),
                "model_ci": _interval(rep["model_error"]),
                "carry_error": both["carry_error"].mean(),
                "carry_ci": _interval(rep["carry_error"]),
                "difference": both["model_error"].mean() - both["carry_error"].mean(),
                "difference_ci": _interval(rep["model_error"] - rep["carry_error"]),
            }
        )
    pd.DataFrame(out).to_csv(LAB_ERROR, index=False)
    print(f"lab error -> {LAB_ERROR}")


def run():
    """Computes the intermediate results."""
    build_lab_panel()
    run_next_values()
    run_available_carry()
    run_lab_error_summary()
