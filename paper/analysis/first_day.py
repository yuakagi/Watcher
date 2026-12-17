"""One prompt per admission or per patient: the first evaluation day"""

import os
import itertools
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
from watcher.utils import roc, pr
from watcher.utils.paletes import CUSTOM_PALETTES
from ..paths import MC_RUN, MAX_WORKERS, out_dir
from . import event_metrics

HORIZON = 7
N_RESAMPLING_AREA = 1000
N_RESAMPLING_OE = 500
PERCENTILE = 95
FIRST_DAY_PATH = os.path.join(out_dir("one_prompt/first_day"), "first_day_7d.csv")
TASK_ORDER = [
    "Discharge",
    "Death",
    "PRBC",
    "PLTC",
    "anti-MRSA",
    "Na <135",
    "K <3.5",
    "ANC <500",
]
RAW_TO_LABEL = {
    "discharge": "Discharge",
    "death": "Death",
    "RBC_transfusion": "PRBC",
    "PLT_transfusion": "PLTC",
    "anti-MRSA": "anti-MRSA",
    "serum_sodium_<_135_mmol/L": "Na <135",
    "serum_potassium_<_3.5_mmol/L": "K <3.5",
    "neutropenia_<_500_/μL": "ANC <500",
}
ARMS = [
    ("full", "Primary analysis, all 103,579 prompts (as in Fig. 6)", "ac_blue", "o"),
    (
        "first_day_per_admission",
        "First day of each admission (11,717)",
        "ext_purple",
        "s",
    ),
    (
        "first_day_per_patient",
        "First day of each patient’s first admission (7,919)",
        "ext_orange",
        "^",
    ),
]
STATE = {}


def _admissions_holding(patient_dir: str, day_key: str) -> list:
    if not os.path.isdir(patient_dir):
        return []
    return [
        a
        for a in os.listdir(patient_dir)
        if a.startswith("admission")
        and os.path.exists(os.path.join(patient_dir, a, f"{day_key}.pkl"))
    ]


def _admission_frame(data: dict, patient_paths: dict, task: str) -> pd.DataFrame:
    rows, sim, act, pid, last_obs = [], [], [], [], []
    for n_days in range(0, event_metrics.MAX_DAYS + 1):
        day_key = f"day{n_days}"
        if day_key not in data:
            continue
        sub = data[day_key][f"{HORIZON}_days_prediction"]
        for patient, group in itertools.groupby(sub["patient_number"][task]):
            run_length = len(list(group))
            holding = _admissions_holding(patient_paths.get(patient, ""), day_key)
            if len(holding) != run_length:
                holding = holding + [None] * run_length
            rows += [(day_key, holding[offset]) for offset in range(run_length)]
        sim += sub["simulation_event"][task]
        act += sub["actual_event"][task]
        pid += sub["patient_number"][task]
        last_obs += sub["last_observation"][task]
    frame = pd.DataFrame(
        {
            "sim": sim,
            "act": act,
            "patient_number": pid,
            "lo": last_obs,
            "admission_id": [r[1] for r in rows],
            "day_key": [r[0] for r in rows],
        }
    )
    return frame.loc[(frame["lo"] > pd.Timedelta(0)) | frame["lo"].isna()].reset_index(
        drop=True
    )


def _o_e_interval(y, t, patients, seed: int):
    expected = y.sum()
    raw = t.sum() / expected if expected > 0 else np.nan
    _, inverse = np.unique(patients, return_inverse=True)
    n_patients = inverse.max() + 1
    by_patient_t = np.bincount(inverse, weights=t, minlength=n_patients)
    by_patient_y = np.bincount(inverse, weights=y, minlength=n_patients)
    rng = np.random.default_rng(seed)
    picked = rng.integers(0, n_patients, size=(N_RESAMPLING_OE, n_patients))
    numerators = by_patient_t[picked].sum(axis=1)
    denominators = by_patient_y[picked].sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        drawn = np.where(denominators > 0, numerators / denominators, np.nan)
    low, high = np.nanpercentile(
        drawn, [(100 - PERCENTILE) / 2, 100 - (100 - PERCENTILE) / 2]
    )
    return float(raw), float(low), float(high)


def _first_day_task(task: str) -> list:
    frame = _admission_frame(STATE["data"], STATE["patient_paths"], task)
    seed = event_metrics.BASE_SEED + 7 * HORIZON + event_metrics.TASK_NAMES.index(task)
    records = []
    whole = _o_e_interval(
        frame["sim"].astype(float).to_numpy(),
        frame["act"].astype(float).to_numpy(),
        frame["patient_number"].to_numpy(),
        seed,
    )
    records.append(
        {
            "task": task,
            "design": "whole_set",
            **dict(zip(("o_e", "o_e_low", "o_e_high"), whole)),
        }
    )
    frame["day"] = frame["day_key"].str[3:].astype(int)
    frame["admission_number"] = (
        frame["admission_id"].str.extract(r"(\d+)$")[0].astype(float)
    )
    first_of_admission = frame.loc[
        frame.groupby(["patient_number", "admission_id"], dropna=False)["day"].idxmin()
    ]
    ordered = first_of_admission.sort_values(
        ["patient_number", "admission_number", "day"]
    )
    first_of_patient = ordered.groupby("patient_number", sort=False).head(1)
    for design, subset in (
        ("first_day_per_admission", first_of_admission),
        ("first_day_per_patient", first_of_patient),
    ):
        y = subset["sim"].astype(float).to_numpy()
        t = subset["act"].astype(float).to_numpy()
        ids = subset["patient_number"].to_numpy()
        kwargs = {
            "n_thresholds": None,
            "percentile": PERCENTILE,
            "n_resampling": N_RESAMPLING_AREA,
            "max_workers": 1,
            "cluster_ids": ids,
            "seed": seed,
        }
        _, _, auroc, _ = roc(y, t, **kwargs)
        _, _, auprc = pr(y, t, **kwargs)
        record = {
            "task": task,
            "design": design,
            "n": int(len(subset)),
            "first_day_share_day0": float((subset["day"] == 0).mean()),
        }
        for name, values in (
            ("auroc", auroc),
            ("auprc", auprc),
            ("o_e", _o_e_interval(y, t, ids, seed)),
        ):
            record[name], record[f"{name}_low"], record[f"{name}_high"] = (
                float(v) for v in values
            )
        records.append(record)
    return records


def run_first_day(data: dict):
    """Writes the seven-day metrics on the first evaluation day of each admission and patient."""
    patient_list = pd.read_pickle(os.path.join(MC_RUN, "patient_list.pkl"))
    STATE["data"] = data
    STATE["patient_paths"] = {
        index: os.path.join(MC_RUN, path)
        for index, path in patient_list["path"].items()
    }
    records = []
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        for rows in executor.map(_first_day_task, event_metrics.TASK_NAMES):
            records += rows
    pd.DataFrame(records).to_csv(FIRST_DAY_PATH, index=False)
    print(f"first day -> {FIRST_DAY_PATH}")


def _palette(name, index=0):
    return CUSTOM_PALETTES[name][index]


def _arm_rows() -> dict:
    table = pd.read_csv(FIRST_DAY_PATH)
    table["task_label"] = table["task"].map(RAW_TO_LABEL)
    rows = {"auroc": {}, "auprc": {}, "o_e": {}}
    full = {}
    for task in event_metrics.TASK_NAMES:
        cell = event_metrics.load_cell(task, HORIZON)
        full[RAW_TO_LABEL[task]] = cell
    for metric in ("auroc", "auprc"):
        rows[metric]["full"] = pd.DataFrame(
            {
                "value": {k: v[metric][0] for k, v in full.items()},
                "low": {k: v[metric][1] for k, v in full.items()},
                "high": {k: v[metric][2] for k, v in full.items()},
            }
        )
    for design in ("whole_set", "first_day_per_admission", "first_day_per_patient"):
        block = table.loc[table["design"] == design].set_index("task_label")
        for metric in ("auroc", "auprc", "o_e"):
            if design == "whole_set" and metric != "o_e":
                continue
            key = "full" if design == "whole_set" else design
            rows[metric][key] = pd.DataFrame(
                {
                    "value": block[metric],
                    "low": block[f"{metric}_low"],
                    "high": block[f"{metric}_high"],
                }
            )
    return rows


def run_first_day_summary():
    """Writes the median AUROC interval width of each design and the share of first days on day 0."""
    table = pd.read_csv(FIRST_DAY_PATH)
    table = table.loc[table["design"] != "whole_set"]
    widths = {"full": [], **{d: [] for d in table["design"].unique()}}
    for task in event_metrics.TASK_NAMES:
        auroc = event_metrics.load_cell(task, HORIZON)["auroc"]
        widths["full"].append(auroc[2] - auroc[1])
    for design, block in table.groupby("design"):
        widths[design] = (block["auroc_high"] - block["auroc_low"]).tolist()
    rows = [
        {
            "design": design,
            "median_auroc_ci_width": float(np.median(values)),
            "first_day_share_day0": (
                float(
                    table.loc[table["design"] == design, "first_day_share_day0"].iloc[0]
                )
                if design != "full"
                else np.nan
            ),
        }
        for design, values in widths.items()
    ]
    frame = pd.DataFrame(rows)
    frame.to_csv(
        os.path.join(out_dir("one_prompt/first_day"), "summary.csv"), index=False
    )
    print(frame.round(4).to_string(index=False))


def run():
    """Computes the intermediate results."""
    run_first_day(event_metrics.load_results())
    run_first_day_summary()
