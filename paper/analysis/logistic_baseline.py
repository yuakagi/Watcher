"""Logistic regression on a few features against the simulator, at seven days"""

import os
import glob
import pickle
from concurrent.futures import ProcessPoolExecutor
from datetime import timedelta
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from watcher.general_params import watcher_config as config
from watcher.tasks.src.mc_all_admissions.mc_adm_evaluations import (
    _compute_anc,
    _extract_lab_values,
)
from watcher.utils.stats_utils import cluster_bootstrap_indexes
from . import event_metrics
from .code_brier import availability
from .event_indicators import TASKS, hit_positions
from .next_lab_value import _load_panel
from .prompt_predictions import (
    SPECIALTY_LABELS,
    _classify_department,
    _department_groups,
    load_predictions,
)
from ..paths import DATASET, MC, MAX_WORKERS, out_dir

WORKERS = min(MAX_WORKERS, 6)
OUT = out_dir("logistic_baseline")
TRAIN_DIR = out_dir("logistic_baseline/train_parts")
TEST_DIR = out_dir("logistic_baseline/test_parts")
LABELLED_DIR = os.path.join(DATASET, "timeline_tables/labelled")
EVAL_DIR = os.path.join(DATASET, "timeline_tables/evaluation_tables")
CLEANED_DIR = os.path.join(DATASET, "timeline_tables/intermediate_tables/cleaned")
PERIOD_END = pd.Timestamp("2022-12-31 23:59:59")
TIME_OF_EVAL = timedelta(hours=12)
HORIZON = 7
CARRY_BACK = timedelta(days=7)
MAX_DAYS = 29
T_LAB = config.RECORD_TYPE_NUMBERS[config.LAB_R]
ANC = "absolute neutrophil count"
SET_A = [
    "serum sodium",
    "serum potassium",
    ANC,
    "whole blood hemoglobin",
    "whole blood platelet count",
]
SPECIALTIES = list(SPECIALTY_LABELS.values())
LABELS = {
    "discharge": "Discharge",
    "death": "Death",
    "RBC_transfusion": "PRBC",
    "PLT_transfusion": "PLTC",
    "anti-MRSA": "anti-MRSA",
    "serum_sodium_<_135_mmol/L": "Na <135",
    "serum_potassium_<_3.5_mmol/L": "K <3.5",
    "neutropenia_<_500_/μL": "ANC <500",
}
DEPT_MAP = {}


def _lab_names() -> list:
    """Gets the analytes of set B: the twenty of the next-value analysis and the ANC."""
    return [entry["name"] for entry in _load_panel()] + [ANC]


def _lab_series(timeline: pd.DataFrame, known) -> dict:
    """Gets the collection time, report time and value of every analyte of one patient."""
    labs = timeline.loc[timeline[config.COL_TYPE] == T_LAB]
    out = {}
    frames = {
        entry["name"]: _extract_lab_values(labs, entry["code"], entry["unit"])
        for entry in _load_panel()
    }
    anc = _compute_anc(labs).rename(columns={"anc": "numeric"})
    frames[ANC] = anc.sort_values(config.COL_AGE, kind="stable")
    for name, frame in frames.items():
        ages = frame[config.COL_AGE]
        reported = ages.map(known).fillna(ages) if known is not None else ages
        out[name] = (
            ages.to_numpy(),
            pd.to_timedelta(reported).to_numpy(),
            frame["numeric"].to_numpy(dtype=float),
        )
    return out


def _carried(series: dict, eval_time) -> dict:
    """Gets the last value of each analyte collected in the seven days and reported by the prompt."""
    t = np.timedelta64(eval_time)
    lo = np.timedelta64(eval_time - CARRY_BACK)
    values = {}
    for name, (ages, reported, numbers) in series.items():
        inside = np.flatnonzero((ages > lo) & (ages <= t) & (reported <= t))
        values[name] = numbers[inside[-1]] if inside.size else np.nan
    return values


def _event_ages(timeline: pd.DataFrame) -> dict:
    """Gets the ages at which each task is met in a real timeline."""
    position = {p: 0 for p in pd.unique(timeline[config.COL_PID])}
    return {task: hit_positions(timeline, task, position)[1] for task in TASKS}


def _labels(events: dict, eval_time) -> dict:
    """Tells whether each task is met within seven days of the prompt."""
    t0 = np.timedelta64(eval_time)
    t1 = np.timedelta64(eval_time + timedelta(days=HORIZON))
    return {
        f"y_{task}": int(((ages > t0) & (ages <= t1)).any())
        for task, ages in events.items()
    }


def _sex(timeline: pd.DataFrame) -> str:
    """Reads the sex from the demographic rows."""
    codes = set(
        timeline.loc[timeline[config.COL_TYPE] == 0, config.COL_CODE].astype(str)
    )
    if "[M]" in codes:
        return "male"
    if "[F]" in codes:
        return "female"
    return "unknown"


def _specialty(department) -> str:
    """Names the specialty group of a departmental code."""
    if not DEPT_MAP:
        DEPT_MAP.update(_department_groups())
    group = _classify_department(str(department or ""), DEPT_MAP)
    return SPECIALTY_LABELS[group] if group is not None else "other"


def _row(series, events, sex, time_adm, eval_time, department) -> dict:
    """Builds the features and outcomes of one prompt."""
    return {
        "days_since_admission": (eval_time - time_adm) / timedelta(days=1),
        "age_years": eval_time / timedelta(days=365.25),
        "sex": sex,
        "specialty": _specialty(department),
        **_carried(series, eval_time),
        **_labels(events, eval_time),
    }


def _admissions(labelled: pd.DataFrame, departments: pd.Series) -> dict:
    """Pairs each admission with the next discharge inside the training period, per patient."""
    rows = labelled.loc[
        labelled[config.COL_ORIGINAL_VALUE].isin(["[ADM]", "[DSC]"])
        & (labelled[config.COL_TRAIN_PERIOD] == 1),
        [
            config.COL_PID,
            config.COL_RECORD_ID,
            config.COL_TIMEDELTA,
            config.COL_ORIGINAL_VALUE,
        ],
    ]
    out = {}
    for pid, frame in rows.groupby(config.COL_PID, sort=False):
        frame = frame.sort_values(config.COL_TIMEDELTA, kind="stable")
        kinds = frame[config.COL_ORIGINAL_VALUE].to_numpy()
        times = frame[config.COL_TIMEDELTA].to_numpy()
        ids = frame[config.COL_RECORD_ID].to_numpy()
        pairs = []
        for i in range(len(frame) - 1):
            if kinds[i] == "[ADM]" and kinds[i + 1] == "[DSC]":
                pairs.append(
                    (
                        pd.Timedelta(times[i]),
                        pd.Timedelta(times[i + 1]),
                        departments.get(ids[i], ""),
                    )
                )
        if pairs:
            out[pid] = pairs
    return out


def _prompt_times(time_adm, time_dsc):
    """Yields the prompt times of one admission, as the simulations were placed."""
    date_adm = timedelta(days=time_adm.days)
    n_days = min(MAX_DAYS, (timedelta(days=time_dsc.days) - date_adm).days)
    for day in range(0, n_days + 1):
        eval_time = date_adm + timedelta(days=day) + TIME_OF_EVAL
        if time_adm <= eval_time <= time_dsc:
            yield day, eval_time


def _train_file(index: str) -> int:
    """Writes the training prompts of one labelled file."""
    path = os.path.join(TRAIN_DIR, f"part_{index}.pkl")
    if os.path.exists(path):
        return len(pd.read_pickle(path))
    labelled = pd.read_pickle(os.path.join(LABELLED_DIR, f"labelled_train_{index}.pkl"))
    departments = pd.concat(
        [
            pd.read_pickle(p)[[config.COL_RECORD_ID, config.COL_DEPT]]
            for p in glob.glob(os.path.join(CLEANED_DIR, "admission_records_*.pkl"))
        ]
    ).drop_duplicates(config.COL_RECORD_ID)
    departments = departments.set_index(config.COL_RECORD_ID)[config.COL_DEPT]
    admissions = _admissions(labelled, departments)
    first = labelled.drop_duplicates(config.COL_PID).set_index(config.COL_PID)
    birth = first[config.COL_TIMESTAMP] - first[config.COL_TIMEDELTA]
    labs = labelled.loc[
        (labelled[config.COL_TYPE] == T_LAB) & labelled[config.COL_PID].isin(admissions)
    ]
    known = labs.groupby([config.COL_PID, config.COL_TIMEDELTA])[
        config.COL_TIME_AVAILABLE
    ].max()
    known = {pid: s.droplevel(0) for pid, s in known.groupby(level=0)}
    del labelled, labs
    table = pd.read_pickle(
        os.path.join(EVAL_DIR, f"evaluation_table_train_{index}.pkl")
    )
    table = table.loc[table[config.COL_PID].isin(admissions)]
    rows = []
    for pid, timeline in table.groupby(config.COL_PID, sort=False):
        period_end = PERIOD_END - birth[pid]
        timeline = timeline.loc[timeline[config.COL_AGE] <= period_end]
        timeline = timeline.sort_values(config.COL_AGE, kind="stable")
        series = _lab_series(timeline, known.get(pid))
        events = _event_ages(timeline)
        sex = _sex(timeline)
        for a_no, (time_adm, time_dsc, department) in enumerate(admissions[pid]):
            for day, eval_time in _prompt_times(time_adm, time_dsc):
                if eval_time + timedelta(days=HORIZON) > period_end:
                    continue
                rows.append(
                    {
                        "patient": pid,
                        "prompt": f"{pid}::admission{a_no}::day{day}",
                        **_row(series, events, sex, time_adm, eval_time, department),
                    }
                )
    frame = pd.DataFrame(rows)
    frame.to_pickle(path)
    print(
        f"train file {index}: {frame['patient'].nunique() if len(frame) else 0:,} patients, {len(frame):,} prompts",
        flush=True,
    )
    return len(frame)


def _test_shard(args) -> int:
    """Writes the test prompts of one shard of the simulation tree."""
    shard, wanted = args
    path = os.path.join(TEST_DIR, f"part_{shard}.pkl")
    if os.path.exists(path):
        return len(pd.read_pickle(path))
    from . import code_brier as brier

    rows = []
    shard_dir = os.path.join(MC, shard)
    for patient in sorted(os.listdir(shard_dir)):
        pdir = os.path.join(shard_dir, patient)
        timeline_path = os.path.join(pdir, "full_timeline.pkl")
        if not os.path.exists(timeline_path):
            continue
        timeline = pd.read_pickle(timeline_path).sort_values(
            config.COL_AGE, kind="stable"
        )
        pid = timeline[config.COL_PID].iloc[0]
        series = _lab_series(timeline, brier.AVAILABILITY.get(pid))
        events = _event_ages(timeline)
        sex = _sex(timeline)
        for admission in sorted(
            d for d in os.listdir(pdir) if d.startswith("admission")
        ):
            info_path = os.path.join(pdir, admission, "admission_info.pkl")
            if not os.path.exists(info_path):
                continue
            with open(info_path, "rb") as f:
                time_adm, time_dsc, _, department = pickle.load(f)
            for day, eval_time in _prompt_times(time_adm, time_dsc):
                prompt = f"{patient}::{admission}::day{day}"
                if prompt not in wanted:
                    continue
                rows.append(
                    {
                        "patient": patient,
                        "prompt": prompt,
                        **_row(series, events, sex, time_adm, eval_time, department),
                    }
                )
    frame = pd.DataFrame(rows)
    frame.to_pickle(path)
    return len(frame)


def _init_test():
    """Loads the report times of the test laboratory results in a worker."""
    from . import code_brier as brier

    if not brier.AVAILABILITY:
        avail = availability()
        brier.AVAILABILITY.update(
            {pid: s.droplevel(0) for pid, s in avail.groupby(level=0)}
        )


def run_train_prompts():
    """Builds the features and outcomes of every training-period prompt."""
    indexes = sorted(
        os.path.basename(p)[len("labelled_train_") : -4]
        for p in glob.glob(os.path.join(LABELLED_DIR, "labelled_train_*.pkl"))
    )
    with ProcessPoolExecutor(max_workers=WORKERS) as executor:
        total = sum(executor.map(_train_file, indexes))
    print(f"training prompts: {total:,}")


def run_test_prompts():
    """Builds the features of every test prompt the simulator was evaluated on."""
    wanted = set(load_predictions()["ids"])
    shards = sorted(os.listdir(MC))
    _init_test()
    with ProcessPoolExecutor(max_workers=WORKERS, initializer=_init_test) as executor:
        total = sum(executor.map(_test_shard, [(s, wanted) for s in shards]))
    print(f"test prompts: {total:,} of {len(wanted):,}")


def _design(frame: pd.DataFrame, labs: list) -> pd.DataFrame:
    """Turns the prompt table into the design matrix of one feature set."""
    x = pd.DataFrame(index=frame.index)
    x["days_since_admission"] = frame["days_since_admission"]
    x["age_years"] = frame["age_years"]
    x["male"] = (frame["sex"] == "male").astype(float)
    x["sex_unknown"] = (frame["sex"] == "unknown").astype(float)
    for s in SPECIALTIES[1:]:
        x[f"specialty_{s}"] = (frame["specialty"] == s).astype(float)
    for name in labs:
        x[f"missing_{name}"] = frame[name].isna().astype(float)
        x[name] = frame[name]
    return x


def _ap(y: np.ndarray, t: np.ndarray) -> float:
    """Gets the area under the precision-recall curve as watcher.utils.pr computes it."""
    order = np.argsort(-y, kind="stable")
    ys, ts = y[order], t[order]
    last = np.r_[np.flatnonzero(np.diff(ys) != 0), ys.size - 1]
    tp = np.cumsum(ts)[last]
    fp = (last + 1) - tp
    recall = tp / ts.sum()
    precision = tp / (tp + fp)
    auc = recall[0]
    auc += np.sum(np.diff(recall) * (precision[1:] + precision[:-1]) / 2)
    return float(auc)


def _metrics(y: np.ndarray, t: np.ndarray) -> tuple:
    """Gets AUROC, AUPRC and Brier score."""
    return roc_auc_score(t, y), _ap(y, t), float(np.mean((y - t) ** 2))


def run_fit():
    """Fits one logistic regression per outcome and feature set and scores the test prompts."""
    train = pd.concat(
        [
            pd.read_pickle(p)
            for p in sorted(glob.glob(os.path.join(TRAIN_DIR, "*.pkl")))
        ],
        ignore_index=True,
    )
    day = train["prompt"].str.rsplit("::day", n=1).str[1].astype(int)
    train = train.loc[day <= MAX_DAYS].reset_index(drop=True)
    test = pd.concat(
        [pd.read_pickle(p) for p in sorted(glob.glob(os.path.join(TEST_DIR, "*.pkl")))],
        ignore_index=True,
    ).set_index("prompt")
    preds = load_predictions()
    test = test.loc[preds["ids"]].reset_index()
    print(
        f"train: {train['patient'].nunique():,} patients, {len(train):,} prompts; "
        f"test: {test['patient'].nunique():,} patients, {len(test):,} prompts"
    )
    sets = {"A": SET_A, "B": _lab_names()}
    out = {"prompt": test["prompt"].to_numpy(), "patient": test["patient"].to_numpy()}
    for name, labs in sets.items():
        x_train, x_test = _design(train, labs), _design(test, labs)
        medians = x_train[labs].median()
        x_train[labs] = x_train[labs].fillna(medians)
        x_test[labs] = x_test[labs].fillna(medians)
        scaler = StandardScaler().fit(x_train)
        a_train, a_test = scaler.transform(x_train), scaler.transform(x_test)
        for task in TASKS:
            model = LogisticRegression(penalty=None, max_iter=2000)
            model.fit(a_train, train[f"y_{task}"].to_numpy())
            if model.n_iter_[0] >= model.max_iter:
                raise ValueError(f"set {name} / {task} did not converge")
            out[f"{name}::{task}"] = model.predict_proba(a_test)[:, 1]
            print(f"set {name} / {task}: iterations {model.n_iter_[0]}", flush=True)
    out["n_train_prompts"] = len(train)
    out["n_train_patients"] = int(train["patient"].nunique())
    out["train_event_rates"] = {
        task: float(train[f"y_{task}"].mean()) for task in TASKS
    }
    with open(os.path.join(OUT, "lr_predictions.pkl"), "wb") as f:
        pickle.dump(out, f)


def run_compare():
    """Writes the simulator and both regressions with paired differences and patient-level intervals."""
    with open(os.path.join(OUT, "lr_predictions.pkl"), "rb") as f:
        lr = pickle.load(f)
    preds = load_predictions()
    h = list(preds["horizons"]).index(HORIZON)
    rows = []
    for task in TASKS:
        k = list(preds["tasks"]).index(task)
        keep = preds["keep"][:, k]
        t = preds["t"][keep, h, k].astype(float)
        pid = preds["patients"][keep]
        arms = {
            "simulator": preds["y"][keep, h, k],
            "lr_A": lr[f"A::{task}"][keep],
            "lr_B": lr[f"B::{task}"][keep],
        }
        point = {arm: _metrics(y, t) for arm, y in arms.items()}
        boots = {arm: [] for arm in arms}
        for index in cluster_bootstrap_indexes(
            t.size,
            cluster_ids=pid,
            n_resampling=event_metrics.N_RESAMPLING,
            seed=event_metrics.cell_seed(task, HORIZON),
        ):
            tt = t[index]
            if tt.min() == tt.max():
                continue
            for arm, y in arms.items():
                boots[arm].append(_metrics(y[index], tt))
        boots = {arm: np.asarray(v) for arm, v in boots.items()}
        row = {
            "task": LABELS[task],
            "n_prompts": int(t.size),
            "event_rate": float(t.mean()),
        }
        for arm in arms:
            for m, metric in enumerate(("auroc", "auprc", "brier")):
                lo, hi = np.percentile(boots[arm][:, m], [2.5, 97.5])
                row[f"{arm}_{metric}"] = point[arm][m]
                row[f"{arm}_{metric}_low"], row[f"{arm}_{metric}_high"] = lo, hi
        for arm in ("lr_A", "lr_B"):
            for m, metric in enumerate(("auroc", "auprc", "brier")):
                diff = boots["simulator"][:, m] - boots[arm][:, m]
                lo, hi = np.percentile(diff, [2.5, 97.5])
                row[f"sim_minus_{arm}_{metric}"] = point["simulator"][m] - point[arm][m]
                row[f"sim_minus_{arm}_{metric}_low"] = lo
                row[f"sim_minus_{arm}_{metric}_high"] = hi
        rows.append(row)
        print(
            f"{LABELS[task]}: AUROC sim {point['simulator'][0]:.3f}, "
            f"A {point['lr_A'][0]:.3f}, B {point['lr_B'][0]:.3f}",
            flush=True,
        )
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "lr_comparison_7d.csv"), index=False)


def run_check_ap():
    """Checks the fast areas against the stored Fig. 6 values of the simulator."""
    preds = load_predictions()
    h = list(preds["horizons"]).index(HORIZON)
    for task in TASKS:
        k = list(preds["tasks"]).index(task)
        keep = preds["keep"][:, k]
        y, t = preds["y"][keep, h, k], preds["t"][keep, h, k].astype(float)
        cell = event_metrics.load_cell(task, HORIZON)
        print(
            f"{task}: AUROC {roc_auc_score(t, y):.6f} vs {cell['auroc'][0]:.6f}, "
            f"AUPRC {_ap(y, t):.6f} vs {cell['auprc'][0]:.6f}"
        )


def run():
    """Computes the intermediate results."""
    run_check_ap()
    run_test_prompts()
    run_train_prompts()
    run_fit()
    run_compare()
