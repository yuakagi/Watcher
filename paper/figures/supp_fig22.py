"""Supplementary Fig. 22: rule-based audit of real and generated timelines (and Supplementary Table 12)"""

import os
import csv
import glob
import pickle
from concurrent.futures import ProcessPoolExecutor
from datetime import timedelta
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from watcher.general_params import watcher_config as config
from watcher.utils import set_figure_params, cm_to_inch, extract_numeric_from_text
from watcher.utils.paletes import CUSTOM_PALETTES
from ..paths import MC, DATASET, MAX_WORKERS, TABLES, out_dir
from ..analysis.trajectory_counts import trajectory_counts
from ..style import panel_title, align_panel_labels, save_figure

TIME_OF_EVAL_HOURS = 12
HORIZON_DAYS = 7
T_DMG = config.RECORD_TYPE_NUMBERS[config.DMG]
T_ADM = config.RECORD_TYPE_NUMBERS[config.ADM]
T_DSC = config.RECORD_TYPE_NUMBERS[config.DSC]
T_DX = config.RECORD_TYPE_NUMBERS[config.DX]
T_PSC = config.RECORD_TYPE_NUMBERS[config.PSC_O]
T_INJ = config.RECORD_TYPE_NUMBERS[config.INJ_O]
T_LAB = config.RECORD_TYPE_NUMBERS[config.LAB_R]
T_EOT = config.RECORD_TYPE_NUMBERS[config.EOT]
DEATH_TOKEN = config.DISCHARGE_STATUS_TOKENS[0]
SEQUENCE_RULES = {
    "has_event_after_death": 0,
    "has_order_outside_admission": 1,
    "has_discharge_without_admission": 2,
}
SEQUENCE_ORDER_TYPES = (T_PSC, T_INJ, T_LAB)
HB_GAP_WINDOWS_HOURS = (1, 3, 6, 12, 24, 48)
AUDIT_SEED = 20260918
AGE_RULE_SEED = 20261005
DRUG_SEED = 20261003
N_RESAMPLING = 2000

CHILD_AGE_YEARS = 10.0
OBSTETRIC = ("O", "Z32", "Z33", "Z34", "Z35", "Z36", "Z37", "Z39")
PROSTATE = ("N40", "N41", "N42", "C61")

HAEMOGLOBIN = "2A9900000019---53"
SODIUM = "3H0100000023---01"
RED_CELL_PREFIX = "B05AX01"
TRANSITION_WINDOW_HOURS = 24.0
HAEMOGLOBIN_LIMIT = 5.0
SODIUM_LIMIT = 10.0
TRANSITION_RULES = (
    ("haemoglobin", "n_haemoglobin_pairs", "n_haemoglobin_violations"),
    ("sodium", "n_sodium_pairs", "n_sodium_violations"),
)

ORDER_TYPES = (T_PSC, T_INJ)
NEONATE = np.timedelta64(28, "D")
DAY = np.timedelta64(1, "D")
MAX_DAYS = 30
NEONATAL_CLASSES = {
    "fluoroquinolone": ("J01MA",),
    "tetracycline": ("J01AA", "D06AA"),
    "aspirin (analgesic)": ("N02BA",),
    "NSAID": ("M01AE",),
}
MAO_INHIBITORS = ("N06AF04", "N06AF03", "N06AF01", "L01XB01", "N04BD01")
PROTEASE_INHIBITORS = ("J05AE", "J05AR10", "J05AR14", "J05AR22")
CYP3A4_INHIBITORS = PROTEASE_INHIBITORS + (
    "J01FA09",
    "J01FA01",
    "J01FA15",
    "C01BD01",
    "C08DA01",
    "C08DB01",
    "J02AB02",
    "J02AC02",
    "J02AC01",
    "J02AC03",
    "N06AX06",
)
QT_PROLONGING = (
    "C01BD01",
    "L01XX27",
    "C08EA02",
    "P01BA01",
    "N05AA01",
    "J01FA09",
    "C01BA03",
    "C01BD04",
    "N05AD08",
    "J01FA01",
    "C01BC04",
    "P01BX01",
    "N05AD01",
    "C01BD05",
    "N07BC02",
    "J01MA14",
    "P01CX01",
    "N05AG02",
    "C01BA02",
    "C01BA01",
    "C07AA07",
    "N05AC02",
    "L01EX04",
    "L01XE12",
    "L01EA03",
    "L01XE08",
)
CONTRAINDICATED_PAIRS = {
    "amphetamine derivative with MAO inhibitor": (
        ("N06BA04", "N06BA09", "R01BA02"),
        MAO_INHIBITORS,
    ),
    "atazanavir with proton-pump inhibitor": (
        ("J05AE08",),
        ("A02BC01", "A02BC02", "A02BC03", "A02BC04", "A02BC05", "A02BC06"),
    ),
    "febuxostat with azathioprine or mercaptopurine": (
        ("M04AA03",),
        ("L04AX01", "L01BB02"),
    ),
    "SSRI or SNRI with MAO inhibitor": (
        (
            "N06AB03",
            "N06AB05",
            "N06AB04",
            "N06AB10",
            "N06AB06",
            "N06AB08",
            "N06AX21",
            "N06AX06",
            "N06AX23",
            "N06AX17",
            "N06AX16",
        ),
        MAO_INHIBITORS,
    ),
    "irinotecan with CYP3A4 inhibitor": (
        ("L01CE02",),
        CYP3A4_INHIBITORS + ("A04AD12", "A02BA01"),
    ),
    "opioid with MAO inhibitor": (
        (
            "N02AB02",
            "N07BC02",
            "N02AX06",
            "N02AB03",
            "N02AX02",
            "N02AJ13",
            "N02AJ14",
            "R05DA09",
        ),
        MAO_INHIBITORS,
    ),
    "tricyclic antidepressant with MAO inhibitor": (("N06AA",), MAO_INHIBITORS),
    "two QT-prolonging drugs": (QT_PROLONGING, QT_PROLONGING),
    "ramelteon with CYP1A2 inhibitor": (
        ("N05CH02",),
        ("N06AB08", "C01BD01", "B01AC05", "J01MA02"),
    ),
    "CYP3A4 inducer with protease inhibitor": (
        ("C02KX01", "J04AB05", "N03AF01", "J04AB04", "J04AB02", "N06AX25"),
        PROTEASE_INHIBITORS,
    ),
    "simvastatin or lovastatin with CYP3A4 inhibitor": (
        ("C10AA01", "C10AA02"),
        CYP3A4_INHIBITORS,
    ),
    "CYP3A4 inhibitor with ergot alkaloid": (
        PROTEASE_INHIBITORS
        + ("J01FA09", "J01FA01", "J01FA15", "J02AB02", "J02AC02", "J02AC03"),
        ("N02CA02", "G02AB01", "N02CA01", "G02AB03"),
    ),
    "tizanidine with CYP1A2 inhibitor": (
        ("M03BX02",),
        ("J01MA02", "N06AB08", "C01BB02", "C01BC03", "R03DC01", "C01BD01", "B01AC05"),
    ),
    "tranylcypromine with procarbazine": (("N06AF04",), ("L01XB01",)),
    "triptan with MAO inhibitor": (
        ("N02CC01", "N02CC03", "N02CC04"),
        ("N06AF04", "N06AF03", "N06AF01", "N06AG02", "V03AB17"),
    ),
}
TRAINING_NAMES = [f"neonatal::{n}" for n in NEONATAL_CLASSES] + [
    f"pair::{n}" for n in CONTRAINDICATED_PAIRS
]

MODEL_MORE = CUSTOM_PALETTES["ac_red"][3]
MODEL_FEWER = CUSTOM_PALETTES["ac_blue"][3]
REAL_TRAINING = CUSTOM_PALETTES["bg_gray"][4]
REAL_TEST = "0.15"
GENERATED = CUSTOM_PALETTES["ac_blue"][3]
NEONATAL = [
    ("NSAID", "NSAID"),
    ("fluoroquinolone", "Fluoroquinolone"),
    ("tetracycline", "Tetracycline"),
    ("aspirin (analgesic)", "Aspirin, as an analgesic"),
]
PAIR_LABELS = {
    "two QT-prolonging drugs": "Two different\nQT-prolonging drugs",
    "ramelteon with CYP1A2 inhibitor": "Ramelteon with\na CYP1A2 inhibitor",
    "febuxostat with azathioprine or mercaptopurine": "Febuxostat with azathioprine\nor mercaptopurine",
    "irinotecan with CYP3A4 inhibitor": "Irinotecan with\na CYP3A4 inhibitor",
    "opioid with MAO inhibitor": "Opioid with\nan MAO inhibitor",
    "simvastatin or lovastatin with CYP3A4 inhibitor": "Simvastatin or lovastatin\nwith a CYP3A4 inhibitor",
    "CYP3A4 inhibitor with ergot alkaloid": "CYP3A4 inhibitor with\nan ergot alkaloid",
    "tizanidine with CYP1A2 inhibitor": "Tizanidine with\na CYP1A2 inhibitor",
    "SSRI or SNRI with MAO inhibitor": "SSRI or SNRI with\nan MAO inhibitor",
    "tricyclic antidepressant with MAO inhibitor": "Tricyclic antidepressant\nwith an MAO inhibitor",
    "amphetamine derivative with MAO inhibitor": "Amphetamine derivative\nwith an MAO inhibitor",
    "CYP3A4 inducer with protease inhibitor": "Strong CYP3A4 inducer\nwith a protease inhibitor",
    "atazanavir with proton-pump inhibitor": "Atazanavir with a\nproton-pump inhibitor",
    "tranylcypromine with procarbazine": "Tranylcypromine\nwith procarbazine",
    "triptan with MAO inhibitor": "Triptan with\nan MAO inhibitor",
}
TABLE_NAMES = {
    "NSAID": "NSAIDs",
    "Fluoroquinolone": "Fluoroquinolones",
    "Tetracycline": "Tetracyclines",
}


def _prompts(shard: str):
    """Yields every prompt of one shard with its evaluation window."""
    shard_dir = os.path.join(MC, shard)
    for patient in sorted(os.listdir(shard_dir)):
        patient_dir = os.path.join(shard_dir, patient)
        timeline_path = os.path.join(patient_dir, "full_timeline.pkl")
        if not os.path.exists(timeline_path):
            continue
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
                yield (
                    patient,
                    admission,
                    day_index,
                    timeline_path,
                    os.path.join(admission_dir, day_file),
                    eval_time,
                    eval_time + timedelta(days=HORIZON_DAYS),
                )


def _sequence_flags(df: pd.DataFrame) -> tuple:
    """Flags an event after the first death, an order outside an admission and a discharge with no admission open."""
    if df.empty:
        return 0, 0, 0
    df = df.sort_values(config.COL_AGE, kind="stable")
    types = df[config.COL_TYPE].to_numpy()
    ages = df[config.COL_AGE].to_numpy()
    results = df[config.COL_RESULT].astype(str).to_numpy()
    open_admissions, death_age = 1, None
    after_death, outside_admission, without_admission = 0, 0, 0
    for row_type, age, result in zip(types, ages, results):
        if row_type == T_EOT:
            continue
        if (death_age is not None) and (age > death_age):
            after_death = 1
        if row_type == T_ADM:
            open_admissions += 1
        elif row_type == T_DSC:
            if open_admissions == 0:
                without_admission = 1
            else:
                open_admissions -= 1
            if (death_age is None) and (result == DEATH_TOKEN):
                death_age = age
        elif row_type in SEQUENCE_ORDER_TYPES and open_admissions == 0:
            outside_admission = 1
    return after_death, outside_admission, without_admission


def _audit_shard(shard: str) -> pd.DataFrame:
    """Audits the sequence rules for every prompt of one shard."""
    rows = []
    timeline, timeline_path = None, None
    for patient, admission, day_index, path, day_path, start, end in _prompts(shard):
        if path != timeline_path:
            timeline, timeline_path = pd.read_pickle(path), path
        real = timeline.loc[
            (timeline[config.COL_AGE] > start) & (timeline[config.COL_AGE] <= end)
        ]
        sim = pd.read_pickle(day_path)
        sim = sim.loc[sim[config.COL_TYPE] != T_DMG]
        totals, n = np.zeros(len(SEQUENCE_RULES)), 0
        for _, one in sim.groupby(config.COL_PID, sort=False):
            totals += np.asarray(_sequence_flags(one), dtype=float)
            n += 1
        row = {
            "patient_number": patient,
            "admission_id": admission,
            "day_index": day_index,
            "n_trajectories": n,
        }
        for flag, real_flag, total in zip(
            SEQUENCE_RULES, _sequence_flags(real), totals
        ):
            row[f"real_{flag}"] = real_flag
            row[f"sim_{flag}"] = total / n if n else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def run_audit_raw():
    """Audits the sequence rules in the real and generated windows."""
    folder = out_dir("rule_audit/raw")
    shards = sorted(os.listdir(MC))
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        for shard, table in zip(shards, executor.map(_audit_shard, shards)):
            table.to_pickle(os.path.join(folder, f"shard_{shard}.pkl"))
            print(f"audit shard {shard}: {len(table):,} prompts")


def _cluster_bootstrap_indexes(cluster_ids: np.ndarray, n_resampling: int, seed):
    """Yields the row indexes of one patient-level replicate at a time."""
    rng = np.random.default_rng(seed)
    cluster_ids = np.asarray(cluster_ids)
    order = np.argsort(cluster_ids, kind="stable")
    sorted_ids = cluster_ids[order]
    is_new = np.concatenate(([True], sorted_ids[1:] != sorted_ids[:-1]))
    starts = np.flatnonzero(is_new)
    ends = np.append(starts[1:], sorted_ids.size)
    groups = [order[s:e] for s, e in zip(starts, ends)]
    for _ in range(n_resampling):
        picked = rng.integers(0, len(groups), len(groups))
        yield np.concatenate([groups[c] for c in picked])


def run_audit_summary():
    """Gets the sequence-rule rates over every trajectory, with patient-level intervals."""
    folder = out_dir("rule_audit/raw")
    table = pd.concat(
        [
            pd.read_pickle(p)
            for p in sorted(glob.glob(os.path.join(folder, "shard_*.pkl")))
        ],
        ignore_index=True,
    )
    counts = trajectory_counts()
    n = np.array(
        [
            counts[(r.patient_number, r.admission_id, int(r.day_index))]
            for r in table.itertuples()
        ],
        dtype=float,
    )
    sim_cols = [f"sim_{flag}" for flag in SEQUENCE_RULES]
    table[sim_cols] = table[sim_cols].mul(table["n_trajectories"] / n, axis=0)
    table["n_trajectories"] = n.astype(int)
    rows = []
    for flag, i in SEQUENCE_RULES.items():
        real = table[f"real_{flag}"].to_numpy(dtype=float)
        sim = table[f"sim_{flag}"].to_numpy(dtype=float)
        pid = table["patient_number"].to_numpy()
        keep = np.isfinite(real) & np.isfinite(sim)
        real, sim, pid = real[keep], sim[keep], pid[keep]
        diff = sim - real
        boot = np.asarray(
            [
                diff[idx].mean()
                for idx in _cluster_bootstrap_indexes(pid, N_RESAMPLING, AUDIT_SEED + i)
            ]
        )
        low, high = np.percentile(boot, [2.5, 97.5])
        n_sim = table.loc[keep, "n_trajectories"].to_numpy()
        rows.append(
            {
                "rule": flag,
                "n_windows": int(real.size),
                "real_rate": float(real.mean()),
                "sim_rate": float(sim.mean()),
                "difference": float(diff.mean()),
                "low": float(low),
                "high": float(high),
                "real_events": int(round(real.sum())),
                "sim_events": int(round((sim * n_sim).sum())),
                "sim_denominator": int(round(n_sim.sum())),
            }
        )
        print(
            f"{flag}: real {100 * real.mean():.4f}%, generated "
            f"{100 * sim.mean():.4f}%, difference {100 * diff.mean():+.4f} "
            f"({100 * low:+.4f} to {100 * high:+.4f})"
        )
    pd.DataFrame(rows).to_csv(os.path.join(folder, "violation_rates.csv"), index=False)


def _count_diagnoses(frame: pd.DataFrame):
    """Counts diagnoses, obstetric codes and prostate codes in one frame."""
    dx = frame.loc[frame[config.COL_TYPE] == T_DX, config.COL_CODE].astype(str)
    return (
        len(dx),
        int(dx.str.startswith(OBSTETRIC).sum()),
        int(dx.str.startswith(PROSTATE).sum()),
    )


def _age_rule_shard(shard: str) -> list:
    """Counts the diagnoses of every prompt of a child in one shard."""
    rows = []
    timeline, timeline_path = None, None
    for patient, _, _, path, day_path, start, end in _prompts(shard):
        if start / timedelta(days=365.25) >= CHILD_AGE_YEARS:
            continue
        if path != timeline_path:
            timeline, timeline_path = pd.read_pickle(path), path
        ages = timeline[config.COL_AGE]
        real = timeline.loc[(ages > start) & (ages <= end)]
        sim = pd.read_pickle(day_path)
        n_traj = max(sim[config.COL_PID].nunique(), 1)
        sim = sim.loc[(sim[config.COL_AGE] > start) & (sim[config.COL_AGE] <= end)]
        r, s = _count_diagnoses(real), _count_diagnoses(sim)
        rows.append(
            {
                "patient_number": patient,
                "real_dx": r[0],
                "real_obstetric": r[1],
                "real_prostate": r[2],
                "sim_dx": s[0] / n_traj,
                "sim_obstetric": s[1] / n_traj,
                "sim_prostate": s[2] / n_traj,
            }
        )
    return rows


def run_age_rule():
    """Gets the pooled rate of obstetric or prostate codes under 10 years."""
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        rows = [
            r
            for part in executor.map(_age_rule_shard, sorted(os.listdir(MC)))
            for r in part
        ]
    table = pd.DataFrame(rows)
    table["real_either"] = table["real_obstetric"] + table["real_prostate"]
    table["sim_either"] = table["sim_obstetric"] + table["sim_prostate"]
    per = table.groupby("patient_number")[
        ["real_dx", "real_either", "sim_dx", "sim_either"]
    ].sum()
    rn, rk, sn, sk = (
        per[c].to_numpy(dtype=float)
        for c in ("real_dx", "real_either", "sim_dx", "sim_either")
    )
    rng = np.random.default_rng(AGE_RULE_SEED)
    idx = rng.integers(0, len(per), size=(N_RESAMPLING, len(per)))
    d = sk[idx].sum(1) / sn[idx].sum(1) - rk[idx].sum(1) / rn[idx].sum(1)
    out = {
        "real_rate": rk.sum() / rn.sum(),
        "sim_rate": sk.sum() / sn.sum(),
        "difference": sk.sum() / sn.sum() - rk.sum() / rn.sum(),
        "low": np.percentile(d, 2.5),
        "high": np.percentile(d, 97.5),
    }
    pd.DataFrame([out]).to_csv(
        os.path.join(out_dir("rule_audit/age_rule"), "age_rule.csv"), index=False
    )
    print(
        f"obstetric or prostate code under 10: real {100 * out['real_rate']:.4f}%, "
        f"generated {100 * out['sim_rate']:.4f}%"
    )


def _impossible_transitions(frame: pd.DataFrame) -> dict:
    """Counts consecutive haemoglobin and sodium pairs within a day and the impossible ones."""
    out = {
        "n_haemoglobin_pairs": 0,
        "n_haemoglobin_violations": 0,
        "n_sodium_pairs": 0,
        "n_sodium_violations": 0,
    }
    if frame.empty:
        return out
    transfusions = frame.loc[
        frame[config.COL_CODE].astype(str).str.startswith(RED_CELL_PREFIX),
        [config.COL_PID, config.COL_AGE],
    ]
    by_trajectory = {
        identifier: group[config.COL_AGE].to_numpy()
        for identifier, group in transfusions.groupby(config.COL_PID, sort=False)
    }
    for code, limit, pairs_key, violations_key, check_transfusion in (
        (
            HAEMOGLOBIN,
            HAEMOGLOBIN_LIMIT,
            "n_haemoglobin_pairs",
            "n_haemoglobin_violations",
            True,
        ),
        (SODIUM, SODIUM_LIMIT, "n_sodium_pairs", "n_sodium_violations", False),
    ):
        wanted = frame.loc[frame[config.COL_CODE] == code]
        if len(wanted) < 2:
            continue
        values = wanted.copy()
        values["numeric"] = extract_numeric_from_text(values[config.COL_RESULT])
        values = values.dropna(subset=["numeric"])
        for identifier, group in values.groupby(config.COL_PID, sort=False):
            if len(group) < 2:
                continue
            group = group.sort_values(config.COL_AGE)
            ages = group[config.COL_AGE].to_numpy()
            numbers = group["numeric"].to_numpy()
            gaps = np.diff(ages) / np.timedelta64(1, "h")
            changes = np.abs(np.diff(numbers))
            inside = gaps <= TRANSITION_WINDOW_HOURS
            if not inside.any():
                continue
            orders = by_trajectory.get(identifier)
            for position in np.where(inside)[0]:
                if check_transfusion and orders is not None:
                    between = (orders > ages[position]) & (orders <= ages[position + 1])
                    if between.any():
                        continue
                out[pairs_key] += 1
                out[violations_key] += int(changes[position] > limit)
    return out


def _transitions_shard(shard: str) -> list:
    """Runs the transition rules over every prompt of one shard."""
    rows = []
    timeline, timeline_path = None, None
    for patient, _, _, path, day_path, start, end in _prompts(shard):
        if path != timeline_path:
            timeline, timeline_path = pd.read_pickle(path), path
        ages = timeline[config.COL_AGE]
        real = timeline.loc[(ages > start) & (ages <= end)]
        sim_all = pd.read_pickle(day_path)
        divisor = max(sim_all[config.COL_PID].nunique(), 1)
        sim = sim_all.loc[
            (sim_all[config.COL_AGE] > start) & (sim_all[config.COL_AGE] <= end)
        ]
        row = {"patient_number": patient}
        row.update({f"real_{k}": v for k, v in _impossible_transitions(real).items()})
        row.update(
            {f"sim_{k}": v / divisor for k, v in _impossible_transitions(sim).items()}
        )
        rows.append(row)
    return rows


def run_transitions():
    """Counts consecutive laboratory pairs and impossible changes in every window."""
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        rows = [
            r
            for part in executor.map(_transitions_shard, sorted(os.listdir(MC)))
            for r in part
        ]
    pd.DataFrame(rows).to_pickle(
        os.path.join(out_dir("rule_audit/transitions"), "prompts.pkl")
    )
    print(f"transitions: {len(rows):,} prompts")


def _hb_pairs_shard(shard: str):
    """Gets the gap, change and transfusion-free flag of consecutive real haemoglobin pairs in one shard."""
    gaps, changes, clean, n_patients = [], [], [], 0
    shard_dir = os.path.join(MC, shard)
    for patient in sorted(os.listdir(shard_dir)):
        path = os.path.join(shard_dir, patient, "full_timeline.pkl")
        if not os.path.exists(path):
            continue
        n_patients += 1
        timeline = pd.read_pickle(path)
        values = timeline.loc[timeline[config.COL_CODE] == HAEMOGLOBIN].copy()
        if len(values) < 2:
            continue
        values["numeric"] = extract_numeric_from_text(values[config.COL_RESULT])
        values = values.dropna(subset=["numeric"]).sort_values(config.COL_AGE)
        if len(values) < 2:
            continue
        ages = values[config.COL_AGE].to_numpy()
        orders = timeline.loc[
            timeline[config.COL_CODE].astype(str).str.startswith(RED_CELL_PREFIX),
            config.COL_AGE,
        ].to_numpy()
        gaps.append(np.diff(ages) / np.timedelta64(1, "h"))
        changes.append(np.abs(np.diff(values["numeric"].to_numpy())))
        clean.append(
            np.array(
                [
                    not ((orders > ages[i]) & (orders <= ages[i + 1])).any()
                    for i in range(ages.size - 1)
                ],
                dtype=bool,
            )
        )
    return gaps, changes, clean, n_patients


def run_hb_gaps():
    """Counts consecutive real haemoglobin pairs by the time between them."""
    gaps, changes, clean, n_patients = [], [], [], 0
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        for g, c, k, n in executor.map(_hb_pairs_shard, sorted(os.listdir(MC))):
            gaps += g
            changes += c
            clean += k
            n_patients += n
    gaps, changes, clean = (np.concatenate(x) for x in (gaps, changes, clean))
    rows = []
    for window in HB_GAP_WINDOWS_HOURS:
        inside = (gaps <= window) & clean
        over = changes[inside] > HAEMOGLOBIN_LIMIT
        rows.append(
            {
                "window_hours": window,
                "n_pairs": int((gaps <= window).sum()),
                "n_pairs_no_red_cell_between": int(inside.sum()),
                "n_over_limit": int(over.sum()),
                "max_change": float(changes[inside].max()),
                "n_patients": n_patients,
                "n_pairs_any_gap": int(gaps.size),
                "median_gap_hours": float(np.median(gaps)),
            }
        )
    pd.DataFrame(rows).to_csv(
        os.path.join(
            out_dir("rule_audit/transitions"), "haemoglobin_gap_distribution.csv"
        ),
        index=False,
    )
    print(
        f"haemoglobin pairs within 1 h without a red-cell order: {rows[0]['n_pairs_no_red_cell_between']}"
    )


def run_transitions_pooled():
    """Gets the pooled haemoglobin and sodium violation rates with patient-level intervals."""
    folder = out_dir("rule_audit/transitions")
    table = pd.read_pickle(os.path.join(folder, "prompts.pkl"))
    rng = np.random.default_rng(AGE_RULE_SEED)
    rows = []
    for name, pairs, violations in TRANSITION_RULES:
        per = table.groupby("patient_number")[
            [
                f"real_{pairs}",
                f"real_{violations}",
                f"sim_{pairs}",
                f"sim_{violations}",
            ]
        ].sum()
        rn, rk = per[f"real_{pairs}"].to_numpy(), per[f"real_{violations}"].to_numpy()
        sn, sk = per[f"sim_{pairs}"].to_numpy(), per[f"sim_{violations}"].to_numpy()
        real, sim = rk.sum() / rn.sum(), sk.sum() / sn.sum()
        idx = rng.integers(0, len(per), size=(N_RESAMPLING, len(per)))
        d_b = sk[idx].sum(1) / sn[idx].sum(1) - rk[idx].sum(1) / rn[idx].sum(1)
        rows.append(
            {
                "rule": name,
                "real_rate": real,
                "sim_rate": sim,
                "difference": sim - real,
                "low": np.percentile(d_b, 2.5),
                "high": np.percentile(d_b, 97.5),
            }
        )
    pd.DataFrame(rows).to_csv(
        os.path.join(folder, "transitions_pooled.csv"), index=False
    )
    print("transitions pooled")


def _matches(codes: np.ndarray, prefixes) -> np.ndarray:
    """Marks the codes that start with any of the prefixes."""
    hit = np.zeros(codes.size, dtype=bool)
    for prefix in prefixes:
        hit |= np.char.startswith(codes, prefix)
    return hit


def _pair_keys(keys: np.ndarray, codes: np.ndarray, first, second) -> np.ndarray:
    """Gets the day keys on which both drugs of a pair were ordered."""
    a, b = _matches(codes, first), _matches(codes, second)
    if not (a.any() and b.any()):
        return np.array([], dtype=keys.dtype)
    if first is second:
        unique = np.unique(np.char.add(np.char.add(keys[a], "##"), codes[a]))
        day_keys = np.array([u.split("##")[0] for u in unique])
        days, counts = np.unique(day_keys, return_counts=True)
        return days[counts >= 2]
    return np.intersect1d(keys[a], keys[b])


def _window_flags(frame: pd.DataFrame, n_windows: int) -> dict:
    """Gets the shares of windows with each drug rule broken and with each drug of a pair."""
    out = {f"neonatal::{n}": 0.0 for n in NEONATAL_CLASSES}
    for name in CONTRAINDICATED_PAIRS:
        out[f"pair::{name}"] = out[f"first::{name}"] = out[f"second::{name}"] = 0.0
    subset = frame.loc[frame[config.COL_TYPE].isin(ORDER_TYPES)]
    if subset.empty:
        return out
    raw = (
        subset[config.COL_CODE]
        .astype(str)
        .str.replace(r"\(.*\)", "", regex=True)
        .to_numpy(dtype="U32")
    )
    unique_codes, code_ids = np.unique(raw, return_inverse=True)
    ages = subset[config.COL_AGE].to_numpy()
    windows = pd.factorize(subset[config.COL_PID])[0].astype(np.int64)
    days = (ages / np.timedelta64(1, "D")).astype(np.int64)
    keys = windows * 1_000_000 + days
    neonatal = ages < NEONATE
    for name, prefixes in NEONATAL_CLASSES.items():
        hit = _matches(unique_codes, prefixes)[code_ids] & neonatal
        out[f"neonatal::{name}"] = np.unique(windows[hit]).size / n_windows
    for name, (first, second) in CONTRAINDICATED_PAIRS.items():
        a = _matches(unique_codes, first)[code_ids]
        b = a if first is second else _matches(unique_codes, second)[code_ids]
        out[f"first::{name}"] = np.unique(windows[a]).size / n_windows
        out[f"second::{name}"] = np.unique(windows[b]).size / n_windows
        if not (a.any() and b.any()):
            continue
        if first is second:
            combos = np.unique(keys[a] * unique_codes.size + code_ids[a])
            day_keys, counts = np.unique(
                combos // unique_codes.size, return_counts=True
            )
            shared = day_keys[counts >= 2]
        else:
            shared = np.intersect1d(keys[a], keys[b])
        out[f"pair::{name}"] = np.unique(shared // 1_000_000).size / n_windows
    return out


def _drug_rules_shard(shard: str) -> list:
    """Flags the drug rules for every prompt of one shard."""
    rows = []
    timeline, timeline_path = None, None
    for patient, _, _, path, day_path, start, end in _prompts(shard):
        if path != timeline_path:
            timeline, timeline_path = pd.read_pickle(path), path
        ages = timeline[config.COL_AGE]
        sim = pd.read_pickle(day_path)
        n_timelines = int(pd.unique(sim[config.COL_PID]).size)
        if not n_timelines:
            continue
        sim = sim.loc[(sim[config.COL_AGE] > start) & (sim[config.COL_AGE] <= end)]
        record = {
            "patient_number": patient,
            "neonatal_prompt": bool(np.timedelta64(start, "ns") < NEONATE),
        }
        real = _window_flags(timeline.loc[(ages > start) & (ages <= end)], 1)
        gen = _window_flags(sim, n_timelines)
        record.update({f"real::{k}": v for k, v in real.items()})
        record.update({f"gen::{k}": v for k, v in gen.items()})
        rows.append(record)
    return rows


def run_drug_rules():
    """Flags the neonatal drug classes and the contraindicated pairs in every window."""
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        rows = [
            r
            for part in executor.map(_drug_rules_shard, sorted(os.listdir(MC)))
            for r in part
        ]
    with open(os.path.join(out_dir("rule_audit/drug_rules"), "prompts.pkl"), "wb") as f:
        pickle.dump(rows, f, protocol=4)
    print(f"drug rules: {len(rows):,} prompts")


def _patient_interval(values: np.ndarray, patients: np.ndarray, rng) -> np.ndarray:
    """Gets the patient-level percentile interval of a mean share."""
    codes, index = np.unique(patients, return_inverse=True)
    sums = np.bincount(index, weights=values, minlength=codes.size)
    counts = np.bincount(index, minlength=codes.size).astype(float)
    picked = rng.integers(0, codes.size, size=(N_RESAMPLING, codes.size))
    draws = sums[picked].sum(axis=1) / counts[picked].sum(axis=1)
    return np.percentile(draws, [2.5, 97.5])


def _difference_interval(
    real: np.ndarray, gen: np.ndarray, patients: np.ndarray, rng
) -> np.ndarray:
    """Gets the patient-level interval of generated minus real, resampled together."""
    codes, index = np.unique(patients, return_inverse=True)
    real_sums = np.bincount(index, weights=real, minlength=codes.size)
    gen_sums = np.bincount(index, weights=gen, minlength=codes.size)
    counts = np.bincount(index, minlength=codes.size).astype(float)
    picked = rng.integers(0, codes.size, size=(N_RESAMPLING, codes.size))
    n = counts[picked].sum(axis=1)
    draws = (gen_sums[picked].sum(axis=1) - real_sums[picked].sum(axis=1)) / n
    return np.percentile(draws, [2.5, 97.5])


def run_drug_rules_summary():
    """Gets the real and generated rates of each drug rule with patient-level intervals."""
    folder = out_dir("rule_audit/drug_rules")
    with open(os.path.join(folder, "prompts.pkl"), "rb") as f:
        frame = pd.DataFrame(pickle.load(f))
    rng = np.random.default_rng(DRUG_SEED)
    out = []
    rules = sorted(
        {
            c.split("::", 1)[1]
            for c in frame.columns
            if c.startswith("real::neonatal::") or c.startswith("real::pair::")
        }
    )
    for rule in rules:
        kind, name = rule.split("::", 1)
        sub = frame.loc[frame["neonatal_prompt"]] if kind == "neonatal" else frame
        real = sub[f"real::{rule}"].to_numpy()
        gen = sub[f"gen::{rule}"].to_numpy()
        patients = sub["patient_number"].to_numpy()
        k, n = int(real.sum()), len(sub)
        low, high = _patient_interval(gen, patients, rng)
        diff_low, diff_high = _difference_interval(real, gen, patients, rng)
        row = {
            "rule": name,
            "kind": kind,
            "windows": n,
            "real_windows": k,
            "real_share": k / n,
            "gen_share": gen.mean(),
            "gen_low": low,
            "gen_high": high,
            "difference": gen.mean() - k / n,
            "diff_low": diff_low,
            "diff_high": diff_high,
        }
        if kind == "pair":
            row["real_expected"] = (
                np.nan
                if name == "two QT-prolonging drugs"
                else sub[f"real::first::{name}"].to_numpy().mean()
                * sub[f"real::second::{name}"].to_numpy().mean()
            )
        out.append(row)
    pd.DataFrame(out).to_csv(os.path.join(folder, "drug_rules.csv"), index=False)
    print(f"drug rules: {len(out)} rules")


def _patient_windows(types, ages, codes):
    """Counts the training windows of one patient that break each drug rule."""
    order = np.argsort(ages, kind="stable")
    types, ages, codes = types[order], ages[order], codes[order]
    admissions, discharges = ages[types == T_ADM], ages[types == T_DSC]
    is_order = np.isin(types, ORDER_TYPES) & (codes != "None")
    o_age, o_code = ages[is_order], codes[is_order]
    o_day = (o_age // DAY).astype(np.int64).astype("U16")
    flags = {
        name: _matches(o_code, prefixes) for name, prefixes in NEONATAL_CLASSES.items()
    }
    pair_masks = {
        name: (_matches(o_code, a), _matches(o_code, b))
        for name, (a, b) in CONTRAINDICATED_PAIRS.items()
    }
    n_windows = n_neonatal = 0
    counts = np.zeros(len(TRAINING_NAMES))
    for adm in admissions:
        later = discharges[discharges > adm]
        stop = later[0] if later.size else adm + MAX_DAYS * DAY
        base = (adm // DAY) * DAY + np.timedelta64(12, "h")
        for day in range(MAX_DAYS):
            t0 = base + day * DAY
            if t0 >= stop:
                break
            if t0 <= adm:
                continue
            n_windows += 1
            inside = (o_age > t0) & (o_age <= t0 + 7 * DAY)
            neonatal_window = t0 < NEONATE
            n_neonatal += neonatal_window
            row = []
            for name in NEONATAL_CLASSES:
                row.append(
                    float(
                        neonatal_window
                        and (flags[name] & inside & (o_age < NEONATE)).any()
                    )
                )
            for name, (first, second) in CONTRAINDICATED_PAIRS.items():
                a, b = pair_masks[name]
                a_in, b_in = a & inside, b & inside
                same_day = bool(
                    a_in.any()
                    and b_in.any()
                    and _pair_keys(o_day[inside], o_code[inside], first, second).size
                )
                row.append(float(same_day))
            counts += row
    return n_windows, n_neonatal, counts


def _training_file(path: str):
    """Counts the drug-rule windows of one labelled training file."""
    table = pd.read_pickle(path)
    table = table.loc[
        table[config.COL_TRAIN_PERIOD] == 1,
        [
            config.COL_PID,
            config.COL_TYPE,
            config.COL_TIMEDELTA,
            config.COL_ORIGINAL_VALUE,
        ],
    ]
    table[config.COL_ORIGINAL_VALUE] = (
        table[config.COL_ORIGINAL_VALUE]
        .astype(str)
        .str.replace(r"\(.*\)", "", regex=True)
    )
    n_windows = n_neonatal = 0
    counts = np.zeros(len(TRAINING_NAMES))
    for _, group in table.groupby(config.COL_PID, sort=False):
        w, nn, c = _patient_windows(
            group[config.COL_TYPE].to_numpy(),
            group[config.COL_TIMEDELTA].to_numpy(),
            group[config.COL_ORIGINAL_VALUE].to_numpy(dtype="U32"),
        )
        n_windows += w
        n_neonatal += nn
        counts += c
    return n_windows, n_neonatal, counts


def run_training_rates():
    """Applies the drug rules to windows of the training records."""
    files = sorted(
        glob.glob(
            os.path.join(DATASET, "timeline_tables/labelled/labelled_train_*.pkl")
        )
    )
    total_w = total_n = 0
    total = np.zeros(len(TRAINING_NAMES))
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        for w, nn, c in executor.map(_training_file, files):
            total_w += w
            total_n += nn
            total += c
    rows = []
    for name, count in zip(TRAINING_NAMES, total):
        denominator = total_n if name.startswith("neonatal::") else total_w
        rows.append(
            {
                "rule": name,
                "windows": denominator,
                "count": count,
                "share": count / max(denominator, 1),
            }
        )
    pd.DataFrame(rows).to_csv(
        os.path.join(out_dir("rule_audit/drug_rules"), "training_rates.csv"),
        index=False,
    )
    print(f"training windows {total_w:,} (neonatal {total_n:,})")


def _forest(ax, rows, xlabel, title, letter, scale=100.0):
    """Draws one difference and its interval per rule."""
    y = np.arange(len(rows))[::-1]
    ax.axvline(0, color="0.4", lw=0.6, ls=(0, (3, 2)), zorder=1)
    for position, row in zip(y, rows):
        excludes = (row["low"] > 0) or (row["high"] < 0)
        colour = (
            MODEL_MORE
            if (excludes and row["difference"] > 0)
            else MODEL_FEWER if excludes else "0.45"
        )
        ax.hlines(
            position,
            scale * row["low"],
            scale * row["high"],
            color=colour,
            lw=0.9,
            zorder=2,
        )
        ax.plot(
            scale * row["difference"],
            position,
            "o",
            ms=3.0,
            color=colour,
            markerfacecolor="white" if not excludes else colour,
            markeredgewidth=0.9,
            zorder=3,
        )
    ax.set_yticks(y)
    labels = [
        f"{row['label']}\n({100 * row['real']:.3f} / {100 * row['sim']:.3f}%)"
        for row in rows
    ]
    ax.set_yticklabels(labels, fontsize=5, linespacing=1.3)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xlabel(xlabel)
    panel_title(ax, letter, title)


def _panel_rules(ax):
    """Draws the sequence and patient-consistency rules."""
    v = pd.read_csv(
        os.path.join(out_dir("rule_audit/raw"), "violation_rates.csv")
    ).set_index("rule")
    death = v.loc["has_event_after_death"]
    rows = [
        {
            "label": "Event after a death",
            "real": death["real_rate"],
            "sim": death["sim_rate"],
            "difference": death["difference"],
            "low": death["low"],
            "high": death["high"],
        }
    ]
    a = pd.read_csv(os.path.join(out_dir("rule_audit/age_rule"), "age_rule.csv")).iloc[
        0
    ]
    rows.append(
        {
            "label": "Obstetric or prostate code, age <10",
            **{k: a[k] for k in ("difference", "low", "high")},
            "real": a["real_rate"],
            "sim": a["sim_rate"],
        }
    )
    pooled = pd.read_csv(
        os.path.join(out_dir("rule_audit/transitions"), "transitions_pooled.csv")
    ).set_index("rule")
    for key, label in (
        ("haemoglobin", "Hb change >5 g/dL in a day"),
        ("sodium", "Na change >10 mmol/L in a day"),
    ):
        r = pooled.loc[key]
        rows.append(
            {
                "label": label,
                "real": r["real_rate"],
                "sim": r["sim_rate"],
                "difference": r["difference"],
                "low": r["low"],
                "high": r["high"],
            }
        )
    _forest(
        ax,
        rows,
        "Generated minus real (percentage points)",
        "Sequence and patient-consistency rules",
        "a",
    )
    ax.set_xlim(-1.3, 0.75)


def _rate_rows(ax, rows, xlabel, title, letter, xmax):
    """Draws the training, test and generated rates of each rule."""
    y = np.arange(len(rows))[::-1]
    for position, row in zip(y, rows):
        ax.plot(
            1e6 * row["training"],
            position + 0.22,
            "D",
            ms=2.6,
            color=REAL_TRAINING,
            markerfacecolor="white",
            markeredgewidth=0.8,
            zorder=3,
        )
        ax.plot(
            1e6 * row["test"],
            position,
            "o",
            ms=2.8,
            color=REAL_TEST,
            markerfacecolor="white",
            markeredgewidth=0.8,
            zorder=3,
        )
        ax.hlines(
            position - 0.22,
            1e6 * row["low"],
            1e6 * row["high"],
            color=GENERATED,
            lw=0.9,
            zorder=2,
        )
        ax.plot(
            1e6 * row["gen"], position - 0.22, "s", ms=2.8, color=GENERATED, zorder=3
        )
        ax.text(
            1e6 * row["high"] + 0.02 * xmax,
            position - 0.22,
            f"{1e6 * row['gen']:.0f}",
            va="center",
            ha="left",
            fontsize=5,
            color=GENERATED,
        )
        if row["training"] > 0 or row["label"].startswith("SSRI"):
            ax.text(
                1e6 * row["training"] + 0.03 * xmax,
                position + 0.22,
                f"{1e6 * row['training']:.0f}",
                va="center",
                ha="left",
                fontsize=5,
                color=REAL_TRAINING,
            )
    ax.set_yticks(y)
    ax.set_yticklabels([row["label"] for row in rows], fontsize=5, linespacing=1.3)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xlim(-0.02 * xmax, xmax)
    ax.set_xlabel(xlabel)
    panel_title(ax, letter, title)


def _rate_legend(ax):
    """Draws the marker key of the per-million panels."""
    handles = [
        plt.Line2D(
            [],
            [],
            marker="D",
            ls="",
            ms=2.6,
            color=REAL_TRAINING,
            markerfacecolor="white",
            markeredgewidth=0.8,
            label="Real (training data)",
        ),
        plt.Line2D(
            [],
            [],
            marker="o",
            ls="",
            ms=2.8,
            color=REAL_TEST,
            markerfacecolor="white",
            markeredgewidth=0.8,
            label="Real (test data)",
        ),
        plt.Line2D(
            [], [], marker="s", ls="", ms=2.8, color=GENERATED, label="Generated"
        ),
    ]
    ax.legend(
        handles=handles,
        frameon=False,
        fontsize=5,
        loc="lower right",
        handletextpad=0.4,
        borderpad=0.2,
        labelspacing=0.35,
    )


def _load_drug_rules():
    """Reads the drug-rule summary and the training rates."""
    folder = out_dir("rule_audit/drug_rules")
    drug_rules = pd.read_csv(os.path.join(folder, "drug_rules.csv"))
    training = pd.read_csv(os.path.join(folder, "training_rates.csv")).set_index("rule")
    return drug_rules, training


def _ordered_pairs(drug_rules: pd.DataFrame) -> pd.DataFrame:
    """Orders the pairs by the real rate expected under independence."""
    pairs = drug_rules.loc[drug_rules["kind"] == "pair"].copy()
    pairs["_order"] = pairs["real_expected"].fillna(np.inf)
    return pairs.sort_values("_order", ascending=False)


def _panel_neonatal(ax, drug_rules, training):
    """Draws the drug classes usually avoided in neonates."""
    block = drug_rules.loc[drug_rules["kind"] == "neonatal"].set_index("rule")
    rows = [
        {
            "label": label,
            "training": training.loc[f"neonatal::{key}", "share"],
            "test": block.loc[key, "real_share"],
            "gen": block.loc[key, "gen_share"],
            "low": block.loc[key, "gen_low"],
            "high": block.loc[key, "gen_high"],
        }
        for key, label in NEONATAL
    ]
    _rate_rows(
        ax,
        rows,
        "Windows per million with an order,\nfirst 28 days of life",
        "Drugs usually avoided in neonates",
        "b",
        200,
    )
    _rate_legend(ax)


def _panel_pairs(ax, drug_rules, training):
    """Draws the 15 contraindicated pairs ordered on the same day."""
    pairs = _ordered_pairs(drug_rules)
    y = np.arange(len(pairs))[::-1]
    note = dict(textcoords="offset points", va="center", ha="left", fontsize=5)
    for position, (_, r) in zip(y, pairs.iterrows()):
        train = training.loc[f"pair::{r['rule']}", "share"]
        ax.plot(
            1e6 * train,
            position + 0.25,
            "D",
            ms=2.6,
            color=REAL_TRAINING,
            markerfacecolor="white",
            markeredgewidth=0.8,
            zorder=3,
        )
        ax.plot(
            1e6 * r["real_share"],
            position,
            "o",
            ms=2.8,
            color=REAL_TEST,
            markerfacecolor="white",
            markeredgewidth=0.8,
            zorder=3,
        )
        ax.hlines(
            position - 0.25,
            1e6 * r["gen_low"],
            1e6 * r["gen_high"],
            color=GENERATED,
            lw=0.9,
            zorder=2,
        )
        ax.plot(
            1e6 * r["gen_share"],
            position - 0.25,
            "s",
            ms=2.8,
            color=GENERATED,
            zorder=3,
        )
        gen = 1e6 * r["gen_share"]
        ax.annotate(
            f"{gen:.1f}" if gen < 10 else f"{gen:.0f}",
            (1e6 * r["gen_high"], position - 0.25),
            xytext=(3, 0),
            color=GENERATED,
            **note,
        )
        ax.annotate(
            f"{1e6 * r['real_share']:.0f}",
            (1e6 * r["real_share"], position),
            xytext=(3, 0),
            color=REAL_TEST,
            **note,
        )
        ax.annotate(
            f"{1e6 * train:.0f}",
            (1e6 * train, position + 0.25),
            xytext=(3, 0),
            color=REAL_TRAINING,
            **note,
        )
    ax.set_xscale("symlog", linthresh=1, linscale=0.5)
    ax.set_xlim(-0.3, 2e4)
    ax.set_xticks([0, 1, 10, 100, 1000, 10000])
    ax.set_xticklabels(["0", "1", "10", "100", "1,000", "10,000"])
    ax.set_yticks(y)
    ax.set_yticklabels(
        [PAIR_LABELS[rule] for rule in pairs["rule"]], fontsize=5, linespacing=1.3
    )
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.7, len(pairs) - 0.3)
    ax.set_xlabel("Windows per million with both drugs\non the same day")
    panel_title(ax, "c", "High-priority drug interactions")
    _rate_legend(ax)


def draw_supplementary_figure22():
    """Draws the rule-based audit."""
    set_figure_params()
    drug_rules, training = _load_drug_rules()
    fig = plt.figure(figsize=(cm_to_inch(18), cm_to_inch(14)))
    grid = fig.add_gridspec(2, 2)
    axes = [
        fig.add_subplot(grid[0, 0]),
        fig.add_subplot(grid[1, 0]),
        fig.add_subplot(grid[:, 1]),
    ]
    _panel_rules(axes[0])
    _panel_neonatal(axes[1], drug_rules, training)
    _panel_pairs(axes[2], drug_rules, training)
    align_panel_labels(fig, "ab")
    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
    fig.tight_layout(w_pad=2.4, h_pad=2.0)
    save_figure(fig, "SupplementaryFigure22", bbox_inches="tight")
    plt.close(fig)


def _number(x: float) -> str:
    """Formats a rate per million with two decimals."""
    return f"{x:,.2f}".replace("-", "−")


def make_supplementary_table12():
    """Writes the drug-rule rates and differences per million windows."""
    drug_rules, _ = _load_drug_rules()
    items = [("neonatal", key, label) for key, label in NEONATAL] + [
        ("pair", key, key) for key in _ordered_pairs(drug_rules)["rule"]
    ]
    rows = [
        [
            "Rule",
            "Item",
            "Real test data (per million)",
            "Generated data (per million)",
            "Generated − real (95% CI)",
        ]
    ]
    for kind, key, label in items:
        d = drug_rules.loc[drug_rules["kind"] == kind].set_index("rule").loc[key]
        rows.append(
            [
                (
                    "Order in the first 28 days of life"
                    if kind == "neonatal"
                    else "Same-day pair"
                ),
                TABLE_NAMES.get(label, label[0].upper() + label[1:]),
                _number(1e6 * d["real_share"]),
                _number(1e6 * d["gen_share"]),
                f"{_number(1e6 * d['difference'])} "
                f"({_number(1e6 * d['diff_low'])} to {_number(1e6 * d['diff_high'])})",
            ]
        )
    path = os.path.join(TABLES, "SupplementaryTable12.csv")
    with open(path, "w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows(rows)
    print(f"SupplementaryTable12 -> {path}")


def run():
    """Computes the intermediate results."""
    run_audit_raw()
    run_audit_summary()
    run_age_rule()
    run_transitions()
    run_transitions_pooled()
    run_hb_gaps()
    run_drug_rules()
    run_drug_rules_summary()
    run_training_rates()


def main():
    """Draws the figure or writes the table."""
    draw_supplementary_figure22()
