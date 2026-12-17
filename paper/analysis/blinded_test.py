"""Blinded discrimination between real and generated timelines: case sets and the first test"""

import os
import re
import json
import pickle
import random
import sqlite3
from datetime import timedelta
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from watcher.utils.paletes import CUSTOM_PALETTES
from ..paths import MC_RUN, RATING_DB, RATING_SCREENSHOT, out_dir
from ..style import panel_title

CASE_SET = "first_test"
CASE_SEED = 20260924
N_CORE = 15
N_UNIQUE_PER_RATER = 75
N_RATERS = 6
HORIZON_HOURS = 168
TIME_OF_EVAL = timedelta(hours=12)
PROMPT_DAYS = 7
LOS_BANDS = ((7, "los_under_7d"), (30, "los_7_to_29d"), (None, "los_30d_or_more"))
CATECHOLAMINE_PREFIX = "C01CA"
ORDER_TYPES = (4, 5)
HIDDEN_TYPES = (0, 7)
RECORD_KINDS = {
    0: "demographics",
    1: "admission",
    2: "discharge",
    3: "diagnosis",
    4: "medication",
    5: "medication",
    6: "lab",
    7: "end",
}
SPECIALTY_GROUPS = {
    "medical": (
        "01",
        "03",
        "04",
        "05",
        "06",
        "07",
        "08",
        "34",
        "35",
        "41",
        "42",
        "45",
        "47",
        "48",
        "51",
        "52",
        "53",
        "54",
        "70",
        "71",
        "72",
        "73",
        "74",
        "75",
        "79",
    ),
    "surgical": (
        "10",
        "11",
        "12",
        "13",
        "14",
        "15",
        "16",
        "78",
        "7A",
        "7B",
        "7C",
        "80",
        "81",
        "82",
    ),
    "pediatrics": ("09", "17"),
    "obgyn": ("23", "24", "25"),
    "er": ("39",),
    "others": (
        "02",
        "18",
        "19",
        "20",
        "21",
        "22",
        "26",
        "27",
        "28",
        "30",
        "31",
        "33",
        "36",
        "37",
        "38",
        "40",
        "43",
        "44",
        "46",
        "49",
        "50",
        "76",
        "77",
        "83",
        "84",
        "85",
        "86",
        "87",
        "88",
        "8G",
        "8H",
        "8J",
        "8K",
        "90",
        "98",
        "9Z",
    ),
}

N_RESAMPLING = 1000
N_PERMUTATIONS = 100000
SEED = 20260923
EQUIVALENCE = (0.40, 0.60)
SURE = 2
TIME_WORDS = re.compile(
    r"0:00|00:00|０:００|0時|時刻|深夜|夜中|日付|midnight|timestamp|time", re.I
)

POINT = CUSTOM_PALETTES["ac_blue"][3]
POOLED = "0.2"
CHANCE = "0.6"


def _connect():
    """Opens the rating database read-only."""
    return sqlite3.connect(f"file:{RATING_DB}?mode=ro", uri=True)


def _specialty_group(dept_code) -> str:
    """Names the specialty group of a departmental code."""
    code = str(dept_code) if dept_code else ""
    for group, prefixes in SPECIALTY_GROUPS.items():
        if code.startswith(prefixes):
            return group
    return "others"


def _length_of_stay_band(time_adm, time_dsc) -> str:
    """Names the length-of-stay band of an admission."""
    days = (time_dsc - time_adm).days
    for limit, name in LOS_BANDS:
        if limit is None or days < limit:
            return name
    return LOS_BANDS[-1][1]


def _used_catecholamine(full, time_adm, time_dsc) -> bool:
    """Tells whether a catecholamine was ordered during the admission."""
    window = full.loc[
        (full["age"] >= time_adm)
        & (full["age"] <= time_dsc)
        & (full["type"].isin(ORDER_TYPES))
    ]
    if window.empty:
        return False
    return bool(window["code"].astype(str).str.startswith(CATECHOLAMINE_PREFIX).any())


def _allocate(counts: dict, n_wanted: int) -> dict:
    """Splits n_wanted between strata in proportion to their sizes, by largest remainders."""
    total = sum(counts.values())
    if total == 0:
        return {}
    n_wanted = min(n_wanted, total)
    exact = {k: n_wanted * v / total for k, v in counts.items()}
    taken = {k: min(int(v), counts[k]) for k, v in exact.items()}
    remaining = n_wanted - sum(taken.values())
    order = sorted(
        exact, key=lambda k: (exact[k] - int(exact[k]), counts[k]), reverse=True
    )
    i = 0
    while remaining > 0 and order:
        k = order[i % len(order)]
        if taken[k] < counts[k]:
            taken[k] += 1
            remaining -= 1
        elif all(taken[j] >= counts[j] for j in order):
            break
        i += 1
    return taken


def _header(full, dept_adm, eval_time, eval_day) -> dict:
    """Builds the de-identified header shown above the timelines."""
    sex = "unknown"
    for _, row in full.loc[full["type"] == 0].iterrows():
        code = str(row["code"])
        if code == "[M]":
            sex = "male"
        elif code == "[F]":
            sex = "female"
    return {
        "age_years": int(eval_time.days // 365),
        "sex": sex,
        "specialty": _specialty_group(dept_adm),
        "admission_day": eval_day,
    }


def _project(df, eval_time) -> list:
    """Projects a frame onto the rows a rater sees, with times to the minute."""
    rows = []
    for _, r in df.sort_values("age").iterrows():
        age = r["age"]
        seconds = int(age.total_seconds())
        hour, minute = (seconds // 3600) % 24, (seconds // 60) % 60
        rows.append(
            {
                "day": int(age.days) - int(eval_time.days),
                "time": f"{hour:02d}:{minute:02d}",
                "kind": RECORD_KINDS.get(int(r["type"]), "other"),
                "code": "" if r["code"] is None else str(r["code"]),
                "text": "" if r["text"] is None else str(r["text"]),
                "result": "" if r["result"] is None else str(r["result"]),
            }
        )
    return rows


def _build_case(patient_no, patient_dir, adm, days, horizon, rng):
    """Draws the evaluation day and the trajectory and builds one case, or returns None."""
    eval_day = int(rng.choice(days)[len("day") : -len(".pkl")])
    with open(os.path.join(patient_dir, adm, "admission_info.pkl"), "rb") as f:
        time_adm, _, _, dept_adm = pickle.load(f)
    eval_time = timedelta(days=time_adm.days) + timedelta(days=eval_day) + TIME_OF_EVAL
    eval_end = eval_time + horizon
    full = pd.read_pickle(os.path.join(patient_dir, "full_timeline.pkl"))
    sim = pd.read_pickle(os.path.join(patient_dir, adm, f"day{eval_day}.pkl"))
    shown = full.loc[~full["type"].isin(HIDDEN_TYPES)]
    sim = sim.loc[~sim["type"].isin(HIDDEN_TYPES)]
    past = shown.loc[
        (shown["age"] <= eval_time)
        & (shown["age"] > eval_time - timedelta(days=PROMPT_DAYS))
    ]
    real = shown.loc[(shown["age"] > eval_time) & (shown["age"] <= eval_end)]
    trajectories = sorted(sim["patient_id"].unique().tolist())
    if not trajectories:
        return None
    trajectory = rng.choice(trajectories)
    sim_one = sim.loc[
        (sim["age"] > eval_time)
        & (sim["age"] <= eval_end)
        & (sim["patient_id"] == trajectory)
    ]
    if real.empty or sim_one.empty:
        return None
    return {
        "header": _header(full, dept_adm, eval_time, eval_day),
        "prompt_payload": _project(past, eval_time),
        "real_payload": _project(real, eval_time),
        "sim_payload": _project(sim_one, eval_time),
        "provenance": {
            "patient_no": patient_no,
            "admission": adm,
            "eval_day": eval_day,
            "trajectory": trajectory,
        },
    }


def _stored_cases() -> list:
    """Reads the cases of the first test in the order they were built."""
    con = _connect()
    rows = con.execute(
        "select k.header, k.prompt_payload, k.real_payload, k.sim_payload, "
        "k.provenance, k.is_core from rating_ratingcase k "
        "join rating_ratingcaseset s on s.id = k.case_set_id "
        "where s.name = ? order by k.created_at",
        (CASE_SET,),
    ).fetchall()
    con.close()
    keys = ("header", "prompt_payload", "real_payload", "sim_payload", "provenance")
    return [
        {**{k: json.loads(v) for k, v in zip(keys, r[:5])}, "is_core": bool(r[5])}
        for r in rows
    ]


def run_rating_cases():
    """Samples the rating cases, stratified by length of stay, specialty and catecholamine use."""
    n_wanted = N_CORE + N_UNIQUE_PER_RATER * N_RATERS
    horizon = timedelta(hours=HORIZON_HOURS)
    rng = random.Random(CASE_SEED)
    patient_list = pd.read_pickle(os.path.join(MC_RUN, "patient_list.pkl"))
    candidates = []
    for patient_no, row in patient_list.iterrows():
        patient_dir = os.path.join(MC_RUN, row["path"])
        admissions = sorted(
            d for d in os.listdir(patient_dir) if d.startswith("admission")
        )
        if not admissions:
            continue
        full = pd.read_pickle(os.path.join(patient_dir, "full_timeline.pkl"))
        usable = []
        for adm in admissions:
            adm_dir = os.path.join(patient_dir, adm)
            days = sorted(
                f
                for f in os.listdir(adm_dir)
                if f.startswith("day") and f.endswith(".pkl")
            )
            if not days:
                continue
            with open(os.path.join(adm_dir, "admission_info.pkl"), "rb") as f:
                time_adm, time_dsc, _, dept_adm = pickle.load(f)
            usable.append((adm, days, time_adm, time_dsc, dept_adm))
        if not usable:
            continue
        adm, days, time_adm, time_dsc, dept_adm = rng.choice(usable)
        stratum = (
            _length_of_stay_band(time_adm, time_dsc),
            str(dept_adm) if dept_adm else "unknown_specialty",
            (
                "catecholamine"
                if _used_catecholamine(full, time_adm, time_dsc)
                else "no_catecholamine"
            ),
        )
        candidates.append((stratum, str(patient_no), patient_dir, adm, days))
    by_stratum = {}
    for cand in candidates:
        by_stratum.setdefault(cand[0], []).append(cand)
    quota = _allocate({k: len(v) for k, v in by_stratum.items()}, n_wanted)
    selected = []
    for stratum in sorted(by_stratum):
        pool = list(by_stratum[stratum])
        rng.shuffle(pool)
        selected.extend(pool[: quota.get(stratum, 0)])
    rng.shuffle(selected)
    cases = []
    for _, patient_no, patient_dir, adm, days in selected:
        built = _build_case(patient_no, patient_dir, adm, days, horizon, rng)
        if built is not None:
            cases.append({**built, "is_core": len(cases) < N_CORE})
    with open(os.path.join(out_dir("blinded_test/first"), "cases.pkl"), "wb") as f:
        pickle.dump(cases, f, protocol=4)
    stored = _stored_cases()
    same = sum(a == b for a, b in zip(cases, stored))
    print(
        f"rating cases: {len(cases)} built, {same} of {len(stored)} identical to the "
        f"{CASE_SET} set in the rating database"
    )


def _arm_facts(rows: list) -> dict:
    """Gets the time-stamp facts of one arm of one case."""
    diagnoses = [r for r in rows if r["kind"] == "diagnosis"]
    discharge_days = {r["day"] for r in rows if r["kind"] == "discharge"}
    at_midnight = [r for r in diagnoses if r["time"] == "00:00"]
    facts = {
        "n_rows": len(rows),
        "n_diagnoses": len(diagnoses),
        "n_dx_0000": len(at_midnight),
        "n_dx_hour0": sum(r["time"].startswith("00:") for r in diagnoses),
        "n_dx_0000_on_discharge_day": sum(
            r["day"] in discharge_days for r in at_midnight
        ),
        "discharged": bool(discharge_days),
        "dx_on_discharge_day": any(r["day"] in discharge_days for r in diagnoses),
    }
    for kind in ("diagnosis", "medication", "lab", "discharge"):
        of_kind = [r for r in rows if r["kind"] == kind]
        facts[f"n_{kind}"] = len(of_kind)
        facts[f"n_{kind}_round"] = sum(r["time"].endswith(":00") for r in of_kind)
    return facts


def _load_judgements():
    """Reads the judgements of the submitted sessions and the time-stamp facts of every case."""
    con = _connect()
    judgements = pd.read_sql_query(
        """
        select u.username as rater,
               a.case_id as "case", a."order" as position,
               a.real_side, r.choice, r.confidence, r.recognized_patient,
               r.basis, k.is_core
        from rating_ratingresponse r
        join rating_ratingassignment a on r.assignment_id = a.id
        join rating_ratingsession s on a.session_id = s.id
        join auth_user u on u.id = s.user_id
        join rating_ratingcase k on k.id = a.case_id
        join rating_ratingcaseset c on c.id = s.case_set_id
        where s.is_effective = 1 and s.submitted_at is not null and c.name = ?
        """,
        con,
        params=(CASE_SET,),
    )
    assigned = pd.read_sql_query(
        """
        select u.username as rater, count(*) as n_assigned
        from rating_ratingassignment a
        join rating_ratingsession s on a.session_id = s.id
        join auth_user u on u.id = s.user_id
        join rating_ratingcaseset c on c.id = s.case_set_id
        where s.is_effective = 1 and s.submitted_at is not null and c.name = ?
        group by u.username
        """,
        con,
        params=(CASE_SET,),
    )
    rows = []
    for case, real, sim in con.execute(
        "select k.id, k.real_payload, k.sim_payload from rating_ratingcase k "
        "join rating_ratingcaseset c on c.id = k.case_set_id where c.name = ?",
        (CASE_SET,),
    ):
        record = {"case": case}
        for arm, payload in (("real", real), ("sim", sim)):
            record.update(
                {f"{arm}_{k}": v for k, v in _arm_facts(json.loads(payload)).items()}
            )
        rows.append(record)
    con.close()
    judgements = judgements.loc[judgements["choice"].isin(["a", "b"])].copy()
    judgements["correct"] = (judgements["choice"] == judgements["real_side"]).astype(
        int
    )
    judgements["has_time_note"] = (
        judgements["basis"].fillna("").map(lambda t: bool(TIME_WORDS.search(t)))
    )
    judgements = judgements.drop(columns=["basis"])
    return judgements, pd.DataFrame(rows), assigned


def _cluster_bootstrap(correct: np.ndarray, clusters: np.ndarray, seed: int):
    """Gets the percentile 95% CI of an accuracy, resampling cases."""
    rng = np.random.default_rng(seed)
    labels, index = np.unique(clusters, return_inverse=True)
    sums = np.bincount(index, weights=correct, minlength=len(labels))
    counts = np.bincount(index, minlength=len(labels))
    draws = rng.integers(0, len(labels), size=(N_RESAMPLING, len(labels)))
    estimates = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return float(np.percentile(estimates, 2.5)), float(np.percentile(estimates, 97.5))


def _accuracy_row(label: str, block: pd.DataFrame, seed: int) -> dict:
    """Gets the accuracy of a block of judgements with its case-level interval."""
    if block.empty:
        return {"analysis": label, "n_judgements": 0}
    low, high = _cluster_bootstrap(
        block["correct"].to_numpy(float), block["case"].to_numpy(), seed
    )
    return {
        "analysis": label,
        "accuracy": float(block["correct"].mean()),
        "ci_low": low,
        "ci_high": high,
        "n_correct": int(block["correct"].sum()),
        "n_judgements": int(len(block)),
        "n_cases": int(block["case"].nunique()),
    }


def _difference_ci(block: pd.DataFrame, flag: str, seed: int):
    """Gets the accuracy with the flag minus without it, with a case-level interval."""
    rng = np.random.default_rng(seed)
    cases = block["case"].unique()
    by_case = {c: g for c, g in block.groupby("case")}
    point = (
        block.loc[block[flag], "correct"].mean()
        - block.loc[~block[flag], "correct"].mean()
    )
    estimates = []
    for _ in range(N_RESAMPLING):
        sample = pd.concat([by_case[c] for c in rng.choice(cases, size=len(cases))])
        with_flag = sample.loc[sample[flag], "correct"]
        without = sample.loc[~sample[flag], "correct"]
        if len(with_flag) and len(without):
            estimates.append(with_flag.mean() - without.mean())
    return (
        float(point),
        float(np.percentile(estimates, 2.5)),
        float(np.percentile(estimates, 97.5)),
    )


def _fleiss_kappa(table: np.ndarray) -> float:
    """Gets Fleiss' kappa for a cases by categories count table."""
    n = table.sum(axis=1)[0]
    p_j = table.sum(axis=0) / table.sum()
    p_i = ((table**2).sum(axis=1) - n) / (n * (n - 1))
    p_bar, p_e = p_i.mean(), (p_j**2).sum()
    return float((p_bar - p_e) / (1 - p_e)) if p_e < 1 else float("nan")


def _error_position_test(positions: np.ndarray, errors: np.ndarray, seed: int):
    """Tests by permutation whether errors sit earlier than correct answers."""
    if errors.sum() == 0 or errors.sum() == len(errors):
        return float("nan")
    rng = np.random.default_rng(seed)
    observed = positions[errors == 1].mean()
    k = int(errors.sum())
    null = np.array(
        [
            rng.choice(positions, size=k, replace=False).mean()
            for _ in range(N_PERMUTATIONS)
        ]
    )
    return float((np.sum(null <= observed) + 1) / (N_PERMUTATIONS + 1))


def run_blinded_study():
    """Analyses the ratings: pre-specified accuracy and the post hoc time-stamp cue."""
    judgements, cases, assigned = _load_judgements()
    judgements = judgements.merge(cases, on="case", how="left")
    judgements["cue"] = (judgements["real_n_dx_0000"] > 0) & (
        judgements["sim_n_dx_0000"] == 0
    )
    judgements["reverse_cue"] = (judgements["sim_n_dx_0000"] > 0) & (
        judgements["real_n_dx_0000"] == 0
    )
    raters = sorted(judgements["rater"].unique())
    summary, rows = {}, []

    primary = _accuracy_row("primary: pooled", judgements, SEED)
    rows.append(primary)
    summary["primary"] = {
        **primary,
        "equivalence_range": EQUIVALENCE,
        "within_range": bool(
            EQUIVALENCE[0] <= primary["ci_low"] and primary["ci_high"] <= EQUIVALENCE[1]
        ),
    }
    for i, rater in enumerate(raters):
        rows.append(
            _accuracy_row(
                f"a: {rater}",
                judgements.loc[judgements["rater"] == rater],
                SEED + 10 + i,
            )
        )
    for level, name in ((SURE, "sure"), (1, "probably")):
        rows.append(
            _accuracy_row(
                f"b: {name}",
                judgements.loc[judgements["confidence"] == level],
                SEED + 40 + level,
            )
        )
    sure = judgements["confidence"] == SURE
    summary["b_share_sure"] = float(sure.mean())
    summary["b_share_sure_wrong"] = float(1 - judgements.loc[sure, "correct"].mean())
    summary["b_sure_per_rater"] = (
        judgements.groupby("rater")["confidence"]
        .apply(lambda c: int((c == SURE).sum()))
        .to_dict()
    )
    core = judgements.loc[judgements["is_core"] == 1]
    counts = core.assign(
        picked=np.where(core["correct"] == 1, "real", "generated")
    ).pivot_table(
        index="case", columns="picked", values="rater", aggfunc="count", fill_value=0
    )
    full = counts.loc[counts.sum(axis=1) == len(raters)]
    summary["c_common_cases"] = int(len(full))
    summary["c_fleiss_kappa"] = (
        _fleiss_kappa(full.to_numpy(float)) if len(full) else float("nan")
    )
    rows.append(_accuracy_row("c: common cases", core, SEED + 60))
    summary["d_recognised"] = int(
        pd.to_numeric(judgements["recognized_patient"], errors="coerce").fillna(0).sum()
    )
    summary["e_complete_sessions"] = assigned.set_index("rater")["n_assigned"].to_dict()
    summary["e_answered"] = judgements.groupby("rater").size().to_dict()

    t1 = {}
    for arm in ("real", "sim"):
        a = cases
        t1[arm] = {
            "cases": int(len(a)),
            "share_dx_rows_at_0000": float(
                a[f"{arm}_n_dx_0000"].sum() / a[f"{arm}_n_diagnoses"].sum()
            ),
            "share_dx_rows_in_hour0": float(
                a[f"{arm}_n_dx_hour0"].sum() / a[f"{arm}_n_diagnoses"].sum()
            ),
            "share_cases_with_dx_0000": float((a[f"{arm}_n_dx_0000"] > 0).mean()),
            "share_0000_dx_on_discharge_day": float(
                a[f"{arm}_n_dx_0000_on_discharge_day"].sum()
                / max(a[f"{arm}_n_dx_0000"].sum(), 1)
            ),
            "share_discharged": float(a[f"{arm}_discharged"].mean()),
            "share_discharges_with_dx_on_discharge_day": float(
                a.loc[a[f"{arm}_discharged"], f"{arm}_dx_on_discharge_day"].mean()
            ),
            "round_minute_share": {
                kind: float(
                    a[f"{arm}_n_{kind}_round"].sum()
                    / max(a[f"{arm}_n_{kind}"].sum(), 1)
                )
                for kind in ("diagnosis", "medication", "lab", "discharge")
            },
        }
    cue_case = (cases["real_n_dx_0000"] > 0) & (cases["sim_n_dx_0000"] == 0)
    reverse_case = (cases["sim_n_dx_0000"] > 0) & (cases["real_n_dx_0000"] == 0)
    t1["cases_with_cue"] = int(cue_case.sum())
    t1["cases_with_reverse_cue"] = int(reverse_case.sum())
    t1["cue_cases_discharged_in_real_arm"] = float(
        cases.loc[cue_case, "real_discharged"].mean()
    )
    t1["median_rows_real_arm"] = {
        "cue": float(cases.loc[cue_case, "real_n_rows"].median()),
        "no_cue": float(cases.loc[~cue_case, "real_n_rows"].median()),
    }
    t1["judged_cases_with_cue"] = int(
        judgements.loc[judgements["cue"], "case"].nunique()
    )
    t1["judged_cases"] = int(judgements["case"].nunique())
    summary["T1_time_stamp"] = t1

    rows.append(
        _accuracy_row("T2: cue cases", judgements.loc[judgements["cue"]], SEED + 100)
    )
    rows.append(
        _accuracy_row(
            "T2: cue-free cases", judgements.loc[~judgements["cue"]], SEED + 101
        )
    )
    for i, rater in enumerate(raters):
        own = judgements.loc[judgements["rater"] == rater]
        rows.append(
            _accuracy_row(f"T2: {rater}, cue", own.loc[own["cue"]], SEED + 110 + i)
        )
        rows.append(
            _accuracy_row(
                f"T2: {rater}, cue-free", own.loc[~own["cue"]], SEED + 120 + i
            )
        )
    point, low, high = _difference_ci(judgements, "cue", SEED + 130)
    summary["T2_difference_cue_minus_cue_free"] = {
        "estimate": point,
        "ci_low": low,
        "ci_high": high,
    }
    summary["T2_reverse_cue_judgements"] = int(judgements["reverse_cue"].sum())

    t3 = {}
    for rater in raters + ["pooled"]:
        own = (
            judgements
            if rater == "pooled"
            else judgements.loc[judgements["rater"] == rater]
        )
        on_cue = own.loc[own["cue"]]
        t3[rater] = {
            "rule_expected_accuracy": float(
                (own["cue"].sum() * 1.0 + (~own["cue"]).sum() * 0.5) / len(own)
            ),
            "observed_accuracy": float(own["correct"].mean()),
            "share_cue_cases_following_rule": (
                float(on_cue["correct"].mean()) if len(on_cue) else float("nan")
            ),
            "n_cue": int(len(on_cue)),
        }
    summary["T3_cue_rule"] = t3

    t4 = {}
    for i, rater in enumerate(raters):
        on_cue = judgements.loc[
            (judgements["rater"] == rater) & judgements["cue"]
        ].sort_values("position")
        errors = 1 - on_cue["correct"].to_numpy()
        rank = np.arange(1, len(on_cue) + 1)
        last_error = int(rank[errors == 1].max()) if errors.any() else 0
        t4[rater] = {
            "n_cue_cases": int(len(on_cue)),
            "n_errors": int(errors.sum()),
            "error_ranks": rank[errors == 1].tolist(),
            "correct_after_last_error": (
                f"{int((on_cue['correct'].to_numpy()[rank > last_error]).sum())}"
                f"/{int((rank > last_error).sum())}"
            ),
            "p_errors_earlier": _error_position_test(
                rank.astype(float), errors, SEED + 200 + i
            ),
        }
    summary["T4_error_positions"] = t4

    summary["T5_notes_mentioning_time"] = (
        judgements.groupby("rater")["has_time_note"].sum().astype(int).to_dict()
    )
    summary["T5_accuracy_with_time_note"] = (
        float(judgements.loc[judgements["has_time_note"], "correct"].mean())
        if judgements["has_time_note"].any()
        else None
    )

    folder = out_dir("blinded_test/first")
    pd.DataFrame(rows).to_csv(os.path.join(folder, "accuracy_table.csv"), index=False)
    with open(os.path.join(folder, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=float)
    print(
        f"blinded study: pooled accuracy {primary['accuracy']:.3f} "
        f"({primary['ci_low']:.3f}-{primary['ci_high']:.3f}), "
        f"{primary['n_judgements']} judgements"
    )


def _load_accuracy():
    """Reads the accuracy table and orders the raters by accuracy."""
    table = pd.read_csv(
        os.path.join(out_dir("blinded_test/first"), "accuracy_table.csv")
    ).set_index("analysis")
    raters = [k.split(": ", 1)[1] for k in table.index if k.startswith("a: ")]
    raters = sorted(raters, key=lambda r: -table.loc[f"a: {r}", "accuracy"])
    return table, raters


def _draw_points(ax, rows, y, marker, colour, ms=2.5, label=None):
    """Draws accuracies with their intervals."""
    est = rows["accuracy"].to_numpy()
    ax.errorbar(
        est,
        y,
        xerr=[est - rows["ci_low"].to_numpy(), rows["ci_high"].to_numpy() - est],
        fmt=marker,
        ms=ms,
        color=colour,
        lw=0.8,
        capsize=0,
        label=label,
    )


def _style_axis(ax, labels):
    """Sets the chance line, the rater labels and the accuracy axis."""
    ax.axvline(0.5, color=CHANCE, lw=0.5, ls=(0, (2, 2)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share identifying the real continuation")


def _panel_interface(ax):
    """Draws the screenshot of the assessment interface."""
    ax.imshow(plt.imread(RATING_SCREENSHOT), interpolation="lanczos")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_color("0.75")
        side.set_linewidth(0.5)
    panel_title(ax, "a", "Assessment interface")


def _panel_accuracy(ax, table, raters):
    """Draws the accuracy by rater and pooled."""
    labels = [f"Rater {i + 1}" for i in range(len(raters))] + ["Pooled"]
    ax.axvspan(0.4, 0.6, color="0.92", zorder=0)
    _draw_points(
        ax, table.loc[[f"a: {r}" for r in raters]], np.arange(len(raters)), "o", POINT
    )
    _draw_points(ax, table.loc[["primary: pooled"]], [len(raters)], "D", POOLED, ms=3)
    _style_axis(ax, labels)
    panel_title(ax, "b", "Accuracy in identifying real timelines")


def _panel_cue(ax, table, raters):
    """Draws the accuracy with and without the time-stamp cue."""
    labels = [f"Rater {i + 1}" for i in range(len(raters))] + ["Pooled"]
    offset = 0.18
    for shift, suffix, pooled, marker, colour, name in (
        (
            -offset,
            "cue",
            "T2: cue cases",
            "o",
            CUSTOM_PALETTES["ac_red"][3],
            "00:00 diagnosis in real continuation only",
        ),
        (offset, "cue-free", "T2: cue-free cases", "s", POINT, "Other cases"),
    ):
        rows = table.loc[[f"T2: {r}, {suffix}" for r in raters] + [pooled]]
        _draw_points(
            ax, rows, np.arange(len(labels)) + shift, marker, colour, label=name
        )
    _style_axis(ax, labels)
    ax.legend(
        frameon=False,
        fontsize=5,
        loc="upper left",
        handletextpad=0.3,
        borderpad=0.1,
        labelspacing=0.25,
    )
    panel_title(ax, "c", "Identification accuracy by timestamp cue")


def run():
    """Computes the intermediate results."""
    run_rating_cases()
    run_blinded_study()
