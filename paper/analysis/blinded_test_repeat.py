"""Repeated blinded discrimination test with diagnosis and discharge times removed"""

import os
import json
import sqlite3
import numpy as np
import pandas as pd
from . import blinded_test
from ..paths import RATING_DB, out_dir

CASE_SET = "repeated_test"
SEED = 20261201
EQUIVALENCE = (0.40, 0.60)
SURE = 2


def _load():
    """Reads the answered judgements of the submitted sessions and flags cases shown identically."""
    con = sqlite3.connect(f"file:{RATING_DB}?mode=ro", uri=True)
    judgements = pd.read_sql_query(
        """
        select u.username as rater,
               a.case_id as "case", a."order" as position,
               a.real_side, r.choice, r.confidence, r.recognized_patient,
               k.is_core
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
    progress = pd.read_sql_query(
        """
        select u.username as rater, s.submitted_at, count(a.id) as n_assigned,
               count(r.id) as n_answered
        from rating_ratingsession s
        join auth_user u on u.id = s.user_id
        join rating_ratingcaseset c on c.id = s.case_set_id
        left join rating_ratingassignment a on a.session_id = s.id
        left join rating_ratingresponse r on r.assignment_id = a.id
        where s.is_effective = 1 and c.name = ?
        group by u.username
        """,
        con,
        params=(CASE_SET,),
    )
    identical = {
        case: json.loads(real) == json.loads(sim)
        for case, real, sim in con.execute(
            "select k.id, k.real_payload, k.sim_payload from rating_ratingcase k "
            "join rating_ratingcaseset c on c.id = k.case_set_id where c.name = ?",
            (CASE_SET,),
        )
    }
    con.close()
    judgements = judgements.loc[judgements["choice"].isin(["a", "b"])].copy()
    judgements["correct"] = (judgements["choice"] == judgements["real_side"]).astype(
        int
    )
    judgements["identical"] = judgements["case"].map(identical).astype(bool)
    return judgements, progress, identical


def _kappa_on_common(judgements: pd.DataFrame, n_raters: int) -> dict:
    """Gets Fleiss' kappa on the common cases answered by every rater."""
    core = judgements.loc[judgements["is_core"] == 1]
    counts = core.assign(
        picked=np.where(core["correct"] == 1, "real", "generated")
    ).pivot_table(
        index="case", columns="picked", values="rater", aggfunc="count", fill_value=0
    )
    full = counts.loc[counts.sum(axis=1) == n_raters]
    return {
        "n_common_cases": int(len(full)),
        "fleiss_kappa": (
            blinded_test._fleiss_kappa(full.to_numpy(float))
            if len(full) and n_raters > 1
            else float("nan")
        ),
    }


def _previous_discharge_times(folder: str) -> pd.DataFrame:
    """Summarizes the displayed discharge times in the cases of the first test."""
    con = sqlite3.connect(f"file:{RATING_DB}?mode=ro", uri=True)
    cases = con.execute(
        "select distinct k.id, k.real_payload, k.sim_payload from rating_ratingcase k "
        "join rating_ratingcaseset c on c.id = k.case_set_id "
        "join rating_ratingassignment a on a.case_id = k.id "
        "join rating_ratingsession s on a.session_id = s.id "
        "where c.name = ? and s.is_effective = 1",
        (blinded_test.CASE_SET,),
    ).fetchall()
    con.close()
    times = [
        (arm, row["time"])
        for _, real, sim in cases
        for arm, payload in (("real", real), ("generated", sim))
        for row in json.loads(payload)
        if row["kind"] == "discharge"
    ]
    df = pd.DataFrame(times, columns=["arm", "time"])
    df["minutes"] = df["time"].str[:2].astype(int) * 60 + df["time"].str[3:].astype(int)
    rows = []
    for arm, g in df.groupby("arm"):
        q = g["minutes"].quantile([0.25, 0.5, 0.75]).round().astype(int)
        rows.append(
            {
                "arm": arm,
                "n_cases": len(cases),
                "n_discharges": len(g),
                "n_on_the_hour": int((g["minutes"] % 60 == 0).sum()),
                **{
                    name: f"{v // 60:02d}:{v % 60:02d}"
                    for name, v in zip(("q1", "median", "q3"), q)
                },
            }
        )
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(folder, "previous_discharge_times.csv"), index=False)
    print(table.to_string(index=False))
    return table


PER_RATER = ("raters", "b_sure_per_rater", "identical_judgements")


def run():
    """Computes the intermediate results."""
    judgements, progress, identical = _load()
    folder = out_dir("blinded_test/repeat")
    _previous_discharge_times(folder)
    print(progress.drop(columns="rater").to_string(index=False))
    raters = sorted(judgements["rater"].unique())
    summary, rows = {"raters": raters}, []
    primary = blinded_test._accuracy_row("primary: pooled", judgements, SEED)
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
            blinded_test._accuracy_row(
                f"a: {rater}",
                judgements.loc[judgements["rater"] == rater],
                SEED + 10 + i,
            )
        )
    for level, name in ((SURE, "sure"), (1, "probably")):
        rows.append(
            blinded_test._accuracy_row(
                f"b: {name}",
                judgements.loc[judgements["confidence"] == level],
                SEED + 40 + level,
            )
        )
    summary["b_sure_per_rater"] = (
        judgements.groupby("rater")["confidence"]
        .apply(lambda c: int((c == SURE).sum()))
        .to_dict()
    )
    summary["c"] = _kappa_on_common(judgements, len(raters))
    rows.append(
        blinded_test._accuracy_row(
            "c: common cases", judgements.loc[judgements["is_core"] == 1], SEED + 60
        )
    )
    recognised = (
        pd.to_numeric(judgements["recognized_patient"], errors="coerce")
        .fillna(0)
        .astype(bool)
    )
    summary["d_recognised"] = int(recognised.sum())
    summary["d_share_recognised"] = float(recognised.mean())
    rows.append(
        blinded_test._accuracy_row(
            "d: recognised cases removed", judgements.loc[~recognised], SEED + 70
        )
    )
    summary["identical_cases_in_set"] = int(sum(identical.values()))
    summary["identical_judgements"] = (
        judgements.groupby("rater")["identical"].sum().astype(int).to_dict()
    )
    rows.append(
        blinded_test._accuracy_row(
            "sensitivity: identical display removed",
            judgements.loc[~judgements["identical"]],
            SEED + 80,
        )
    )
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(folder, "accuracy_table.csv"), index=False)
    with open(os.path.join(folder, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=float)
    # NOTE: Per-rater rows and keys hold user names; they are not printed
    shown = ~table["analysis"].str.startswith("a: ")
    print(table.loc[shown].round(3).to_string(index=False))
    print(
        json.dumps(
            {k: v for k, v in summary.items() if k not in PER_RATER},
            indent=1,
            ensure_ascii=False,
            default=float,
        )
    )
