"""Clinician plausibility and error-flag rating of generated timelines alone"""

import os
import json
import sqlite3
from itertools import combinations
import pandas as pd
from ..paths import PLAUSIBILITY_DB, out_dir

CASE_SET = "plausibility"
QUESTIONS = ["q1", "q2", "q3", "q4", "q5"]
QUESTION_LABELS = {
    "q1": "Overall course clinically plausible",
    "q2": "Diagnoses, medication and laboratory findings consistent",
    "q3": "Laboratory values, including units, plausible",
    "q4": "Order and timing of events natural",
    "q5": "Follows plausibly from the patient's state before generation",
}
SCORES = [1, 2, 3, 4, 5]
NOTE_CATEGORIES = "note_categories.csv"


def _load():
    """Reads the responses of the submitted sessions with the case headers."""
    con = sqlite3.connect(f"file:{PLAUSIBILITY_DB}?mode=ro", uri=True)
    df = pd.read_sql_query(
        """
        select u.username as rater, a.case_id as "case", a."order" as position,
               r.q1, r.q2, r.q3, r.q4, r.q5, r.error_flag, r.error_note,
               r.realistic_note, r.recognized_patient, k.header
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
    con.close()
    for col in ("error_note", "realistic_note"):
        df[col] = df[col].fillna("").str.strip()
    df["error_flag"] = df["error_flag"].fillna(0).astype(int)
    return df, progress


def _distributions(df: pd.DataFrame) -> pd.DataFrame:
    """Counts each score and describes each question."""
    rows = []
    for q in QUESTIONS:
        s = df[q].dropna().astype(int)
        row = {"question": q, "label": QUESTION_LABELS[q], "n": int(len(s))}
        row.update({f"n_{k}": int((s == k).sum()) for k in SCORES})
        row.update(
            {
                "mean": float(s.mean()),
                "sd": float(s.std(ddof=1)) if len(s) > 1 else float("nan"),
                "median": float(s.median()),
                "q25": float(s.quantile(0.25)),
                "q75": float(s.quantile(0.75)),
                "share_4_or_5": float((s >= 4).mean()),
                "share_1_or_2": float((s <= 2).mean()),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def _pairwise_agreement(df: pd.DataFrame) -> pd.DataFrame:
    """Gets the share of rater pairs giving the same score, or scores within 1, on the same case."""
    rows = []
    for q in QUESTIONS:
        wide = df.pivot_table(index="case", columns="rater", values=q)
        exact, within_one, n_pairs = 0, 0, 0
        for a, b in combinations(wide.columns, 2):
            both = wide[[a, b]].dropna()
            diff = (both[a] - both[b]).abs()
            exact += int((diff == 0).sum())
            within_one += int((diff <= 1).sum())
            n_pairs += len(both)
        rows.append(
            {
                "question": q,
                "n_case_pairs": n_pairs,
                "exact": exact / n_pairs if n_pairs else float("nan"),
                "within_1": within_one / n_pairs if n_pairs else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def _notes(df: pd.DataFrame, folder: str) -> dict:
    """Writes the realistic-point notes and summarises the hand coding of the notes."""
    notes = []
    for field in ("realistic_note",):
        block = df.loc[df[field] != "", ["rater", "case", "error_flag", field]]
        block = block.rename(columns={field: "note"}).assign(field=field)
        notes.append(block)
    notes = pd.concat(notes, ignore_index=True)
    notes.to_csv(os.path.join(folder, "notes.csv"), index=False)
    summary = {
        "n_error_flags": int(df["error_flag"].sum()),
        "error_flags_per_rater": df.groupby("rater")["error_flag"]
        .sum()
        .astype(int)
        .to_dict(),
        "n_cases_with_error_flag": int(df.loc[df["error_flag"] == 1, "case"].nunique()),
        "n_realistic_notes": int((df["realistic_note"] != "").sum()),
        "realistic_notes_per_rater": (
            df.groupby("rater")["realistic_note"]
            .apply(lambda s: int((s != "").sum()))
            .to_dict()
        ),
    }
    path = os.path.join(folder, NOTE_CATEGORIES)
    if os.path.exists(path):
        coded = pd.read_csv(path)
        summary["note_categories"] = (
            coded.groupby(["field", "category"])
            .agg(n_notes=("case", "size"), n_raters=("rater", "nunique"))
            .reset_index()
            .to_dict(orient="records")
        )
    else:
        print(f"Hand coding not found ({path})")
    return summary


def _cases(df: pd.DataFrame) -> pd.DataFrame:
    """Describes the rated cases and their mean scores."""
    header = df.drop_duplicates("case").set_index("case")["header"].map(json.loads)
    table = pd.DataFrame(header.tolist(), index=header.index)
    means = df.groupby("case")[QUESTIONS].mean()
    flags = df.groupby("case")["error_flag"].sum().rename("n_error_flags")
    return table.join(means).join(flags)


def run():
    """Computes the intermediate results."""
    df, progress = _load()
    folder = out_dir("plausibility")
    print(progress.drop(columns="rater").to_string(index=False))
    if df.empty:
        print("No submitted session yet")
        return
    distributions = _distributions(df)
    agreement = _pairwise_agreement(df)
    by_rater = df.groupby("rater")[QUESTIONS].mean()
    cases = _cases(df)
    summary = {
        "raters": sorted(df["rater"].unique()),
        "n_responses": int(len(df)),
        "n_cases": int(df["case"].nunique()),
        "n_recognised": int(
            pd.to_numeric(df["recognized_patient"], errors="coerce").fillna(0).sum()
        ),
        **_notes(df, folder),
    }
    distributions.to_csv(os.path.join(folder, "distributions.csv"), index=False)
    agreement.to_csv(os.path.join(folder, "agreement.csv"), index=False)
    by_rater.to_csv(os.path.join(folder, "mean_by_rater.csv"))
    cases.to_csv(os.path.join(folder, "cases.csv"))
    with open(os.path.join(folder, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=float)
    print(distributions.round(2).to_string(index=False))
    print(agreement.round(3).to_string(index=False))
    print(by_rater.round(2).to_string(index=False))
    print(cases[["age_years", "sex", "specialty"] + QUESTIONS].round(2).to_string())
    # NOTE: Per-rater keys hold user names; they are not printed
    print(
        json.dumps(
            {k: v for k, v in summary.items() if "rater" not in k},
            indent=1,
            ensure_ascii=False,
            default=float,
        )
    )
