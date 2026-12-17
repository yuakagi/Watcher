"""Supplementary Tables 7, 13 and 14"""

import os
import glob
import collections
import numpy as np
import pandas as pd
from .calibration_tables import NAMES, calibration_table, ci, sort_tasks, write_table
from . import event_metrics
from . import memorization as mem
from ..paths import TABLES, out_dir
from .logistic_baseline import LABELS
from . import prefix_attack

ZERO_PATH = os.path.join(
    out_dir("zero_predictions"), "zero_predictions_and_corrected_calibration.csv"
)
LR_PATH = os.path.join(out_dir("logistic_baseline"), "lr_comparison_7d.csv")
PREFIX_RUN = prefix_attack.RUN
N_TOP_CODES = 20
MODELS = (
    ("simulator", "Simulation"),
    ("lr_A", "LR, 5 analytes"),
    ("lr_B", "LR, 21 analytes"),
    ("sim_minus_lr_A", "Simulation − LR, 5 analytes"),
    ("sim_minus_lr_B", "Simulation − LR, 21 analytes"),
)
MEASURES = (("auroc", "AUROC", 3), ("auprc", "AUPRC", 3), ("brier", "Brier score", 4))


def make_supplementary_table7() -> pd.DataFrame:
    """Writes the calibration hierarchy with the zero-prediction and corrected columns."""
    table = calibration_table().astype(str)
    zero = pd.read_csv(ZERO_PATH)
    zero["Task"] = zero["task"].map(NAMES)
    zero = zero.set_index(["Task", "horizon"])
    rows = []
    for _, r in table.iterrows():
        c = zero.loc[(r["Task"], int(r["Horizon (days)"]))]
        n_resolved = r["Prompts with at least one simulated event"].replace(",", "")
        assert int(n_resolved) + int(c["n_zero"]) == int(c["n_prompts"])
        rows.append(
            {
                "Prompts with no simulated event": f"{int(c['n_zero']):,} "
                f"({c['share_zero']:.1%})",
                "Observed event rate, prompts with no simulated event": (
                    f"{c['event_rate_zero']:.4f}"
                ),
                "Calibration-in-the-large (95% CI), all prompts, corrected": ci(
                    c["citl_corrected"],
                    c["citl_corrected_low"],
                    c["citl_corrected_high"],
                ),
                "Calibration slope (95% CI), all prompts, corrected": ci(
                    c["slope_corrected"],
                    c["slope_corrected_low"],
                    c["slope_corrected_high"],
                ),
            }
        )
    table = pd.concat([table, pd.DataFrame(rows)], axis=1)
    table = sort_tasks(table)
    write_table(table, os.path.join(TABLES, "SupplementaryTable07.csv"))
    return table


def make_supplementary_table13() -> pd.DataFrame:
    """Writes the simulation and the two logistic regressions side by side at 7 days."""
    lr = pd.read_csv(LR_PATH).set_index("task")
    rows = []
    for task in event_metrics.TASK_NAMES:
        r = lr.loc[LABELS[task]]
        for key, measure, d in MEASURES:
            row = {
                "Outcome": NAMES[task],
                "Event rate": f"{r['event_rate']:.4f}",
                "Measure": measure,
            }
            for model, label in MODELS:
                col = f"{model}_{key}"
                row[label] = ci(r[col], r[f"{col}_low"], r[f"{col}_high"], d=d)
            rows.append(row)
    table = pd.DataFrame(rows)
    write_table(table, os.path.join(TABLES, "SupplementaryTable13.csv"))
    return table


def _median_iqr(x: pd.Series) -> str:
    """Formats the median and interquartile range."""
    q1, q2, q3 = np.percentile(x, [25, 50, 75])
    return f"{q2:,.0f} ({q1:,.0f}–{q3:,.0f})"


def _count_share(n: int, total: int) -> str:
    """Formats a count with its percentage."""
    return f"{n:,} ({n / total:.1%})"


def _events_before(cand: pd.DataFrame) -> dict:
    """Gets the distinct events of each candidate's record up to the prompt time."""
    t0 = {
        pid: int((t - mem.EPOCH) / pd.Timedelta(minutes=1))
        for pid, t in zip(cand["patient_id"], cand["eval_time_first"])
    }
    out = {}
    for path in sorted(glob.glob(os.path.join(mem._sequence_dir(), "labelled_*.npz"))):
        z = np.load(path)
        pids, offsets = z["patient_id"], z["offsets"]
        minutes, late = z["minutes"], z["late"]
        code, value = z["code"].astype(np.int64), z["value"].astype(np.int64)
        for i, pid in enumerate(pids):
            if pid not in t0 or pid in out:
                continue
            a, b = offsets[i], offsets[i + 1]
            sel = (minutes[a:b] <= t0[pid]) & ~late[a:b]
            out[pid] = np.unique(code[a:b][sel] * mem.VALUE_SPAN + value[a:b][sel])
    return out


def make_supplementary_table14() -> pd.DataFrame:
    """Describes the real continuations matched as an event set by a generation."""
    scores = pd.read_pickle(os.path.join(out_dir(PREFIX_RUN), "scores.pkl"))
    ev = scores[scores["split"] == "eval"].copy()
    cand = prefix_attack._candidates()
    mem._init_maps()
    cand = cand[cand["patient_id"].isin(ev["patient_id"])]
    real = prefix_attack._real_events(cand)
    before = _events_before(cand)
    catalog = pd.read_csv(
        mem.CATALOG, usecols=["original_value", "text", "tokenized_value", "label"]
    )
    catalog = catalog[catalog["label"].between(mem.CODE_MIN, mem.CODE_MAX)]
    kind_of = dict(
        zip(
            catalog["label"] - mem.CODE_MIN,
            catalog["tokenized_value"].str.split(",").str[0],
        )
    )
    kinds = {
        p: np.array([kind_of[int(e // mem.VALUE_SPAN)] for e in real[p]])
        for p in ev["patient_id"]
    }
    ev["n_distinct"] = [np.unique(real[p]).size for p in ev["patient_id"]]
    ev["has_lab"] = [bool((kinds[p] == "[LAB]").any()) for p in ev["patient_id"]]
    ev["dx_only"] = [set(kinds[p]) == {"[DX]"} for p in ev["patient_id"]]
    ev["all_before"] = [
        bool(np.isin(np.unique(real[p]), before[p]).all()) for p in ev["patient_id"]
    ]
    sets = pd.Series([np.unique(real[p]).tobytes() for p in ev["patient_id"]])
    ev["shared"] = sets.map(sets.value_counts()).to_numpy() > 1
    matched = ev[ev["min_event_distance"] == 0]
    columns = {}
    for name, df in (
        ("Matched, training patients", matched[matched["label"] == 1]),
        ("Matched, validation patients", matched[matched["label"] == 0]),
        ("All evaluated continuations", ev),
    ):
        n = len(df)
        n_events = sum(kinds[p].size for p in df["patient_id"])
        n_lab = sum(int((kinds[p] == "[LAB]").sum()) for p in df["patient_id"])
        columns[name] = [
            f"{n:,}",
            _median_iqr(df["n_real_events"]),
            f"{df['n_real_events'].max():,}",
            _median_iqr(df["n_distinct"]),
            f"{df['n_distinct'].max():,}",
            _count_share(int((df["n_real_events"] > 20).sum()), n),
            _count_share(int(df["has_lab"].sum()), n),
            f"{n_lab / n_events:.1%}",
            _count_share(int(df["dx_only"].sum()), n),
            _count_share(int(df["all_before"].sum()), n),
            _count_share(int(df["shared"].sum()), n),
        ]
    rows = [
        "Patients",
        "Events, median (IQR)",
        "Events, maximum",
        "Distinct events, median (IQR)",
        "Distinct events, maximum",
        "Continuations with more than 20 events",
        "Continuations with a laboratory test",
        "Laboratory tests among all events",
        "Continuations with diagnoses only",
        "Continuations with all events in the record before the prompt",
        "Continuations with the same event set as another evaluated patient",
    ]
    n_shared = int(ev["shared"].sum())
    print(f"Shared event sets: {int(matched['shared'].sum())} of {n_shared} matched")
    table = pd.DataFrame({"Characteristic": rows, **columns})
    codes = collections.Counter()
    text_of = dict(
        zip(
            catalog["label"] - mem.CODE_MIN,
            catalog["original_value"] + " " + catalog["text"],
        )
    )
    for p in matched["patient_id"]:
        codes.update(text_of[int(c)] for c in np.unique(real[p] // mem.VALUE_SPAN))
    print("Supplementary Table 14, codes by patients:", codes.most_common(N_TOP_CODES))
    write_table(table, os.path.join(TABLES, "SupplementaryTable14.csv"))
    return table
