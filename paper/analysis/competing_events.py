"""Discharge and death as competing events, and testing for the laboratory outcomes"""

import os
import pickle
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from watcher.general_params import watcher_config as config
from watcher.tasks.src.mc_all_admissions.mc_adm_evaluations import (
    TARGET_LAB_CODES,
    _compute_anc,
    _extract_lab_values,
)
from watcher.utils import roc
from watcher.utils.paletes import CUSTOM_PALETTES
from ..paths import MC, MAX_WORKERS, out_dir
from ..style import panel_title
from .event_indicators import TASKS as EVENT_CHANNELS, walk_prompts, hit_positions
from .event_indicators import load_shard_rows
from .prompt_predictions import load_predictions

HORIZON = 7
HORIZONS = [1, 2, 3, 4, 5, 6, 7]
N_RESAMPLING = 500
BASE_SEED = 20260920
PERCENTILE = 95
MIN_EVENTS = 20
AUDIT_RESAMPLING = 1000
AUDIT_SEED = 20261014
TEST_CHANNELS = ["sodium_measured", "potassium_measured", "anc_computable"]
CHANNELS = EVENT_CHANNELS + TEST_CHANNELS
DAY = np.timedelta64(1, "D")
COMPETING_DIR = out_dir("competing_events/per_prompt")
SUMMARY = out_dir("competing_events/summary")
TASK_LABELS = {
    "discharge": "Discharge",
    "death": "Death",
    "RBC_transfusion": "PRBC",
    "PLT_transfusion": "PLTC",
    "anti-MRSA": "anti-MRSA",
    "serum_sodium_<_135_mmol/L": "Na <135",
    "serum_potassium_<_3.5_mmol/L": "K <3.5",
    "neutropenia_<_500_/μL": "ANC <500",
}
CLINICAL_TASKS = EVENT_CHANNELS[2:]
TEST_FOR = {
    "serum_sodium_<_135_mmol/L": "sodium_measured",
    "serum_potassium_<_3.5_mmol/L": "potassium_measured",
    "neutropenia_<_500_/μL": "anc_computable",
}
CATEGORIES = [
    "event while admitted",
    "event after discharge",
    "died, no event",
    "discharged, no event",
    "still admitted, no event",
]
CATEGORY_LABELS = [
    "Event during the admission",
    "Event after discharge",
    "Died, no event",
    "Discharged, no event",
    "Still admitted, no event",
]
TASKS = list(TASK_LABELS.values())
TASK_COLOURS = list(CUSTOM_PALETTES["rotation_1"]) + [
    CUSTOM_PALETTES["ext_skin_tone"][3]
]
COLOUR_OF = dict(zip(TASKS, TASK_COLOURS))
CLINICAL = ["PRBC", "PLTC", "anti-MRSA", "Na <135", "K <3.5", "ANC <500"]


def _first_times(positions, ages, n_traj: int, eval_time):
    out = np.full(n_traj, np.inf, dtype=np.float64)
    if positions.size:
        days = (ages - np.timedelta64(eval_time)) / DAY
        np.minimum.at(out, positions, days.astype(np.float64))
    out[np.isinf(out)] = np.nan
    return out.astype(np.float32)


def _test_positions(frame: pd.DataFrame, channel: str, position: dict):
    empty = (np.empty(0, dtype=np.int64), np.empty(0, dtype="timedelta64[ns]"))
    if frame.empty:
        return empty
    if channel == "anc_computable":
        sub = _compute_anc(frame)
    else:
        name = "serum_sodium" if channel == "sodium_measured" else "serum_potassium"
        spec = TARGET_LAB_CODES[name]
        sub = _extract_lab_values(frame, spec[config.COL_CODE], spec["unit"])
    if len(sub) == 0:
        return empty
    positions = np.fromiter(
        (position[p] for p in sub[config.COL_PID]), dtype=np.int64, count=len(sub)
    )
    return positions, sub[config.COL_AGE].to_numpy()


def _times_for_prompt(sim: pd.DataFrame, real_future: pd.DataFrame, eval_time):
    identifiers = pd.unique(sim[config.COL_PID])
    position = {identifier: i for i, identifier in enumerate(identifiers)}
    n_traj = len(identifiers)
    real_position = {p: 0 for p in pd.unique(real_future[config.COL_PID])}
    simulated = np.full((len(CHANNELS), n_traj), np.nan, dtype=np.float32)
    real = np.full(len(CHANNELS), np.nan, dtype=np.float32)
    for index, channel in enumerate(CHANNELS):
        getter = hit_positions if channel in EVENT_CHANNELS else _test_positions
        positions, ages = getter(sim, channel, position)
        simulated[index] = _first_times(positions, ages, n_traj, eval_time)
        positions, ages = getter(real_future, channel, real_position)
        real[index] = _first_times(positions, ages, 1, eval_time)[0]
    return identifiers, simulated, real


def _competing_shard(shard: str):
    rows = []
    for patient, admission, day_index, eval_time, sim, future in walk_prompts(shard):
        identifiers, simulated, real = _times_for_prompt(sim, future, eval_time)
        rows.append(
            {
                "patient_number": patient,
                "eval_window_id": f"{patient}::{admission}::day{day_index}",
                "n_trajectories": int(len(identifiers)),
                "simulated": simulated,
                "real": real,
            }
        )
    with open(os.path.join(COMPETING_DIR, f"shard_{shard}.pkl"), "wb") as f:
        pickle.dump({"channels": CHANNELS, "rows": rows}, f, protocol=4)
    return len(rows)


def run_competing():
    """Writes the first time of each event and test in every trajectory."""
    shards = sorted(os.listdir(MC))
    total = 0
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [executor.submit(_competing_shard, s) for s in shards]
        for future in as_completed(futures):
            total += future.result()
    print(f"competing: {total:,} prompts")


def _classify(event, discharge, death, horizon: float):
    had_event = np.isfinite(event) & (event <= horizon)
    left = np.isfinite(discharge) & (discharge <= horizon)
    died = np.isfinite(death) & (death <= horizon)
    after_discharge = had_event & left & (event > discharge)
    out = np.full(event.shape, CATEGORIES.index("still admitted, no event"))
    out[left & ~had_event] = CATEGORIES.index("discharged, no event")
    out[died & ~had_event] = CATEGORIES.index("died, no event")
    out[had_event] = CATEGORIES.index("event while admitted")
    out[after_discharge] = CATEGORIES.index("event after discharge")
    return out


def _cluster_interval(values: np.ndarray, patients: np.ndarray, seed: int):
    _, inverse = np.unique(patients, return_inverse=True)
    n_patients = inverse.max() + 1
    sums = np.bincount(inverse, weights=values, minlength=n_patients)
    counts = np.bincount(inverse, minlength=n_patients).astype(float)
    rng = np.random.default_rng(seed)
    picked = rng.integers(0, n_patients, size=(N_RESAMPLING, n_patients))
    draws = sums[picked].sum(axis=1) / counts[picked].sum(axis=1)
    low, high = np.nanpercentile(
        draws, [(100 - PERCENTILE) / 2, 100 - (100 - PERCENTILE) / 2]
    )
    return float(values.mean()), float(low), float(high)


def _within_horizon(event, horizon: float):
    return np.isfinite(event) & (event <= horizon)


def _cause_specific(event, discharge, death, horizon: float, task: str):
    had_event = np.isfinite(event) & (event <= horizon)
    left = np.isfinite(discharge) & (discharge <= horizon)
    died = np.isfinite(death) & (death <= horizon)
    if task == "discharge":
        return left & ~(died & (death <= discharge))
    if task == "death":
        return died & ~(left & (discharge < death))
    return had_event & ~(left & (discharge < event))


def _point_metrics(y, t, patients) -> dict:
    n_events = int(t.sum())
    out = {
        "event_rate": float(t.mean()),
        "mean_probability": float(y.mean()),
        "auroc": np.nan,
        "o_e": np.nan,
    }
    if (
        n_events >= MIN_EVENTS
        and y.size - n_events >= MIN_EVENTS
        and np.unique(patients).size >= MIN_EVENTS
    ):
        out["auroc"] = float(roc(y, t, n_thresholds=None, percentile=None)[2][0])
        out["o_e"] = float(t.sum() / y.sum()) if y.sum() > 0 else np.nan
    return out


def _simulated(rows: list, function) -> np.ndarray:
    return np.array([function(row["simulated"]) for row in rows])


def run_competing_summaries():
    """Writes the competing-event decomposition, the conditional and the cause-specific metrics."""
    payload, rows = load_shard_rows(COMPETING_DIR)
    channels = payload["channels"]
    index = {name: i for i, name in enumerate(channels)}
    patients = np.array([r["patient_number"] for r in rows])
    real = np.stack([r["real"] for r in rows])
    n_traj = np.array([r["n_trajectories"] for r in rows])
    discharge_c, death_c = index["discharge"], index["death"]

    decomposition = []
    for task in CLINICAL_TASKS:
        event_c = index[task]
        for horizon in HORIZONS:
            real_class = _classify(
                real[:, event_c], real[:, discharge_c], real[:, death_c], horizon
            )
            shares = (
                _simulated(
                    rows,
                    lambda m: np.bincount(
                        _classify(m[event_c], m[discharge_c], m[death_c], horizon),
                        minlength=len(CATEGORIES),
                    ),
                )
                / n_traj[:, None]
            )
            for c_index, category in enumerate(CATEGORIES):
                observed = (real_class == c_index).astype(float)
                predicted = shares[:, c_index]
                record = {
                    "task": TASK_LABELS[task],
                    "horizon": horizon,
                    "category": category,
                    "simulated": float(predicted.mean()),
                }
                if horizon == HORIZON:
                    seed = BASE_SEED + 1000 * horizon + 13 * c_index
                    _, record["difference_low"], record["difference_high"] = (
                        _cluster_interval(predicted - observed, patients, seed)
                    )
                    record["difference"] = float((predicted - observed).mean())
                decomposition.append(record)
    pd.DataFrame(decomposition).to_csv(
        os.path.join(SUMMARY, "decomposition.csv"), index=False
    )

    conditional = []
    for task, test in TEST_FOR.items():
        event_c, test_c = index[task], index[test]
        real_tested = _within_horizon(real[:, test_c], HORIZON)
        real_low = _within_horizon(real[:, event_c], HORIZON).astype(float)
        tested = [_within_horizon(r["simulated"][test_c], HORIZON) for r in rows]
        low = [_within_horizon(r["simulated"][event_c], HORIZON) for r in rows]
        y_low = np.array([v.mean() for v in low])
        y_given = np.array(
            [v.sum() / s.sum() if s.any() else np.nan for v, s in zip(low, tested)]
        )
        keep = real_tested & np.isfinite(y_given)
        for quantity, y, t, kept_patients in (
            ("low", y_low, real_low, patients),
            ("low_given_tested", y_given[keep], real_low[keep], patients[keep]),
        ):
            conditional.append(
                {
                    "task": TASK_LABELS[task],
                    "quantity": quantity,
                    "horizon": HORIZON,
                    **_point_metrics(y, t, kept_patients),
                }
            )
    pd.DataFrame(conditional).to_csv(
        os.path.join(SUMMARY, "conditional.csv"), index=False
    )

    predictions = load_predictions()
    order = pd.Series(np.arange(len(predictions["ids"])), index=predictions["ids"])
    keep_all = predictions["keep"][
        order.loc[[r["eval_window_id"] for r in rows]].to_numpy()
    ]
    cause = []
    for task in EVENT_CHANNELS:
        event_c = index[task]
        keep = keep_all[:, predictions["tasks"].index(task)]
        kept = [row for row, wanted in zip(rows, keep) if wanted]
        r = real[keep]
        t_cause = _cause_specific(
            r[:, event_c], r[:, discharge_c], r[:, death_c], HORIZON, task
        ).astype(float)
        t_main = _within_horizon(r[:, event_c], HORIZON).astype(float)
        y_cause = _simulated(
            kept,
            lambda m: _cause_specific(
                m[event_c], m[discharge_c], m[death_c], HORIZON, task
            ).mean(),
        )
        y_main = _simulated(kept, lambda m: _within_horizon(m[event_c], HORIZON).mean())
        for definition, y, t in (
            ("cause_specific", y_cause, t_cause),
            ("main_definition", y_main, t_main),
        ):
            cause.append(
                {
                    "task": TASK_LABELS[task],
                    "definition": definition,
                    "horizon": HORIZON,
                    **_point_metrics(y, t, patients[keep]),
                }
            )
    out_of_hospital = float(_within_horizon(real[:, discharge_c], HORIZON).mean())
    cause_frame = pd.DataFrame(cause)
    cause_frame["share_out_of_hospital"] = out_of_hospital
    cause_frame.to_csv(os.path.join(SUMMARY, "cause_specific.csv"), index=False)
    print(f"competing summaries: {100 * out_of_hospital:.1f}% end out of hospital")


def run_competing_audit():
    """Writes the tested subset of the conditional analysis, with the prompts no timeline tested."""
    payload, rows = load_shard_rows(COMPETING_DIR)
    index = {name: i for i, name in enumerate(payload["channels"])}
    patients = np.array([r["patient_number"] for r in rows])
    real = np.stack([r["real"] for r in rows])
    rng = np.random.default_rng(AUDIT_SEED)
    records = []
    for task, test in TEST_FOR.items():
        event_c, test_c = index[task], index[test]
        real_tested = _within_horizon(real[:, test_c], HORIZON)
        real_low = _within_horizon(real[:, event_c], HORIZON)
        tested = [_within_horizon(r["simulated"][test_c], HORIZON) for r in rows]
        n_tested = np.array([v.sum() for v in tested])
        n_low = np.array(
            [
                (v & _within_horizon(r["simulated"][event_c], HORIZON)).sum()
                for v, r in zip(tested, rows)
            ]
        )
        used = real_tested & (n_tested > 0)
        y = n_low[used] / n_tested[used]
        t = real_low[used].astype(float)
        codes, inverse = np.unique(patients[used], return_inverse=True)
        sy = np.bincount(inverse, weights=y, minlength=codes.size)
        st = np.bincount(inverse, weights=t, minlength=codes.size)
        draws = rng.integers(0, codes.size, size=(AUDIT_RESAMPLING, codes.size))
        reps = st[draws].sum(1) / sy[draws].sum(1)
        q = np.percentile(n_tested[used], [5, 25, 50, 75])
        records.append(
            {
                "task": TASK_LABELS[task],
                "real_tested_prompts": int(real_tested.sum()),
                "excluded_no_tested_timeline": int(
                    (real_tested & (n_tested == 0)).sum()
                ),
                "evaluated_prompts": int(used.sum()),
                "events": int(t.sum()),
                "tested_timelines_p05": q[0],
                "tested_timelines_p25": q[1],
                "tested_timelines_median": q[2],
                "tested_timelines_p75": q[3],
                "share_below_10": float((n_tested[used] < 10).mean()),
                "o_e": float(t.sum() / y.sum()),
                "o_e_low": float(np.percentile(reps, 2.5)),
                "o_e_high": float(np.percentile(reps, 97.5)),
            }
        )
    frame = pd.DataFrame(records)
    frame.to_csv(os.path.join(SUMMARY, "tested_subset.csv"), index=False)
    print(f"competing audit: excluded {frame['excluded_no_tested_timeline'].tolist()}")


def run_decomposition_medians():
    """Writes the median seven-day difference of each outcome category across the clinical tasks."""
    decomposition = pd.read_csv(os.path.join(SUMMARY, "decomposition.csv"))
    sub = decomposition.loc[decomposition["horizon"] == HORIZON]
    medians = (100 * sub.groupby("category")["difference"].median()).rename(
        "median_difference_pp"
    )
    medians.to_csv(os.path.join(SUMMARY, "decomposition_medians.csv"))
    print(medians.round(2).to_dict())


def _panel_a(ax, decomposition):
    sub = decomposition.loc[decomposition["horizon"] == HORIZON]
    ax.axvline(0, color="0.4", lw=0.6, ls=(0, (3, 2)), zorder=1)
    for row, category in enumerate(CATEGORIES):
        block = sub.loc[sub["category"] == category].set_index("task")
        for index, task in enumerate(CLINICAL):
            if task not in block.index:
                continue
            offset = (index - (len(CLINICAL) - 1) / 2) * 0.13
            value = 100 * block.loc[task, "difference"]
            low = 100 * block.loc[task, "difference_low"]
            high = 100 * block.loc[task, "difference_high"]
            ax.hlines(row + offset, low, high, color=COLOUR_OF[task], lw=0.7, zorder=2)
            ax.plot(
                value,
                row + offset,
                "o",
                ms=2.2,
                color=COLOUR_OF[task],
                markerfacecolor="white",
                markeredgewidth=0.7,
                zorder=3,
            )
    ax.set_yticks(range(len(CATEGORIES)))
    ax.set_yticklabels(CATEGORY_LABELS, fontsize=5)
    ax.set_ylim(len(CATEGORIES) - 0.5, -0.5)
    ax.set_xlabel("Simulated minus real, at seven days\n(percentage points)")
    panel_title(ax, "a", "Outcome categories within seven days")


def _panel_b(ax, decomposition):
    sub = decomposition.loc[decomposition["category"] == "event after discharge"]
    total = decomposition.loc[
        decomposition["category"].isin(
            ["event while admitted", "event after discharge"]
        )
    ]
    total = total.groupby(["task", "horizon"])["simulated"].sum()
    for task in CLINICAL:
        block = sub.loc[sub["task"] == task].set_index("horizon").sort_index()
        share = 100 * block["simulated"] / total.loc[task]
        ax.plot(
            share.index,
            share.to_numpy(),
            marker="o",
            ms=2.0,
            lw=0.9,
            color=COLOUR_OF[task],
            markerfacecolor="white",
            markeredgewidth=0.6,
            label=task,
        )
    ax.set_xlabel("Horizon (days)")
    ax.set_ylabel("Share of the predicted risk\nfalling after discharge (%)")
    ax.set_xlim(0.7, 7.3)
    ax.set_xticks(range(1, 8))
    ax.set_ylim(0, 4.0)
    panel_title(ax, "b", "Predicted risk after discharge")


def _marker_legend(ax):
    handles = [
        plt.Line2D(
            [],
            [],
            marker="o",
            ls="",
            ms=3.0,
            color="0.35",
            markerfacecolor="white",
            markeredgewidth=0.8,
            label="AUROC",
        ),
        plt.Line2D([], [], marker="^", ls="", ms=3.0, color="0.35", label="O/E ratio"),
    ]
    ax.legend(
        handles=handles,
        frameon=False,
        fontsize=5,
        loc="upper left",
        handletextpad=0.4,
        borderpad=0.2,
        labelspacing=0.35,
    )


def _panel_c(ax, cause_specific):
    wide = cause_specific.pivot_table(
        index="task", columns="definition", values=["auroc", "o_e"]
    )
    ax.plot([0.8, 1.06], [0.8, 1.06], color="0.4", lw=0.6, ls=(0, (3, 2)), zorder=1)
    for metric, label, marker in (("auroc", "AUROC", "o"), ("o_e", "O/E ratio", "^")):
        for task in TASKS:
            if task not in wide.index:
                continue
            ax.plot(
                wide.loc[task, (metric, "main_definition")],
                wide.loc[task, (metric, "cause_specific")],
                marker,
                ms=3.0,
                color=COLOUR_OF[task],
                markerfacecolor="white" if marker == "o" else COLOUR_OF[task],
                markeredgewidth=0.8,
                zorder=3,
                label=label if task == TASKS[0] else None,
            )
    ax.set_xlim(0.8, 1.06)
    ax.set_ylim(0.8, 1.06)
    ax.set_xlabel("Event anywhere in the window (main)")
    ax.set_ylabel("Event during the admission")
    panel_title(ax, "c", "Event during the admission against the main definition")
    _marker_legend(ax)
    share = 100 * cause_specific["share_out_of_hospital"].iloc[0]
    ax.text(
        0.97,
        0.03,
        f"{share:.1f}% of prompts end with the\npatient out of hospital",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=5,
        color="0.35",
        linespacing=1.35,
    )


def _panel_d(ax, conditional):
    sub = conditional.set_index(["task", "quantity"])
    lim = (0.85, 1.0)
    ax.plot(lim, lim, color="0.4", lw=0.6, ls=(0, (3, 2)), zorder=1)
    for task in ["Na <135", "K <3.5", "ANC <500"]:
        everyone, tested = sub.loc[(task, "low")], sub.loc[(task, "low_given_tested")]
        for metric, marker in (("auroc", "o"), ("o_e", "^")):
            if metric == "auroc":
                x, y = everyone["auroc"], tested["auroc"]
            else:
                x = everyone["event_rate"] / everyone["mean_probability"]
                y = tested["event_rate"] / tested["mean_probability"]
            ax.plot(
                x,
                y,
                marker,
                ms=3.0,
                color=COLOUR_OF[task],
                markerfacecolor="white" if marker == "o" else COLOUR_OF[task],
                markeredgewidth=0.8,
                zorder=3,
            )
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_xlabel("All prompts (main)")
    ax.set_ylabel("Tested prompts, conditional prediction")
    panel_title(ax, "d", "Conditional prediction in tested prompts")
    _marker_legend(ax)


def run():
    """Computes the intermediate results."""
    run_competing()
    run_competing_summaries()
    run_competing_audit()
    run_decomposition_medians()
