"""Observation process of the laboratory outcomes: retained prompts, calibration of testing and its decomposition"""

import os
import numpy as np
import pandas as pd
from watcher.utils import roc
from .event_indicators import load_shard_rows
from .competing_events import TASK_LABELS, TEST_FOR, _within_horizon
from ..paths import out_dir

HORIZON = 7
N_RESAMPLING = 500
SEED = 20261201
PERCENTILE = 95
N_BINS = 10
OUT = out_dir("competing_events/testing")


def _load():
    payload, rows = load_shard_rows(out_dir("competing_events/per_prompt"))
    index = {name: i for i, name in enumerate(payload["channels"])}
    patients = np.array([r["patient_number"] for r in rows])
    real = np.stack([r["real"] for r in rows])
    return rows, index, patients, real


def _share(rows: list, channel: int) -> np.ndarray:
    return np.array(
        [_within_horizon(r["simulated"][channel], HORIZON).mean() for r in rows]
    )


def _ratio_interval(numerator, denominator, patients, seed: int):
    _, inverse = np.unique(patients, return_inverse=True)
    n_patients = inverse.max() + 1
    num = np.bincount(inverse, weights=numerator, minlength=n_patients)
    den = np.bincount(inverse, weights=denominator, minlength=n_patients)
    rng = np.random.default_rng(seed)
    picked = rng.integers(0, n_patients, size=(N_RESAMPLING, n_patients))
    draws = num[picked].sum(axis=1) / den[picked].sum(axis=1)
    low, high = np.percentile(
        draws, [(100 - PERCENTILE) / 2, 100 - (100 - PERCENTILE) / 2]
    )
    return float(numerator.sum() / denominator.sum()), float(low), float(high)


def retained_prompts(rows, index, real) -> pd.DataFrame:
    """Counts the prompts kept by the testing-conditioned analysis and their event rates."""
    records = []
    for task, test in TEST_FOR.items():
        real_tested = _within_horizon(real[:, index[test]], HORIZON)
        real_low = _within_horizon(real[:, index[task]], HORIZON)
        n_tested = np.array(
            [_within_horizon(r["simulated"][index[test]], HORIZON).sum() for r in rows]
        )
        kept = real_tested & (n_tested > 0)
        records.append(
            {
                "task": TASK_LABELS[task],
                "horizon": HORIZON,
                "all_prompts": len(rows),
                "events_all": int(real_low.sum()),
                "event_rate_all": float(real_low.mean()),
                "retained_prompts": int(kept.sum()),
                "retained_share": float(kept.mean()),
                "events_retained": int(real_low[kept].sum()),
                "event_rate_retained": float(real_low[kept].mean()),
            }
        )
    return pd.DataFrame(records)


def testing_calibration(rows, index, patients, real) -> tuple:
    """Calibration and discrimination of the probability of testing within the horizon."""
    summary, curve = [], []
    for k, (task, test) in enumerate(TEST_FOR.items()):
        y = _share(rows, index[test])
        t = _within_horizon(real[:, index[test]], HORIZON).astype(float)
        o_e, low, high = _ratio_interval(t, y, patients, SEED + k)
        summary.append(
            {
                "task": TASK_LABELS[task],
                "horizon": HORIZON,
                "n_prompts": len(t),
                "observed_rate": float(t.mean()),
                "mean_probability": float(y.mean()),
                "o_e": o_e,
                "o_e_low": low,
                "o_e_high": high,
                "auroc": float(roc(y, t, n_thresholds=None, percentile=None)[2][0]),
            }
        )
        bins = pd.qcut(pd.Series(y).rank(method="first"), N_BINS, labels=False)
        frame = pd.DataFrame({"bin": bins, "predicted": y, "observed": t})
        grouped = frame.groupby("bin").agg(
            n=("observed", "size"),
            mean_predicted=("predicted", "mean"),
            observed_rate=("observed", "mean"),
        )
        grouped.insert(0, "task", TASK_LABELS[task])
        curve.append(grouped.reset_index())
    return pd.DataFrame(summary), pd.concat(curve, ignore_index=True)


def _decomposition_intervals(parts: list, patients, seed: int) -> dict:
    """Gets patient-level bootstrap intervals of the generated-to-real ratios."""
    _, inverse = np.unique(patients, return_inverse=True)
    n_patients = inverse.max() + 1
    sums = [np.bincount(inverse, weights=x, minlength=n_patients) for x in parts]
    rng = np.random.default_rng(seed)
    picked = rng.integers(0, n_patients, size=(N_RESAMPLING, n_patients))
    real_tested, real_low, sim_tested, sim_low = [x[picked].sum(axis=1) for x in sums]
    draws = {
        "p_test_ratio": sim_tested / real_tested,
        "p_abnormal_given_test_ratio": (sim_low / sim_tested)
        / (real_low / real_tested),
        "p_abnormal_ratio": sim_low / real_low,
    }
    lower_p = (100 - PERCENTILE) / 2
    return {
        name: tuple(np.percentile(values, [lower_p, 100 - lower_p]))
        for name, values in draws.items()
    }


def decomposition(rows, index, real, patients) -> pd.DataFrame:
    """Splits the abnormal-result rate into the testing rate and the abnormal rate among the tested."""
    records, intervals = [], {}
    for k, (task, test) in enumerate(TEST_FOR.items()):
        real_tested = _within_horizon(real[:, index[test]], HORIZON)
        real_low = _within_horizon(real[:, index[task]], HORIZON)
        sim_tested = _share(rows, index[test])
        sim_low = _share(rows, index[task])
        intervals[TASK_LABELS[task]] = _decomposition_intervals(
            [real_tested.astype(float), real_low.astype(float), sim_tested, sim_low],
            patients,
            SEED + 10 + k,
        )
        for source, tested, low in (
            ("real", real_tested.mean(), real_low.mean()),
            ("generated", sim_tested.mean(), sim_low.mean()),
        ):
            records.append(
                {
                    "task": TASK_LABELS[task],
                    "horizon": HORIZON,
                    "source": source,
                    "p_test": float(tested),
                    "p_abnormal_given_test": float(low / tested),
                    "p_abnormal": float(low),
                }
            )
        assert not (real_low & ~real_tested).any()
    frame = pd.DataFrame(records)
    wide = frame.pivot(index="task", columns="source")
    for quantity in ("p_test", "p_abnormal_given_test", "p_abnormal"):
        frame.loc[frame["source"] == "generated", f"{quantity}_ratio"] = (
            frame.loc[frame["source"] == "generated", "task"]
            .map(wide[(quantity, "generated")] / wide[(quantity, "real")])
            .to_numpy()
        )
        generated = frame["source"] == "generated"
        for j, side in enumerate(("low", "high")):
            frame.loc[generated, f"{quantity}_ratio_{side}"] = [
                intervals[task][f"{quantity}_ratio"][j]
                for task in frame.loc[generated, "task"]
            ]
    frame["share_from_abnormal_given_test"] = np.log(
        frame["p_abnormal_given_test_ratio"]
    ) / np.log(frame["p_abnormal_ratio"])
    return frame


def run():
    """Computes the intermediate results."""
    rows, index, patients, real = _load()
    retained = retained_prompts(rows, index, real)
    retained.to_csv(os.path.join(OUT, "retained_prompts.csv"), index=False)
    print(retained.round(4).to_string(index=False))
    summary, curve = testing_calibration(rows, index, patients, real)
    summary.to_csv(os.path.join(OUT, "testing_calibration.csv"), index=False)
    curve.to_csv(os.path.join(OUT, "testing_calibration_deciles.csv"), index=False)
    print(summary.round(4).to_string(index=False))
    parts = decomposition(rows, index, real, patients)
    parts.to_csv(os.path.join(OUT, "decomposition.csv"), index=False)
    print(parts.round(4).to_string(index=False))
