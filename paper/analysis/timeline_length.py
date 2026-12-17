"""Timeline length, temporal entries and length calibration per prompt"""

import os
import glob
import pickle
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import timedelta
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from watcher.general_params import watcher_config as config
from ..paths import MC, NOTEBOOK_DATA, MAX_WORKERS, out_dir

TIME_OF_EVAL_HOURS = 12
MAX_HORIZON = 7
N_BINS = 21
N_SIM = 256
N_BOOT = 2000
ORIGINAL_SEED = 20261005
SUMMARY_SEED = 20260921
LOWER_PERCENTILES = np.linspace(50, 0, N_BINS)
UPPER_PERCENTILES = np.linspace(50, 100, N_BINS)
BASELINE = os.path.join(
    NOTEBOOK_DATA, "temporal/data/{kind}/baseline/{h}_days_baseline_distribution.pkl"
)
KINDS = (
    ("length", "simulated_lengths", 0, "length"),
    ("age", "simulated_entries", 1, "count"),
)


def shard_paths() -> list:
    """Lists the length shards in shard order."""
    return sorted(
        glob.glob(os.path.join(out_dir("timeline_length/per_prompt"), "shard_*.pkl"))
    )


def _filled(column):
    return column.notna() & (column.astype(str) != "")


def _token_counts(frame, eval_time, pid_universe=None):
    single = pid_universe is None
    n_units = 1 if single else len(pid_universe)
    order = {} if single else {pid: i for i, pid in enumerate(pid_universe)}
    counts = np.zeros((n_units, MAX_HORIZON), dtype=np.int64)
    body = frame.loc[frame[config.COL_TYPE] != 0]
    if len(body):
        offset = (body[config.COL_AGE] - eval_time) / pd.Timedelta(days=1)
        bucket = np.ceil(offset.to_numpy()).astype(int) - 1
        inside = (bucket >= 0) & (bucket < MAX_HORIZON)
        body = body.loc[inside]
        bucket = bucket[inside]
    entries = np.zeros((n_units, MAX_HORIZON), dtype=np.int64)
    if len(body):
        row = (
            np.zeros(len(body), dtype=np.int64)
            if single
            else body[config.COL_PID].map(order).to_numpy().astype(np.int64)
        )
        weight = _filled(body[config.COL_CODE]).to_numpy().astype(np.int64) + _filled(
            body[config.COL_RESULT]
        ).to_numpy().astype(np.int64)
        np.add.at(counts, (row, bucket), weight)
        stamps = pd.DataFrame(
            {"row": row, "bucket": bucket, "age": body[config.COL_AGE].to_numpy()}
        ).drop_duplicates()
        np.add.at(
            entries,
            (stamps["row"].to_numpy(), stamps["bucket"].to_numpy()),
            1,
        )
        counts += entries
    return np.cumsum(counts, axis=1), np.cumsum(entries, axis=1)


def _measure_prompt(timeline, ages, simulated, eval_time):
    pid_universe = pd.unique(simulated[config.COL_PID])
    simulated_counts, simulated_entries = _token_counts(
        simulated, eval_time, pid_universe
    )
    window = (ages > eval_time) & (ages <= eval_time + timedelta(days=MAX_HORIZON))
    real_counts, real_entries = _token_counts(timeline.loc[window], eval_time)
    indicator = np.zeros((MAX_HORIZON, N_BINS), dtype=np.int8)
    for horizon in range(MAX_HORIZON):
        lengths = simulated_counts[:, horizon]
        lower = np.percentile(lengths, LOWER_PERCENTILES)
        upper = np.percentile(lengths, UPPER_PERCENTILES)
        upper[0] -= 0.01
        length = real_counts[0, horizon]
        indicator[horizon] = ((length >= lower) & (length <= upper)).astype(np.int8)
    real = np.stack([real_counts[0], real_entries[0]], axis=1)
    return (
        indicator,
        simulated_counts.T.astype(np.int16),
        simulated_entries.T.astype(np.int16),
        real.astype(np.int32),
    )


def _walk(shard_dir):
    for patient in sorted(os.listdir(shard_dir)):
        patient_dir = os.path.join(shard_dir, patient)
        timeline_path = os.path.join(patient_dir, "full_timeline.pkl")
        if not os.path.exists(timeline_path):
            continue
        timeline = pd.read_pickle(timeline_path)
        ages = timeline[config.COL_AGE]
        for admission in sorted(
            d for d in os.listdir(patient_dir) if d.startswith("admission")
        ):
            admission_dir = os.path.join(patient_dir, admission)
            info_path = os.path.join(admission_dir, "admission_info.pkl")
            if not os.path.exists(info_path):
                continue
            with open(info_path, "rb") as handle:
                admission_age = pickle.load(handle)[0]
            for day_file in sorted(
                f
                for f in os.listdir(admission_dir)
                if f.startswith("day") and f.endswith(".pkl")
            ):
                day_index = int(day_file[3:-4])
                eval_time = admission_age.floor("D") + timedelta(
                    days=day_index, hours=TIME_OF_EVAL_HOURS
                )
                simulated = pd.read_pickle(os.path.join(admission_dir, day_file))
                yield (
                    patient,
                    f"{patient}::{admission}::day{day_index}",
                    timeline,
                    ages,
                    simulated,
                    eval_time,
                )


def _length_shard(shard: str):
    patients, windows = [], []
    stack, lengths, entries, reals = [], [], [], []
    for patient, window_id, timeline, ages, simulated, eval_time in _walk(
        os.path.join(MC, shard)
    ):
        indicator, sim_length, sim_entries, real = _measure_prompt(
            timeline, ages, simulated, eval_time
        )
        patients.append(patient)
        windows.append(window_id)
        stack.append(indicator)
        lengths.append(sim_length)
        entries.append(sim_entries)
        reals.append(real)
    block = (
        np.stack(stack) if stack else np.zeros((0, MAX_HORIZON, N_BINS), dtype=np.int8)
    )
    payload = {
        "patient_number": np.array(patients),
        "eval_window_id": np.array(windows),
        "indicators": {
            horizon: block[:, horizon - 1, :] for horizon in range(1, MAX_HORIZON + 1)
        },
        "simulated_lengths": lengths,
        "simulated_entries": entries,
        "real_counts": (
            np.stack(reals) if reals else np.zeros((0, MAX_HORIZON, 2), np.int32)
        ),
    }
    with open(
        os.path.join(out_dir("timeline_length/per_prompt"), f"shard_{shard}.pkl"), "wb"
    ) as f:
        pickle.dump(payload, f)
    return shard, len(patients)


def run_length_calib():
    """Counts tokens and entries of every prompt and its coverage indicator."""
    shards = sorted(os.listdir(MC))
    total = 0
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = [pool.submit(_length_shard, s) for s in shards]
        for future in as_completed(futures):
            total += future.result()[1]
    print(f"length calibration: {total:,} prompts")


def run_length_original():
    """Computes the KS of each of 256 sets against the real windows (Fig. 5a, b)."""
    out = out_dir("timeline_length/original")
    rng = np.random.default_rng(ORIGINAL_SEED)
    sim = {"simulated_lengths": [], "simulated_entries": []}
    real = []
    for path in shard_paths():
        with open(path, "rb") as f:
            shard = pickle.load(f)
        for key in sim:
            sim[key] += list(shard[key])
        real.append(shard["real_counts"])
    real = np.concatenate(real, axis=0)
    rows = []
    for kind, sim_key, real_col, column in KINDS:
        frames = []
        for h in range(MAX_HORIZON):
            real_a = real[:, h, real_col].astype(int)
            per_prompt = [rng.permutation(s[h]) for s in sim[sim_key]]
            with open(BASELINE.format(kind=kind, h=h + 1), "rb") as f:
                baseline = np.asarray(pickle.load(f))
            ks, ks_ctl = [], []
            for i in range(N_SIM):
                sim_a = np.array([p[i] for p in per_prompt if len(p) > i])
                ks.append(ks_2samp(real_a, sim_a)[0])
                control = rng.choice(baseline, size=len(real_a), replace=True)
                ks_ctl.append(ks_2samp(real_a, control)[0])
            low, mid, up = np.percentile(ks, (2.5, 50, 97.5))
            c_low, c_mid, c_up = np.percentile(ks_ctl, (2.5, 50, 97.5))
            rows.append(
                {
                    "quantity": "length" if kind == "length" else "entries",
                    "horizon": h + 1,
                    "ks_low": low,
                    "ks_median": mid,
                    "ks_up": up,
                    "ks_baseline_low": c_low,
                    "ks_baseline_median": c_mid,
                    "ks_baseline_up": c_up,
                }
            )
            sim_all = np.concatenate(per_prompt)
            control = rng.choice(baseline, size=len(real_a), replace=True)
            frame = pd.DataFrame(
                {
                    column: np.concatenate([real_a, sim_all, control]),
                    "hue": ["Real"] * len(real_a)
                    + ["Simulation"] * len(sim_all)
                    + ["Baseline"] * len(control),
                }
            )
            frame["horizon"] = f"{h + 1} days" if h >= 1 else "1 day"
            frames.append(frame)
        with open(os.path.join(out, f"{kind}_plot_data.pkl"), "wb") as f:
            pickle.dump(frames, f, protocol=4)
        print(f"{kind}: KS of 256 sets done")
    pd.DataFrame(rows).to_csv(os.path.join(out, "length_ks.csv"), index=False)


def _mae(curve, nominal):
    return float(np.sum(np.abs(nominal - curve)) / len(nominal))


def run_length_summary():
    """Gets the coverage curve and its MAE with a patient bootstrap (Fig. 5c)."""
    out = out_dir("timeline_length/summary")
    patients, blocks = [], {h: [] for h in range(1, MAX_HORIZON + 1)}
    for path in shard_paths():
        with open(path, "rb") as handle:
            payload = pickle.load(handle)
        if len(payload["patient_number"]) == 0:
            continue
        patients.append(payload["patient_number"])
        for horizon, rows in payload["indicators"].items():
            blocks[horizon].append(rows)
    patients = np.concatenate(patients)
    codes, patient_index = np.unique(patients, return_inverse=True)
    rows, curves = [], []
    for horizon in range(1, MAX_HORIZON + 1):
        matrix = np.concatenate(blocks[horizon]).astype(np.float64)
        n_bins = matrix.shape[1]
        nominal = np.linspace(0.0, 1.0, n_bins)
        empirical = matrix.mean(axis=0)
        sums = np.zeros((len(codes), n_bins))
        np.add.at(sums, patient_index, matrix)
        counts = np.bincount(patient_index, minlength=len(codes)).astype(np.float64)
        generator = np.random.default_rng(SUMMARY_SEED + horizon)
        draws = np.empty(N_BOOT)
        for draw in range(N_BOOT):
            pick = generator.integers(0, len(codes), len(codes))
            draws[draw] = _mae(sums[pick].sum(axis=0) / counts[pick].sum(), nominal)
        low, high = np.percentile(draws, [2.5, 97.5])
        rows.append(
            {
                "horizon": horizon,
                "mae": _mae(empirical, nominal),
                "patient_low": low,
                "patient_high": high,
            }
        )
        curves += [
            {"horizon": horizon, "nominal": n, "empirical": e}
            for n, e in zip(nominal, empirical)
        ]
    pd.DataFrame(rows).to_csv(os.path.join(out, "length_calibration.csv"), index=False)
    pd.DataFrame(curves).to_csv(os.path.join(out, "coverage_curves.csv"), index=False)
    print(f"length calibration summary: {len(patients):,} prompts")


def run():
    """Computes the intermediate results."""
    run_length_calib()
    run_length_original()
    run_length_summary()
