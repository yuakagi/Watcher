"""Per-patient code and laboratory counts, patient weights and the generated sets"""

import os
import glob
import json
import pickle
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import timedelta
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from watcher.general_params import watcher_config as config
from watcher.utils import extract_numeric_from_text
from ..paths import MC, NOTEBOOK_DATA, TABLES, MAX_WORKERS, out_dir
from .major_codes import major_codes
from .timeline_length import shard_paths as length_shard_paths

TIME_OF_EVAL_HOURS = 12
MAX_HORIZON = 7
N_SETS = 256
N_BOOT = 2000
SEED = 20261006
LAB_TYPE = 6
DEVICE = "cuda:0"
CATEGORIES = ("diagnosis", "medication", "laboratory")
TYPE_TO_CATEGORY = {3: 0, 4: 1, 5: 1, 6: 2}
VOLUME_REAL, ROWS_REAL, VOLUME_SIM, ROWS_SIM = 0, 1, 2, 3
N, SX, SY, SXX, SYY, SXY = range(6)
LABS = os.path.join(NOTEBOOK_DATA, "labs/data")
PUBLISHED_CORR = os.path.join(LABS, "corr/lab_corr_plot_data.pkl")
COOC_CODE_LIST = os.path.join(LABS, "cooc/lab_cooc_codes.json")
VALUE_CODE_LIST = os.path.join(LABS, "dist/dist_code_list.json")
CODE_BASELINE = os.path.join(
    NOTEBOOK_DATA,
    "codes/data/dimension_wise/baseline/{h}_days_baseline_distribution_{kind}.pkl",
)
CODE_BASELINE_LIST = os.path.join(
    NOTEBOOK_DATA, "codes/data/dimension_wise/dimension_wise_codes.json"
)
COOC_BASELINE = os.path.join(LABS, "cooc/baseline/{h}_days_baseline_distribution.pkl")
VALUE_BASELINE = os.path.join(LABS, "dist/baseline/{h}_days_baseline_distribution.pkl")
LENGTH_BASELINE = os.path.join(
    NOTEBOOK_DATA, "temporal/data/{kind}/baseline/{h}_days_baseline_distribution.pkl"
)
BASELINE_KIND = {"diagnosis": "diagnosis", "medication": "drug", "laboratory": "lab"}
STORED_NAME = {
    "vol_sim": "volume_sim",
    "pres_sim": "presence_sim",
    "vol_real": "volume_real",
    "pres_real": "presence_real",
}
TABLE_ROWS = [
    (
        "codes",
        ("Code frequency (Fig. 3)", "r", "diagnosis"),
        "Fig. 3",
        "Code frequency, diagnoses",
    ),
    (
        "codes",
        ("Code frequency (Fig. 3)", "r", "medication"),
        "Fig. 3",
        "Code frequency, medication orders",
    ),
    (
        "codes",
        ("Code frequency (Fig. 3)", "r", "laboratory"),
        "Fig. 3",
        "Code frequency, laboratory tests",
    ),
    ("cooc", ("cooc",), "Fig. 4b; Supp. Fig. 7a", "Laboratory co-occurrence"),
    ("corr", ("corr",), "Fig. 4d; Supp. Fig. 7b", "Intertest correlation"),
    ("dist", ("dist",), "Fig. 4f; Supp. Fig. 7c", "Laboratory values"),
    ("length", None, "Fig. 5a", "Timeline length"),
    ("age", None, "Fig. 5b", "Temporal entries"),
    (
        "codes",
        ("Code prevalence per timeline (Supp. Fig. 6)", "r", "diagnosis"),
        "Supp. Fig. 6",
        "Timeline-level occurrence, diagnoses",
    ),
    (
        "codes",
        ("Code prevalence per timeline (Supp. Fig. 6)", "r", "medication"),
        "Supp. Fig. 6",
        "Timeline-level occurrence, medication orders",
    ),
    (
        "codes",
        ("Code prevalence per timeline (Supp. Fig. 6)", "r", "laboratory"),
        "Supp. Fig. 6",
        "Timeline-level occurrence, laboratory tests",
    ),
]
METRIC = {
    "codes": "Pearson r",
    "cooc": "Pearson r",
    "corr": "Pearson r",
    "dist": "Median KS statistic",
    "length": "KS statistic",
    "age": "KS statistic",
}

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def cooc_codes() -> list:
    """Gets the 123 co-occurrence tests in sorted order."""
    with open(COOC_CODE_LIST) as f:
        return sorted(json.load(f))


def value_codes() -> list:
    """Gets the 99 tests of the value analyses in the order of the figures."""
    with open(VALUE_CODE_LIST) as f:
        return list(json.load(f))


def plotted_codes() -> list:
    """Gets the 85 tests drawn in the correlation and distribution panels."""
    with open(PUBLISHED_CORR, "rb") as f:
        return list(pickle.load(f)["1_days"]["codes_plotted"])


def figure_codes():
    """Gets the major codes evaluated in Fig. 3 and the category of each."""
    codes, category = [], []
    for position, name in enumerate(CATEGORIES):
        listed = major_codes(name)
        codes += listed
        category += [position] * len(listed)
    return codes, np.array(category, dtype=np.int8)


def _buckets_of(ages, eval_time):
    offset = (ages - eval_time) / pd.Timedelta(days=1)
    bucket = np.ceil(offset.to_numpy()).astype(np.int64) - 1
    bucket[(bucket < 0) | (bucket >= MAX_HORIZON)] = -1
    return bucket


def _prompts(patient_dir):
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
            yield admission, day_index, eval_time, os.path.join(admission_dir, day_file)


def _run_shards(function, name):
    total = 0
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = [pool.submit(function, s) for s in sorted(os.listdir(MC))]
        for future in as_completed(futures):
            total += future.result()
    print(f"{name}: {total:,} prompts")


def _add_code_side(frame, eval_time, per_code, totals, is_simulated):
    volume_column = VOLUME_SIM if is_simulated else VOLUME_REAL
    rows_column = ROWS_SIM if is_simulated else ROWS_REAL
    side = 1 if is_simulated else 0
    body = frame.loc[frame[config.COL_TYPE].isin(TYPE_TO_CATEGORY)]
    if not len(body):
        return
    bucket = _buckets_of(body[config.COL_AGE], eval_time)
    keep = bucket >= 0
    body, bucket = body.loc[keep], bucket[keep]
    if not len(body):
        return
    codes = body[config.COL_CODE].astype(str).to_numpy()
    category = body[config.COL_TYPE].map(TYPE_TO_CATEGORY).to_numpy()
    unit = (
        body[config.COL_PID].to_numpy()
        if is_simulated
        else np.zeros(len(body), dtype=np.int64)
    )
    np.add.at(totals[:, :, side], (bucket, category), 1)
    table = pd.DataFrame({"code": codes, "bucket": bucket, "unit": unit})
    volume = table.groupby(["code", "bucket"]).size()
    for (code, horizon), count in volume.items():
        per_code[code][horizon, volume_column] += count
    first = table.groupby(["code", "unit"], sort=False)["bucket"].min()
    presence = first.reset_index().groupby(["code", "bucket"]).size()
    for (code, horizon), count in presence.items():
        per_code[code][horizon, rows_column] += count


def _codes_shard(shard: str) -> int:
    patients = {}
    n_prompts = 0
    shard_dir = os.path.join(MC, shard)
    for patient in sorted(os.listdir(shard_dir)):
        patient_dir = os.path.join(shard_dir, patient)
        timeline_path = os.path.join(patient_dir, "full_timeline.pkl")
        if not os.path.exists(timeline_path):
            continue
        timeline = pd.read_pickle(timeline_path)
        ages = timeline[config.COL_AGE]
        per_code = defaultdict(lambda: np.zeros((MAX_HORIZON, 4), dtype=np.int64))
        totals = np.zeros((MAX_HORIZON, len(CATEGORIES), 2), dtype=np.int64)
        n_rows = np.zeros((MAX_HORIZON, 2), dtype=np.int64)
        for _, _, eval_time, day_path in _prompts(patient_dir):
            end = eval_time + timedelta(days=MAX_HORIZON)
            real = timeline.loc[(ages > eval_time) & (ages <= end)]
            simulated = pd.read_pickle(day_path)
            _add_code_side(real, eval_time, per_code, totals, False)
            _add_code_side(simulated, eval_time, per_code, totals, True)
            n_rows[0, 0] += 1
            n_rows[0, 1] += int(simulated[config.COL_PID].nunique())
            n_prompts += 1
        if per_code:
            codes = sorted(per_code)
            block = np.zeros((len(codes), MAX_HORIZON, 4), dtype=np.int64)
            for position, code in enumerate(codes):
                block[position] = np.cumsum(per_code[code], axis=0)
            patients[patient] = {
                "codes": np.array(codes),
                "counts": block,
                "category_totals": np.cumsum(totals, axis=0),
                "n_rows": np.cumsum(n_rows, axis=0),
            }
    with open(
        os.path.join(out_dir("fidelity_sets/codes_by_horizon"), f"shard_{shard}.pkl"),
        "wb",
    ) as f:
        pickle.dump(patients, f)
    return n_prompts


def run_codes_by_horizon():
    """Counts code volume and presence per patient and horizon."""
    _run_shards(_codes_shard, "codes by horizon")


def load_codes_by_horizon():
    """Reads the code counts into sparse patient-by-code matrices."""
    index, patients = {}, []
    rows, columns, values = [], [], []
    totals, n_rows = [], []
    for path in sorted(
        glob.glob(os.path.join(out_dir("fidelity_sets/codes_by_horizon"), "*.pkl"))
    ):
        with open(path, "rb") as handle:
            shard = pickle.load(handle)
        for patient, payload in shard.items():
            position = len(patients)
            patients.append(patient)
            totals.append(payload["category_totals"])
            n_rows.append(payload["n_rows"])
            for code, counts in zip(payload["codes"], payload["counts"]):
                if code not in index:
                    index[code] = len(index)
                rows.append(position)
                columns.append(index[code])
                values.append(counts)
        del shard
    codes = np.empty(len(index), dtype=object)
    for code, position in index.items():
        codes[position] = code
    rows = np.asarray(rows)
    columns = np.asarray(columns)
    values = np.stack(values)
    shape = (len(patients), len(index))
    blocks = {}
    for horizon in range(MAX_HORIZON):
        for quantity in range(4):
            blocks[(horizon, quantity)] = sparse.csr_matrix(
                (values[:, horizon, quantity].astype(np.float64), (rows, columns)),
                shape=shape,
            )
    return np.asarray(patients), codes, blocks, np.stack(totals), np.stack(n_rows)


def code_rates(blocks, totals, n_rows, horizon, weights):
    """Gets code volume and presence, real and generated, under patient weights."""
    out = {}
    category_totals = np.einsum("p,pcs->cs", weights, totals[:, horizon])
    timelines = np.einsum("p,ps->s", weights, n_rows[:, horizon])
    for name, real_column, sim_column, denominator in (
        ("volume", VOLUME_REAL, VOLUME_SIM, category_totals),
        ("rows", ROWS_REAL, ROWS_SIM, timelines),
    ):
        real = blocks[(horizon, real_column)].T @ weights
        simulated = blocks[(horizon, sim_column)].T @ weights
        out[name] = (real, simulated, denominator)
    return out


def figure_masks(codes) -> dict:
    """Gets the mask of the evaluated codes of each category."""
    return {
        name: np.isin(codes, np.array(sorted(set(major_codes(name))), dtype=object))
        for name in CATEGORIES
    }


def _presence_first(codes, rows, bucket, n_codes):
    _, row_position = np.unique(rows, return_inverse=True)
    first = np.full((row_position.max() + 1, n_codes), MAX_HORIZON, dtype=np.int64)
    np.minimum.at(first, (row_position, codes), bucket)
    return first


def _add_cooccurrence(frame, eval_time, index, is_simulated, pairs, n_codes):
    body = frame.loc[frame[config.COL_TYPE] == LAB_TYPE]
    if not len(body):
        return
    position = body[config.COL_CODE].astype(str).map(index)
    keep = position.notna().to_numpy()
    if not keep.any():
        return
    bucket = _buckets_of(body[config.COL_AGE], eval_time)
    keep = keep & (bucket >= 0)
    if not keep.any():
        return
    rows = (
        body[config.COL_PID].to_numpy()[keep]
        if is_simulated
        else np.zeros(int(keep.sum()), dtype=np.int64)
    )
    codes = position.to_numpy()[keep].astype(np.int64)
    first = _presence_first(codes, rows, bucket[keep], n_codes)
    for horizon in range(MAX_HORIZON):
        present = (first <= horizon).astype(np.float64)
        pairs[horizon] += present.T @ present


def _add_values(frame, eval_time, index, is_simulated, corr, dist, n_codes):
    body = frame.loc[frame[config.COL_TYPE] == LAB_TYPE]
    if not len(body):
        return
    position = body[config.COL_CODE].astype(str).map(index)
    keep = position.notna().to_numpy()
    if not keep.any():
        return
    bucket = _buckets_of(body[config.COL_AGE], eval_time)
    keep = keep & (bucket >= 0)
    if not keep.any():
        return
    numeric = extract_numeric_from_text(body[config.COL_RESULT]).to_numpy(
        dtype=np.float64
    )
    keep = keep & np.isfinite(numeric)
    if not keep.any():
        return
    rows = (
        body[config.COL_PID].astype(str).to_numpy()[keep]
        if is_simulated
        else np.zeros(int(keep.sum()), dtype=np.int64).astype(str)
    )
    table = pd.DataFrame(
        {
            "row": rows,
            "age": body[config.COL_AGE].to_numpy()[keep],
            "code": position.to_numpy()[keep].astype(np.int64),
            "value": numeric[keep].astype(np.float32),
            "bucket": bucket[keep],
        }
    ).drop_duplicates(subset=["row", "age", "code"])
    grouped = table.groupby(["code", "value", "bucket"], sort=False).size()
    for (code, value, horizon), count in grouped.items():
        dist[(int(code), float(value))][int(horizon)] += int(count)
    occasion = table.groupby(["row", "age"], sort=False).ngroup().to_numpy()
    occasion_bucket = (
        table.assign(occasion=occasion)
        .groupby("occasion", sort=True)["bucket"]
        .first()
        .to_numpy()
    )
    n_occasions = occasion.max() + 1
    values = np.zeros((n_occasions, n_codes), dtype=np.float64)
    present = np.zeros((n_occasions, n_codes), dtype=np.float64)
    values[occasion, table["code"].to_numpy()] = table["value"].to_numpy()
    present[occasion, table["code"].to_numpy()] = 1.0
    squares = values * values
    for horizon in range(MAX_HORIZON):
        mask = occasion_bucket == horizon
        if not mask.any():
            continue
        v, m, q = values[mask], present[mask], squares[mask]
        corr[horizon, :, :, N] += m.T @ m
        corr[horizon, :, :, SX] += v.T @ m
        corr[horizon, :, :, SY] += m.T @ v
        corr[horizon, :, :, SXX] += q.T @ m
        corr[horizon, :, :, SYY] += m.T @ q
        corr[horizon, :, :, SXY] += v.T @ v


def _sparsify_pairs(dense, n_stats, already_cumulative=False):
    cumulative = dense if already_cumulative else np.cumsum(dense, axis=0)
    last = cumulative[-1]
    occupied = last[:, :, N] > 0 if n_stats > 1 else last > 0
    rows, columns = np.triu_indices(dense.shape[1], k=1)
    keep = occupied[rows, columns]
    rows, columns = rows[keep], columns[keep]
    index = np.stack([rows, columns], axis=1).astype(np.int32)
    if n_stats > 1:
        return index, cumulative[:, rows, columns, :].transpose(1, 0, 2)
    return index, cumulative[:, rows, columns].T


def _pack_dist(dist):
    if not dist:
        return (
            np.zeros((0,), dtype=np.int32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0, MAX_HORIZON), dtype=np.int64),
        )
    keys = sorted(dist)
    codes = np.array([key[0] for key in keys], dtype=np.int32)
    values = np.array([key[1] for key in keys], dtype=np.float32)
    counts = np.cumsum(np.stack([dist[key] for key in keys]), axis=1)
    return codes, values, counts


def _labs_shard(shard: str) -> int:
    cooc_index = {code: i for i, code in enumerate(cooc_codes())}
    corr_index = {code: i for i, code in enumerate(value_codes())}
    n_cooc, n_corr = len(cooc_index), len(corr_index)
    patients = {}
    n_prompts = 0
    shard_dir = os.path.join(MC, shard)
    for patient in sorted(os.listdir(shard_dir)):
        patient_dir = os.path.join(shard_dir, patient)
        timeline_path = os.path.join(patient_dir, "full_timeline.pkl")
        if not os.path.exists(timeline_path):
            continue
        timeline = pd.read_pickle(timeline_path)
        ages = timeline[config.COL_AGE]
        store = {
            side: {
                "cooc": np.zeros((MAX_HORIZON, n_cooc, n_cooc), dtype=np.float64),
                "corr": np.zeros((MAX_HORIZON, n_corr, n_corr, 6), dtype=np.float64),
                "dist": defaultdict(lambda: np.zeros(MAX_HORIZON, np.int64)),
            }
            for side in ("real", "sim")
        }
        n_rows = np.zeros((MAX_HORIZON, 2), dtype=np.int64)
        for _, _, eval_time, day_path in _prompts(patient_dir):
            end = eval_time + timedelta(days=MAX_HORIZON)
            real = timeline.loc[(ages > eval_time) & (ages <= end)]
            simulated = pd.read_pickle(day_path)
            n_trajectories = int(simulated[config.COL_PID].nunique())
            for side, frame in (("real", real), ("sim", simulated)):
                is_simulated = side == "sim"
                _add_cooccurrence(
                    frame,
                    eval_time,
                    cooc_index,
                    is_simulated,
                    store[side]["cooc"],
                    n_cooc,
                )
                _add_values(
                    frame,
                    eval_time,
                    corr_index,
                    is_simulated,
                    store[side]["corr"],
                    store[side]["dist"],
                    n_corr,
                )
            n_rows[0, 0] += 1
            n_rows[0, 1] += n_trajectories
            n_prompts += 1
        payload = {"n_rows": np.cumsum(n_rows, axis=0)}
        for side in ("real", "sim"):
            cooc_pairs, cooc_counts = _sparsify_pairs(
                store[side]["cooc"], 1, already_cumulative=True
            )
            corr_pairs, corr_stats = _sparsify_pairs(store[side]["corr"], 6)
            codes, values, counts = _pack_dist(store[side]["dist"])
            payload[side] = {
                "cooc_pairs": cooc_pairs,
                "cooc_counts": cooc_counts.astype(np.int64),
                "corr_pairs": corr_pairs,
                "corr_stats": corr_stats,
                "dist_codes": codes,
                "dist_values": values,
                "dist_counts": counts,
            }
        patients[patient] = payload
    with open(
        os.path.join(out_dir("fidelity_sets/labs_by_horizon"), f"shard_{shard}.pkl"),
        "wb",
    ) as f:
        pickle.dump(patients, f, protocol=4)
    return n_prompts


def run_labs_by_horizon():
    """Accumulates laboratory co-occurrence, correlation sums and values per patient."""
    _run_shards(_labs_shard, "labs by horizon")


def load_labs_by_horizon():
    """Reads the laboratory payloads of every patient with a prompt."""
    patients, payloads = [], []
    for path in sorted(
        glob.glob(os.path.join(out_dir("fidelity_sets/labs_by_horizon"), "*.pkl"))
    ):
        with open(path, "rb") as handle:
            shard = pickle.load(handle)
        for patient, payload in shard.items():
            if int(np.asarray(payload["n_rows"]).sum()) == 0:
                continue
            patients.append(patient)
            payloads.append(payload)
        del shard
    return patients, payloads


def pack_cooccurrence(payloads, side, horizon, n_pairs, pair_index):
    """Builds patient-by-pair co-occurrence counts for one horizon."""
    matrix = np.zeros((len(payloads), n_pairs), dtype=np.float32)
    for row, payload in enumerate(payloads):
        block = payload[side]
        pairs, counts = block["cooc_pairs"], block["cooc_counts"]
        if not len(pairs):
            continue
        keys = pair_index[pairs[:, 0], pairs[:, 1]]
        matrix[row, keys] = counts[:, horizon]
    return matrix


def pack_correlation(payloads, side, horizon, n_pairs, pair_index):
    """Builds patient-by-(pair, statistic) correlation sums for one horizon."""
    matrix = np.zeros((len(payloads), n_pairs * 6), dtype=np.float32)
    for row, payload in enumerate(payloads):
        block = payload[side]
        pairs, stats = block["corr_pairs"], block["corr_stats"]
        if not len(pairs):
            continue
        keys = pair_index[pairs[:, 0], pairs[:, 1]]
        flat = (keys[:, None] * 6 + np.arange(6)[None, :]).reshape(-1)
        matrix[row, flat] = stats[:, horizon, :].reshape(-1)
    return matrix


def pack_distribution(payloads, side, horizon, value_index):
    """Builds patient-by-(test, value) counts for one horizon."""
    matrix = np.zeros((len(payloads), len(value_index)), dtype=np.float32)
    for row, payload in enumerate(payloads):
        block = payload[side]
        codes, values = block["dist_codes"], block["dist_values"]
        if not len(codes):
            continue
        keys = np.array(
            [value_index[(int(c), float(v))] for c, v in zip(codes, values)]
        )
        matrix[row, keys] = block["dist_counts"][:, horizon]
    return matrix


def pair_lookup(n_codes):
    """Gives each upper-triangle pair its column."""
    table = np.full((n_codes, n_codes), -1, dtype=np.int64)
    rows, columns = np.triu_indices(n_codes, k=1)
    table[rows, columns] = np.arange(len(rows))
    return table, len(rows)


def correlations(sums, n_pairs):
    """Gets Pearson r per pair from the six sums."""
    block = sums.reshape(-1, n_pairs, 6)
    count = block[:, :, N]
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_x = block[:, :, SX] / count
        mean_y = block[:, :, SY] / count
        covariance = block[:, :, SXY] / count - mean_x * mean_y
        variance_x = block[:, :, SXX] / count - mean_x * mean_x
        variance_y = block[:, :, SYY] / count - mean_y * mean_y
        r = covariance / np.sqrt(variance_x * variance_y)
    return r, count


def figure_pair_names() -> set:
    """Gets the 2,212 correlation pairs of Fig. 4 as code names, both orders."""
    with open(PUBLISHED_CORR, "rb") as f:
        plot = pickle.load(f)["1_days"]
    lower = np.tril_indices(len(plot["codes_plotted"]), -1)
    finite = np.isfinite(plot["ac_corr_matrix_plot"][lower])
    pairs = set()
    for a, b in zip(lower[0][finite], lower[1][finite]):
        ca, cb = plot["codes_plotted"][a], plot["codes_plotted"][b]
        pairs.update({f"{ca}|{cb}", f"{cb}|{ca}"})
    return pairs


def patient_weights():
    """Gets the master patient list and the 2,000 bootstrap multiplicities."""
    out = out_dir("fidelity_sets/weights")
    path = os.path.join(out, "weights.npy")
    if not os.path.exists(path):
        patients = []
        for shard in length_shard_paths():
            with open(shard, "rb") as f:
                patients.append(np.asarray(pickle.load(f)["patient_number"]))
        master = np.unique(np.concatenate(patients))
        draws = np.random.default_rng(SEED).integers(
            0, len(master), (N_BOOT, len(master))
        )
        weights = np.stack([np.bincount(d, minlength=len(master)) for d in draws])
        np.save(os.path.join(out, "patients.npy"), master)
        np.save(path, weights.astype(np.int16))
    master = np.load(os.path.join(out, "patients.npy"), allow_pickle=True)
    return master, np.load(path).astype(np.float64)


def align(master, ids, weights):
    """Gets weights in a source's patient order, the first row all ones."""
    position = {p: i for i, p in enumerate(master)}
    columns = np.array([position[p] for p in ids])
    full = np.vstack([np.ones(len(master)), weights])
    return full[:, columns]


def _length_prompts():
    ids, patients, real, lengths, entries = [], [], [], [], []
    for path in length_shard_paths():
        with open(path, "rb") as f:
            shard = pickle.load(f)
        for k in range(len(shard["eval_window_id"])):
            sl = np.asarray(shard["simulated_lengths"][k])
            if sl.shape[1] != N_SETS:
                continue
            ids.append(shard["eval_window_id"][k])
            patients.append(shard["patient_number"][k])
            real.append(shard["real_counts"][k])
            lengths.append(sl)
            entries.append(np.asarray(shard["simulated_entries"][k]))
    order = np.argsort(ids)
    pick = lambda x: [x[i] for i in order]
    return (
        np.asarray(pick(ids)),
        np.asarray(pick(patients)),
        np.stack(pick(real)),
        np.stack(pick(lengths)),
        np.stack(pick(entries)),
    )


def set_assignment():
    """Gets one seeded permutation of the 256 trajectories per prompt."""
    path = os.path.join(out_dir("fidelity_sets/sets"), "set_assignment.npz")
    if not os.path.exists(path):
        ids = _length_prompts()[0]
        rng = np.random.default_rng(SEED)
        perm = np.argsort(rng.random((len(ids), N_SETS)), axis=1).astype(np.int16)
        np.savez(path, eval_window_id=ids, perm=perm)
    saved = np.load(path, allow_pickle=True)
    return saved["eval_window_id"], saved["perm"]


class _Sparse:
    def __init__(self):
        self.keys, self.counts = [], []

    def add(self, keys, counts=None):
        if len(keys):
            self.keys.append(keys.astype(np.int64))
            self.counts.append(
                np.ones(len(keys), np.int64)
                if counts is None
                else counts.astype(np.int64)
            )

    def finish(self):
        if not self.keys:
            return np.zeros(0, np.int64), np.zeros(0, np.int64)
        keys, inverse = np.unique(np.concatenate(self.keys), return_inverse=True)
        counts = np.bincount(inverse, weights=np.concatenate(self.counts))
        return keys, counts.astype(np.int64)


def _add_set_codes(frame, eval_time, code_index, n_codes, units, sets, store):
    volume, presence, totals = store
    is_code = frame[config.COL_TYPE].isin(TYPE_TO_CATEGORY).to_numpy()
    body, units = frame.loc[is_code], units[is_code]
    bucket = _buckets_of(body[config.COL_AGE], eval_time)
    keep = bucket >= 0
    category = body[config.COL_TYPE].map(TYPE_TO_CATEGORY).to_numpy()[keep]
    code = body[config.COL_CODE].astype(str).map(code_index).to_numpy()[keep]
    unit, bucket = units[keep], bucket[keep]
    if not len(unit):
        return
    unit_set = sets[unit]
    np.add.at(totals, (unit_set, bucket, category), 1)
    listed = ~pd.isna(code)
    unit, bucket, unit_set = unit[listed], bucket[listed], unit_set[listed]
    code = code[listed].astype(np.int64)
    if not len(code):
        return
    volume.add((unit_set * n_codes + code) * MAX_HORIZON + bucket)
    first = (
        pd.DataFrame({"unit": unit, "code": code, "bucket": bucket})
        .groupby(["unit", "code"], sort=False)["bucket"]
        .min()
    )
    first_unit = first.index.get_level_values(0).to_numpy()
    first_code = first.index.get_level_values(1).to_numpy()
    presence.add(
        (sets[first_unit] * n_codes + first_code) * MAX_HORIZON + first.to_numpy()
    )


def _lab_first(frame, eval_time, cooc_index, units, n_units):
    first = np.full((n_units, len(cooc_index)), MAX_HORIZON, dtype=np.int8)
    is_lab = (frame[config.COL_TYPE] == LAB_TYPE).to_numpy()
    body, units = frame.loc[is_lab], units[is_lab]
    if not len(body):
        return first
    position = body[config.COL_CODE].astype(str).map(cooc_index).to_numpy()
    bucket = _buckets_of(body[config.COL_AGE], eval_time)
    keep = ~pd.isna(position) & (bucket >= 0)
    if keep.any():
        np.minimum.at(
            first,
            (units[keep], position[keep].astype(np.int64)),
            bucket[keep].astype(np.int8),
        )
    return first


def _lab_occasions(frame, eval_time, value_index, units):
    empty = (
        np.zeros(0, np.int64),
        np.zeros(0, np.int8),
        np.zeros(0, np.int64),
        np.zeros(0, np.int8),
        np.zeros(0, np.float32),
    )
    is_lab = (frame[config.COL_TYPE] == LAB_TYPE).to_numpy()
    body, units = frame.loc[is_lab], units[is_lab]
    if not len(body):
        return empty
    position = body[config.COL_CODE].astype(str).map(value_index).to_numpy()
    bucket = _buckets_of(body[config.COL_AGE], eval_time)
    keep = ~pd.isna(position) & (bucket >= 0)
    if not keep.any():
        return empty
    numeric = extract_numeric_from_text(body[config.COL_RESULT]).to_numpy(
        dtype=np.float64
    )
    keep = keep & np.isfinite(numeric)
    if not keep.any():
        return empty
    table = pd.DataFrame(
        {
            "unit": units[keep],
            "age": body[config.COL_AGE].to_numpy()[keep],
            "test": position[keep].astype(np.int64),
            "value": numeric[keep].astype(np.float32),
            "bucket": bucket[keep],
        }
    ).drop_duplicates(subset=["unit", "age", "test"])
    occasion = table.groupby(["unit", "age"], sort=True).ngroup().to_numpy()
    firsts = (
        table.assign(occasion=occasion)
        .groupby("occasion", sort=True)[["unit", "bucket"]]
        .first()
    )
    return (
        firsts["unit"].to_numpy().astype(np.int64),
        firsts["bucket"].to_numpy().astype(np.int8),
        occasion.astype(np.int64),
        table["test"].to_numpy().astype(np.int8),
        table["value"].to_numpy().astype(np.float32),
    )


def _extract_shard(shard: str) -> int:
    ids, perm = set_assignment()
    perm_of = dict(zip(ids, perm))
    codes, _ = figure_codes()
    code_index = {c: i for i, c in enumerate(codes)}
    cooc_index = {c: i for i, c in enumerate(cooc_codes())}
    value_index = {c: i for i, c in enumerate(value_codes())}
    n_codes = len(codes)
    real_sets = np.zeros(1, np.int64)
    patients, windows, prompt_patient = [], [], []
    cooc_real, cooc_sim = [], []
    occ = {side: {"patient": [], "set": [], "bucket": []} for side in ("real", "sim")}
    ent = {side: {"occasion": [], "test": [], "value": []} for side in ("real", "sim")}
    n_occ = {"real": 0, "sim": 0}
    code_payload = []
    shard_dir = os.path.join(MC, shard)
    for patient in sorted(os.listdir(shard_dir)):
        patient_dir = os.path.join(shard_dir, patient)
        timeline_path = os.path.join(patient_dir, "full_timeline.pkl")
        if not os.path.exists(timeline_path):
            continue
        timeline = pd.read_pickle(timeline_path)
        ages = timeline[config.COL_AGE]
        local = len(patients)
        store = {
            "real": (_Sparse(), _Sparse(), np.zeros((1, MAX_HORIZON, 3), np.int64)),
            "sim": (_Sparse(), _Sparse(), np.zeros((N_SETS, MAX_HORIZON, 3), np.int64)),
        }
        n_prompts = 0
        for admission, day_index, eval_time, day_path in _prompts(patient_dir):
            window_id = f"{patient}::{admission}::day{day_index}"
            if window_id not in perm_of:
                continue
            end = eval_time + timedelta(days=MAX_HORIZON)
            real = timeline.loc[(ages > eval_time) & (ages <= end)]
            simulated = pd.read_pickle(day_path)
            columns, _ = pd.factorize(simulated[config.COL_PID])
            set_of_column = np.argsort(perm_of[window_id]).astype(np.int64)
            for side, frame, units, sets in (
                ("real", real, np.zeros(len(real), np.int64), real_sets),
                ("sim", simulated, columns.astype(np.int64), set_of_column),
            ):
                _add_set_codes(
                    frame, eval_time, code_index, n_codes, units, sets, store[side]
                )
                n_units = 1 if side == "real" else N_SETS
                first = _lab_first(frame, eval_time, cooc_index, units, n_units)
                if side == "real":
                    cooc_real.append(first[0])
                else:
                    by_set = np.empty_like(first)
                    by_set[sets] = first
                    cooc_sim.append(by_set)
                o_unit, o_bucket, e_occ, e_test, e_value = _lab_occasions(
                    frame, eval_time, value_index, units
                )
                occ[side]["patient"].append(np.full(len(o_unit), local, np.int16))
                occ[side]["set"].append(sets[o_unit].astype(np.int16))
                occ[side]["bucket"].append(o_bucket)
                ent[side]["occasion"].append((e_occ + n_occ[side]).astype(np.int32))
                ent[side]["test"].append(e_test)
                ent[side]["value"].append(e_value)
                n_occ[side] += len(o_unit)
            windows.append(window_id)
            prompt_patient.append(local)
            n_prompts += 1
        if n_prompts == 0:
            continue
        patients.append(patient)
        entry = {"totals_real": store["real"][2][0], "totals_sim": store["sim"][2]}
        for side in ("real", "sim"):
            entry[f"volume_{side}"] = store[side][0].finish()
            entry[f"presence_{side}"] = store[side][1].finish()
        code_payload.append(entry)
    cat = lambda xs, dtype: (
        np.concatenate(xs).astype(dtype) if xs else np.zeros(0, dtype)
    )
    payload = {
        "patients": np.array(patients),
        "windows": np.array(windows),
        "prompt_patient": np.array(prompt_patient, np.int32),
        "codes": code_payload,
        "cooc_real": (
            np.stack(cooc_real)
            if cooc_real
            else np.zeros((0, len(cooc_index)), np.int8)
        ),
        "cooc_sim": (
            np.stack(cooc_sim)
            if cooc_sim
            else np.zeros((0, N_SETS, len(cooc_index)), np.int8)
        ),
    }
    for side in ("real", "sim"):
        payload[f"occ_{side}"] = {
            "patient": cat(occ[side]["patient"], np.int16),
            "set": cat(occ[side]["set"], np.int16),
            "bucket": cat(occ[side]["bucket"], np.int8),
        }
        payload[f"ent_{side}"] = {
            "occasion": cat(ent[side]["occasion"], np.int32),
            "test": cat(ent[side]["test"], np.int8),
            "value": cat(ent[side]["value"], np.float32),
        }
    with open(
        os.path.join(out_dir("fidelity_sets/extract"), f"shard_{shard}.pkl"), "wb"
    ) as f:
        pickle.dump(payload, f, protocol=4)
    return len(windows)


def run_set_extract():
    """Keeps codes, co-occurrence and laboratory occasions per generated set."""
    set_assignment()
    figure_codes()
    _run_shards(_extract_shard, "set extraction")


def _extract_paths():
    return sorted(
        glob.glob(os.path.join(out_dir("fidelity_sets/extract"), "shard_*.pkl"))
    )


def _gpu_weights():
    master, weights = patient_weights()
    w = np.vstack([np.ones((1, len(master))), weights])
    return w, {p: i for i, p in enumerate(master)}


def _pearson_last(x, y):
    ok = torch.isfinite(x) & torch.isfinite(y)
    n = ok.sum(-1, keepdim=True).clamp(min=1)
    x0 = torch.where(ok, x, torch.zeros_like(x))
    y0 = torch.where(ok, y, torch.zeros_like(y))
    xc = torch.where(ok, x0 - x0.sum(-1, keepdim=True) / n, torch.zeros_like(x))
    yc = torch.where(ok, y0 - y0.sum(-1, keepdim=True) / n, torch.zeros_like(y))
    r = (xc * yc).sum(-1) / torch.sqrt((xc * xc).sum(-1) * (yc * yc).sum(-1))
    return r, (~ok).any(-1)


def _mrae_last(real, other):
    mask = real > 0
    denominator = torch.where(mask, real, torch.ones_like(real))
    rel = torch.where(mask, (real - other).abs() / denominator, torch.zeros_like(other))
    return rel.sum(-1) / mask.sum(-1)


def _stack(sim, base):
    return np.stack([sim.astype(np.float64), base.astype(np.float64)]).astype(
        np.float32
    )


def _load_set_codes(position):
    n_codes = len(figure_codes()[0])
    parts = {k: [] for k in STORED_NAME}
    n_patients = len(position)
    totals_sim = np.zeros((n_patients, N_SETS, MAX_HORIZON, 3), np.float64)
    totals_real = np.zeros((n_patients, MAX_HORIZON, 3), np.float64)
    n_prompts = np.zeros(n_patients, np.float64)
    for path in _extract_paths():
        with open(path, "rb") as f:
            shard = pickle.load(f)
        counts = np.bincount(shard["prompt_patient"], minlength=len(shard["patients"]))
        for local, (patient, entry) in enumerate(
            zip(shard["patients"], shard["codes"])
        ):
            p = position[patient]
            totals_sim[p] = entry["totals_sim"]
            totals_real[p] = entry["totals_real"]
            n_prompts[p] = counts[local]
            for name in parts:
                keys, values = entry[STORED_NAME[name]]
                bucket = keys % MAX_HORIZON
                code = (keys // MAX_HORIZON) % n_codes
                sets = keys // MAX_HORIZON // n_codes
                parts[name].append(
                    np.stack(
                        [np.full(len(keys), p), sets, code, bucket, values], 1
                    ).astype(np.int64)
                )
        del shard
    coo = {k: np.concatenate(v) for k, v in parts.items()}
    return coo, totals_sim, totals_real, n_prompts


def _dense_from_coo(coo, h, codes_in, n_patients, n_sets, device):
    keep = (coo[:, 3] < h) & (codes_in[coo[:, 2]] >= 0)
    sel = coo[keep]
    k = int((codes_in >= 0).sum())
    out = torch.zeros(n_patients * n_sets * k, dtype=torch.float32, device=device)
    index = (sel[:, 0] * n_sets + sel[:, 1]) * k + codes_in[sel[:, 2]]
    out.index_put_(
        (torch.from_numpy(index).to(device),),
        torch.from_numpy(sel[:, 4].astype(np.float32)).to(device),
        accumulate=True,
    )
    return out.view(n_patients, n_sets, k)


def _set_codes(w, position):
    device = DEVICE
    codes, category = figure_codes()
    category = category.astype(np.int64)
    coo, totals_sim, totals_real, n_prompts = _load_set_codes(position)
    n_patients = len(position)
    n_windows = int(n_prompts.sum())
    W = torch.from_numpy(w).to(device)
    Wf = W.float()
    with open(CODE_BASELINE_LIST) as f:
        baseline_order = json.load(f)
    rng = np.random.default_rng(SEED + 2)
    draws = None
    store = {}
    for h in range(1, MAX_HORIZON + 1):
        cum_sim = torch.from_numpy(totals_sim[:, :, :h, :].sum(2)).to(device)
        cum_real = torch.from_numpy(totals_real[:, :h, :].sum(1)).to(device)
        n_timelines = W @ torch.from_numpy(n_prompts).to(device)
        for c, name in enumerate(CATEGORIES):
            local = np.full(len(codes), -1)
            members = np.where(category == c)[0]
            local[members] = np.arange(len(members))
            listed = [codes[i] for i in members]
            with open(CODE_BASELINE.format(h=h, kind=BASELINE_KIND[name]), "rb") as f:
                values = pickle.load(f)
            column = {
                code: i for i, code in enumerate(baseline_order[BASELINE_KIND[name]])
            }
            values = torch.from_numpy(
                np.asarray(values)[:, [column[x] for x in listed]].astype(np.float32)
            ).to(device)
            if draws is None:
                draws = rng.integers(0, values.shape[0], (N_SETS, n_windows))
                multiplicity = torch.from_numpy(
                    np.stack(
                        [np.bincount(d, minlength=values.shape[0]) for d in draws]
                    ).astype(np.float32)
                ).to(device)
            base_volume = (multiplicity @ values).double()
            base_rate = base_volume / base_volume.sum(1, keepdim=True)
            base_share = (multiplicity @ (values > 0).float()).double() / n_windows
            del values
            for view, quantity_sim, quantity_real in (
                ("volume", "vol_sim", "vol_real"),
                ("rows", "pres_sim", "pres_real"),
            ):
                x_sim = _dense_from_coo(
                    coo[quantity_sim], h, local, n_patients, N_SETS, device
                )
                s = (Wf @ x_sim.view(n_patients, -1)).double().view(len(w), N_SETS, -1)
                del x_sim
                x_real = _dense_from_coo(
                    coo[quantity_real], h, local, n_patients, 1, device
                )[:, 0, :]
                r_real = (Wf @ x_real).double()
                if view == "volume":
                    s = s / (W @ cum_sim[:, :, c].reshape(n_patients, -1)).view(
                        len(w), N_SETS, 1
                    )
                    r_real = r_real / (W @ cum_real[:, c]).view(-1, 1)
                    base = base_rate
                    label = "Code frequency (Fig. 3)"
                else:
                    s = s / n_timelines.view(-1, 1, 1)
                    r_real = r_real / n_timelines.view(-1, 1)
                    base = base_share
                    label = "Code prevalence per timeline (Supp. Fig. 6)"
                r_sim = torch.cat(
                    [
                        _pearson_last(s[:, k : k + 32], r_real[:, None, :])[0]
                        for k in range(0, N_SETS, 32)
                    ],
                    1,
                )
                r_base = torch.stack(
                    [_pearson_last(base[j][None, :], r_real)[0] for j in range(N_SETS)],
                    1,
                )
                store[(label, "r", name, h)] = _stack(
                    r_sim.cpu().numpy(), r_base.cpu().numpy()
                )
                if view == "volume":
                    m_sim = torch.cat(
                        [
                            _mrae_last(r_real[:, None, :], s[:, k : k + 32])
                            for k in range(0, N_SETS, 32)
                        ],
                        1,
                    )
                    m_base = torch.stack(
                        [_mrae_last(r_real, base[j][None, :]) for j in range(N_SETS)],
                        1,
                    )
                    store[(label, "mrae", name, h)] = _stack(
                        m_sim.cpu().numpy(), m_base.cpu().numpy()
                    )
                del s, r_real
            torch.cuda.empty_cache()
        print(f"sets: codes {h}d", flush=True)
    return store


def _patient_pairs(first, h, prompt_patient, n_patients, rows, columns, chunk=20000):
    out = torch.zeros((n_patients, len(rows)), dtype=torch.float32, device=first.device)
    for start in range(0, first.shape[0], chunk):
        x = (first[start : start + chunk] < h).float()
        out.index_add_(
            0, prompt_patient[start : start + chunk], x[:, rows] * x[:, columns]
        )
    return out


def _set_cooc(w, position):
    device = DEVICE
    first_sim, first_real, prompt_patient = [], [], []
    for path in _extract_paths():
        with open(path, "rb") as f:
            shard = pickle.load(f)
        first_sim.append(shard["cooc_sim"])
        first_real.append(shard["cooc_real"])
        master = np.array([position[p] for p in shard["patients"]])
        prompt_patient.append(master[shard["prompt_patient"]])
        del shard
    first_sim = np.concatenate(first_sim)
    first_real = np.concatenate(first_real)
    prompt_patient = np.concatenate(prompt_patient)
    n_patients = len(position)
    n_windows = len(prompt_patient)
    codes = cooc_codes()
    rows_i, cols_i = np.tril_indices(len(codes), -1)
    rows_t = torch.from_numpy(rows_i).to(device)
    cols_t = torch.from_numpy(cols_i).to(device)
    Wf = torch.from_numpy(w).float().to(device)
    sim_t = torch.from_numpy(first_sim).to(device)
    real_t = torch.from_numpy(first_real).to(device)
    patient_t = torch.from_numpy(prompt_patient).to(device)
    with open(COOC_CODE_LIST) as f:
        stored_order = json.load(f)
    column = [stored_order.index(c) for c in codes]
    rng = np.random.default_rng(SEED + 3)
    draws = None
    store = {}
    for h in range(1, MAX_HORIZON + 1):
        real = Wf @ _patient_pairs(real_t, h, patient_t, n_patients, rows_t, cols_t)
        with open(COOC_BASELINE.format(h=h), "rb") as f:
            baseline = torch.from_numpy(
                np.stack(pickle.load(f))[:, column].astype(np.float32)
            ).to(device)
        if draws is None:
            draws = rng.integers(0, baseline.shape[0], (N_SETS, n_windows))
            multiplicity = torch.from_numpy(
                np.stack(
                    [np.bincount(d, minlength=baseline.shape[0]) for d in draws]
                ).astype(np.float32)
            ).to(device)
        base = torch.stack(
            [
                ((baseline * multiplicity[j][:, None]).T @ baseline)[rows_t, cols_t]
                for j in range(N_SETS)
            ]
        )
        r_sim = torch.empty((len(w), N_SETS), dtype=torch.float64, device=device)
        for j in range(N_SETS):
            s = Wf @ _patient_pairs(
                sim_t[:, j, :], h, patient_t, n_patients, rows_t, cols_t
            )
            r_sim[:, j] = _pearson_last(s.double(), real.double())[0]
        r_base = torch.stack(
            [
                _pearson_last(base[j][None, :].double(), real.double())[0]
                for j in range(N_SETS)
            ],
            1,
        )
        store[("cooc", h)] = _stack(r_sim.cpu().numpy(), r_base.cpu().numpy())
        del baseline, base
        torch.cuda.empty_cache()
        print(f"sets: cooc {h}d", flush=True)
    return store


def plotted_tests():
    """Gets the 85 plotted tests, their indices in the 99 and the 2,212 pairs."""
    with open(PUBLISHED_CORR, "rb") as f:
        plot = pickle.load(f)["1_days"]
    plotted = plot["codes_plotted"]
    all_codes = value_codes()
    lower = np.tril_indices(len(plotted), -1)
    finite = np.isfinite(plot["ac_corr_matrix_plot"][lower])
    return (
        plotted,
        [all_codes.index(c) for c in plotted],
        lower[0][finite],
        lower[1][finite],
    )


def load_values(position, to85):
    """Reads occasions and values of the 85 tests from the extraction, both sides."""
    out = {}
    for side in ("real", "sim"):
        occ = {"patient": [], "set": [], "bucket": []}
        ent = {"occasion": [], "test": [], "value": []}
        offset = 0
        for path in _extract_paths():
            with open(path, "rb") as f:
                shard = pickle.load(f)
            master = np.array([position[p] for p in shard["patients"]])
            o, e = shard[f"occ_{side}"], shard[f"ent_{side}"]
            occ["patient"].append(
                master[o["patient"].astype(np.int64)].astype(np.int32)
            )
            occ["set"].append(o["set"].astype(np.int16))
            occ["bucket"].append(o["bucket"])
            test = to85[e["test"].astype(np.int64)]
            keep = test >= 0
            ent["occasion"].append(e["occasion"][keep].astype(np.int64) + offset)
            ent["test"].append(test[keep].astype(np.int16))
            ent["value"].append(e["value"][keep])
            offset += len(o["patient"])
            del shard
        out[side] = (
            {k: np.concatenate(v) for k, v in occ.items()},
            {k: np.concatenate(v) for k, v in ent.items()},
        )
    return out


def _baseline_values(h, plotted):
    with open(VALUE_BASELINE.format(h=h), "rb") as f:
        table = pickle.load(f)
    return (
        table["sample_no"].to_numpy().astype(np.int64),
        table[plotted].to_numpy().astype(np.float32),
    )


def corr_from_sums(counts, sums, squares, products, a, b):
    """Gets pairwise Pearson r from per-pair sums."""
    n = counts[..., a, b]
    sx, sy = sums[..., a, b], sums[..., b, a]
    sxx, syy = squares[..., a, b], squares[..., b, a]
    sxy = products[..., a, b]
    return (n * sxy - sx * sy) / torch.sqrt((n * sxx - sx * sx) * (n * syy - sy * sy))


def _patient_sums(dense, patient, n_patients, budget=3_000_000):
    t = dense.shape[1]
    out = torch.zeros((n_patients, 4, t, t), dtype=torch.float64, device=dense.device)
    if dense.shape[0] == 0:
        return out
    present = torch.isfinite(dense)
    values = torch.where(present, dense, torch.zeros_like(dense))
    ids, counts = torch.unique_consecutive(patient, return_counts=True)
    starts = torch.cumsum(counts, 0) - counts
    order = torch.argsort(counts)
    counts_sorted = counts[order].cpu().numpy()
    position = 0
    while position < len(order):
        end = position + 1
        while end < len(order) and (end + 1 - position) * counts_sorted[end] <= budget:
            end += 1
        chunk = order[position:end]
        length = int(counts_sorted[end - 1])
        rank = torch.arange(length, device=dense.device)
        valid = rank[None, :] < counts[chunk][:, None]
        rows = torch.where(
            valid,
            starts[chunk][:, None] + rank[None, :],
            torch.zeros_like(rank)[None, :],
        )
        mask = valid[..., None].double()
        v = values[rows] * mask
        m = present[rows].double() * mask
        vt = v.transpose(1, 2)
        out[ids[chunk], 0] = m.transpose(1, 2) @ m
        out[ids[chunk], 1] = vt @ m
        out[ids[chunk], 2] = (v * v).transpose(1, 2) @ m
        out[ids[chunk], 3] = vt @ v
        position = end
    return out


def dense_occasions(chosen, occ, ent_occasion, ent_test, ent_value, centre, device):
    """Lays the chosen occasions out as rows of centred values, NaN where absent."""
    position = np.searchsorted(chosen, ent_occasion)
    position = np.minimum(position, max(len(chosen) - 1, 0))
    keep = (
        (len(chosen) > 0) & (chosen[position] == ent_occasion)
        if len(chosen)
        else np.zeros(len(ent_occasion), bool)
    )
    dense = torch.full(
        (len(chosen), len(centre)), float("nan"), dtype=torch.float64, device=device
    )
    test = torch.from_numpy(ent_test[keep].astype(np.int64)).to(device)
    value = (
        torch.from_numpy(ent_value[keep].astype(np.float64)).to(device) - centre[test]
    )
    dense[torch.from_numpy(position[keep]).to(device), test] = value
    return dense, torch.from_numpy(occ["patient"][chosen].astype(np.int64)).to(device)


def _n_windows():
    return int(set_assignment()[1].shape[0])


def _set_corr(w, position):
    device = DEVICE
    plotted, index99, a_np, b_np = plotted_tests()
    to85 = np.full(len(value_codes()), -1)
    to85[index99] = np.arange(len(index99))
    data = load_values(position, to85)
    n_patients = len(position)
    W = torch.from_numpy(w).to(device)
    a, b = torch.from_numpy(a_np).to(device), torch.from_numpy(b_np).to(device)
    occ_r, ent_r = data["real"]
    occ_s, ent_s = data["sim"]
    set_of_entry = occ_s["set"][ent_s["occasion"]]
    order = np.argsort(set_of_entry, kind="stable")
    bounds = np.searchsorted(set_of_entry[order], np.arange(N_SETS + 1))
    del set_of_entry
    for k in ("occasion", "test", "value"):
        ent_s[k] = ent_s[k][order]
    del order
    by_set = [np.where(occ_s["set"] == j)[0] for j in range(N_SETS)]
    centre = torch.from_numpy(
        np.array(
            [
                ent_r["value"][ent_r["test"] == t].astype(np.float64).mean()
                for t in range(len(plotted))
            ]
        )
    ).to(device)
    n_windows = _n_windows()
    rng = np.random.default_rng(SEED + 4)
    draws = None
    store = {}
    shape = (len(w), 4, len(plotted), len(plotted))
    for h in range(1, MAX_HORIZON + 1):
        chosen = np.where(occ_r["bucket"] < h)[0]
        dense, patient = dense_occasions(
            chosen,
            occ_r,
            ent_r["occasion"],
            ent_r["test"],
            ent_r["value"],
            centre,
            device,
        )
        s_real = (
            W @ _patient_sums(dense, patient, n_patients).view(n_patients, -1)
        ).view(shape)
        real = corr_from_sums(
            s_real[:, 0], s_real[:, 1], s_real[:, 2], s_real[:, 3], a, b
        )
        sample_no, values = _baseline_values(h, plotted)
        if draws is None:
            n_samples = int(sample_no.max()) + 1
            draws = [
                rng.choice(n_samples, size=n_windows, replace=False)
                for _ in range(N_SETS)
            ]
            picked = torch.zeros(
                (N_SETS, n_samples), dtype=torch.float64, device=device
            )
            for j, d in enumerate(draws):
                picked[j, torch.from_numpy(d).to(device)] = 1.0
        vals = torch.from_numpy(values.astype(np.float64)).to(device) - centre
        present = torch.isfinite(vals)
        v = torch.where(present, vals, torch.zeros_like(vals))
        m = present.double()
        sample_t = torch.from_numpy(sample_no).to(device)
        base = []
        for j in range(N_SETS):
            wr = picked[j, sample_t][:, None]
            base.append(
                corr_from_sums(
                    (m * wr).T @ m,
                    (v * wr).T @ m,
                    (v * v * wr).T @ m,
                    (v * wr).T @ v,
                    a,
                    b,
                )
            )
        base = torch.stack(base)
        del vals, present, v, m
        r_sim = torch.empty((len(w), N_SETS), dtype=torch.float64, device=device)
        for j in range(N_SETS):
            chosen = by_set[j][occ_s["bucket"][by_set[j]] < h]
            lo, hi = bounds[j], bounds[j + 1]
            dense, patient = dense_occasions(
                chosen,
                occ_s,
                ent_s["occasion"][lo:hi],
                ent_s["test"][lo:hi],
                ent_s["value"][lo:hi],
                centre,
                device,
            )
            s = (
                W @ _patient_sums(dense, patient, n_patients).view(n_patients, -1)
            ).view(shape)
            sim = corr_from_sums(s[:, 0], s[:, 1], s[:, 2], s[:, 3], a, b)
            r_sim[:, j] = _pearson_last(sim, real)[0]
            del dense, s
        r_base = torch.stack(
            [_pearson_last(base[j][None, :], real)[0] for j in range(N_SETS)], 1
        )
        store[("corr", h)] = _stack(r_sim.cpu().numpy(), r_base.cpu().numpy())
        torch.cuda.empty_cache()
        print(f"sets: corr {h}d", flush=True)
    return store


def _set_dist(w, position):
    device = DEVICE
    plotted, index99, _, _ = plotted_tests()
    n_tests = len(plotted)
    to85 = np.full(len(value_codes()), -1)
    to85[index99] = np.arange(n_tests)
    data = load_values(position, to85)
    n_patients = len(position)
    Wf = torch.from_numpy(w).float().to(device)
    occ_r, ent_r = data["real"]
    occ_s, ent_s = data["sim"]
    baselines = {h: _baseline_values(h, plotted) for h in range(1, MAX_HORIZON + 1)}
    grids = []
    for t in range(n_tests):
        pool = [ent_r["value"][ent_r["test"] == t], ent_s["value"][ent_s["test"] == t]]
        pool += [v[:, t][np.isfinite(v[:, t])] for _, v in baselines.values()]
        grids.append(np.unique(np.concatenate(pool)))
    offsets = np.concatenate([[0], np.cumsum([len(g) for g in grids])])
    n_values = int(offsets[-1])
    test_of_value = torch.from_numpy(
        np.repeat(np.arange(n_tests), [len(g) for g in grids])
    ).to(device)

    def value_index(test, value):
        out = np.empty(len(test), np.int64)
        for t in range(n_tests):
            sel = test == t
            out[sel] = offsets[t] + np.searchsorted(grids[t], value[sel])
        return out

    vidx_r = value_index(ent_r["test"], ent_r["value"])
    vidx_s = value_index(ent_s["test"], ent_s["value"])
    pat_r = occ_r["patient"][ent_r["occasion"]].astype(np.int64)
    pat_s = occ_s["patient"][ent_s["occasion"]].astype(np.int64)
    bucket_r = occ_r["bucket"][ent_r["occasion"]]
    bucket_s = occ_s["bucket"][ent_s["occasion"]]
    set_s = occ_s["set"][ent_s["occasion"]]
    order = np.argsort(set_s, kind="stable")
    set_bounds = np.searchsorted(set_s[order], np.arange(N_SETS + 1))
    seg_start = torch.from_numpy(offsets[:-1]).to(device)
    seg_end = torch.from_numpy(offsets[1:]).to(device)

    def counts(patients, vidx):
        x = torch.zeros(n_patients * n_values, dtype=torch.float32, device=device)
        x.index_put_(
            (torch.from_numpy(patients * n_values + vidx).to(device),),
            torch.ones(len(vidx), dtype=torch.float32, device=device),
            accumulate=True,
        )
        return x.view(n_patients, n_values)

    def cdf(c):
        cum = torch.cumsum(c.double(), -1)
        zero = torch.zeros(cum.shape[:-1] + (1,), dtype=cum.dtype, device=device)
        padded = torch.cat([zero, cum], -1)
        before = padded[..., seg_start][..., test_of_value]
        total = (padded[..., seg_end] - padded[..., seg_start])[..., test_of_value]
        return (cum - before) / total

    def ks(f1, f2):
        diff = (f1 - f2).abs()
        out = torch.full(
            diff.shape[:-1] + (n_tests,), float("-inf"), dtype=diff.dtype, device=device
        )
        return out.scatter_reduce(
            -1, test_of_value.expand_as(diff), diff, reduce="amax"
        )

    rng = np.random.default_rng(SEED + 4)
    n_windows = _n_windows()
    draws = None
    store = {}
    for h in range(1, MAX_HORIZON + 1):
        keep = bucket_r < h
        f_real = cdf(Wf @ counts(pat_r[keep], vidx_r[keep]))
        sample_no, values = baselines[h]
        if draws is None:
            n_samples = int(sample_no.max()) + 1
            draws = [
                rng.choice(n_samples, size=n_windows, replace=False)
                for _ in range(N_SETS)
            ]
            chosen = np.zeros((N_SETS, n_samples), np.float32)
            for j, d in enumerate(draws):
                chosen[j, d] = 1.0
        row_i, test_i = np.where(np.isfinite(values))
        b_vidx = torch.from_numpy(value_index(test_i, values[row_i, test_i])).to(device)
        b_rows = torch.from_numpy(sample_no[row_i]).to(device)
        chosen_t = torch.from_numpy(chosen).to(device)
        ks_base = torch.empty((len(w), N_SETS), dtype=torch.float64, device=device)
        for j in range(N_SETS):
            c = torch.zeros(n_values, dtype=torch.float32, device=device).index_add_(
                0, b_vidx, chosen_t[j, b_rows]
            )
            ks_base[:, j] = torch.nanmedian(ks(f_real, cdf(c)[None, :]), -1).values
        ks_sim = torch.empty((len(w), N_SETS), dtype=torch.float64, device=device)
        for j in range(N_SETS):
            idx = order[set_bounds[j] : set_bounds[j + 1]]
            idx = idx[bucket_s[idx] < h]
            c = Wf @ counts(pat_s[idx], vidx_s[idx])
            ks_sim[:, j] = torch.nanmedian(ks(f_real, cdf(c)), -1).values
            del c
        store[("dist", h)] = _stack(ks_sim.cpu().numpy(), ks_base.cpu().numpy())
        torch.cuda.empty_cache()
        print(f"sets: dist {h}d", flush=True)
    return store


def _ks_block(real_vals, sets, base_cdfs, w, n_values):
    b1 = w.shape[0]
    real = torch.zeros((b1, n_values), device=w.device)
    real.index_add_(1, real_vals, w)
    cdf_real = torch.cumsum(real, 1) / real.sum(1, keepdim=True)
    ks_sim = torch.empty((b1, sets.shape[1]), device=w.device)
    for j in range(sets.shape[1]):
        counts = torch.zeros((b1, n_values), device=w.device)
        counts.index_add_(1, sets[:, j], w)
        cdf = torch.cumsum(counts, 1) / counts.sum(1, keepdim=True)
        ks_sim[:, j] = (cdf - cdf_real).abs().max(1).values
    ks_base = torch.stack(
        [
            (cdf_real - base_cdfs[j]).abs().max(1).values
            for j in range(base_cdfs.shape[0])
        ],
        1,
    )
    return ks_sim, ks_base


def _set_lengths(position):
    _, patients, real, lengths, entries = _length_prompts()
    _, perm = set_assignment()
    master, weights = patient_weights()
    prompt_cols = np.array([position[p] for p in patients])
    w = np.vstack([np.ones((1, len(master)), np.float32), weights.astype(np.float32)])[
        :, prompt_cols
    ]
    w = torch.from_numpy(w).to(DEVICE)
    rng = np.random.default_rng(SEED + 1)
    store = {}
    for column, kind, sim in ((0, "length", lengths), (1, "age", entries)):
        for h in range(MAX_HORIZON):
            real_h = real[:, h, column].astype(np.int64)
            sets = np.take_along_axis(
                sim[:, h, :].astype(np.int64), perm.astype(np.int64), axis=1
            )
            with open(LENGTH_BASELINE.format(kind=kind, h=h + 1), "rb") as f:
                baseline = np.asarray(pickle.load(f)).astype(np.int64)
            draws = np.stack(
                [
                    rng.choice(baseline, size=len(real_h), replace=True)
                    for _ in range(N_SETS)
                ]
            )
            n_values = int(max(real_h.max(), sets.max(), draws.max())) + 1
            base_counts = np.stack(
                [np.bincount(d, minlength=n_values) for d in draws]
            ).astype(np.float32)
            base_cdfs = torch.from_numpy(
                np.cumsum(base_counts, 1) / base_counts.sum(1, keepdims=True)
            ).to(DEVICE)
            ks_sim, ks_base = _ks_block(
                torch.from_numpy(real_h).to(DEVICE),
                torch.from_numpy(sets).to(DEVICE),
                base_cdfs,
                w,
                n_values,
            )
            store[(kind, h + 1)] = np.stack(
                [ks_sim.cpu().numpy(), ks_base.cpu().numpy()]
            ).astype(np.float32)
        print(f"sets: {kind}", flush=True)
    return store


def run_sets():
    """Computes every agreement per set and bootstrap draw on the GPU."""
    w, position = _gpu_weights()
    out = out_dir("fidelity_sets/sets")
    for part, function in (
        ("lengths", lambda: _set_lengths(position)),
        ("cooc", lambda: _set_cooc(w, position)),
        ("dist", lambda: _set_dist(w, position)),
        ("corr", lambda: _set_corr(w, position)),
        ("codes", lambda: _set_codes(w, position)),
    ):
        store = function()
        with open(os.path.join(out, f"set_{part}_draws.pkl"), "wb") as f:
            pickle.dump(store, f, protocol=4)
        torch.cuda.empty_cache()


def _minus(text):
    return text.replace("-", "−")


def make_supplementary_table6():
    """Writes the paired differences of the simulator against the baseline."""
    out = out_dir("fidelity_sets/sets")
    draws = {}
    for part in ("codes", "cooc", "corr", "dist", "lengths"):
        with open(os.path.join(out, f"set_{part}_draws.pkl"), "rb") as f:
            draws[part] = pickle.load(f)
    rows = []
    for part, key, figure, quantity in TABLE_ROWS:
        for horizon in range(1, MAX_HORIZON + 1):
            if key is None:
                stored = draws["lengths"][(part, horizon)]
            else:
                stored = draws[part][key + (horizon,)]
            sim = np.nanmean(stored[0], 1)
            base = np.nanmean(stored[1], 1)
            diff = sim - base
            low, high = np.nanpercentile(diff[1:], [2.5, 97.5])
            rows.append(
                {
                    "Figure": figure,
                    "Quantity": quantity,
                    "Metric": METRIC[part],
                    "Horizon (days)": horizon,
                    "Simulator": f"{sim[0]:.4f}",
                    "Baseline": f"{base[0]:.4f}",
                    "Simulator − baseline (95% CI)": _minus(
                        f"{diff[0]:.4f} ({low:.4f} to {high:.4f})"
                    ),
                }
            )
    path = os.path.join(TABLES, "SupplementaryTable06.csv")
    pd.DataFrame(rows).to_csv(path, index=False, lineterminator="\r\n")
    print(f"Supplementary Table 6 -> {path}")


def run():
    """Computes the intermediate results."""
    run_codes_by_horizon()
    run_labs_by_horizon()
    patient_weights()
    run_set_extract()
    run_sets()
