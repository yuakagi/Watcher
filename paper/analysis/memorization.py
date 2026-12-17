"""Memorization and membership inference on the first evaluation day"""

import os
import glob
import json
import zlib
import pickle
from concurrent.futures import ProcessPoolExecutor
from datetime import timedelta
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import sparse
from scipy.stats import rankdata
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from watcher.general_params import watcher_config as config
from watcher.models import build_watcher
from watcher.utils.paletes import CUSTOM_PALETTES
from ..paths import MC, DATASET, BLUEPRINT, MAX_WORKERS, out_dir
from ..style import panel_title

LABELLED_DIR = os.path.join(DATASET, "timeline_tables/labelled")
TENSORS = os.path.join(DATASET, "timeline_tensors")
CATALOG = os.path.join(DATASET, "references/catalogs/watcher_catalog.csv")
PERCENTILES = os.path.join(DATASET, "references/laboratory_stats/percentiles_train.csv")
NONNUM = os.path.join(DATASET, "references/laboratory_stats/nonnumeric_stats_train.csv")
DEVICE = "cuda:3"

CODE_MIN, CODE_MAX = 64, 14420
N_CODES = CODE_MAX - CODE_MIN + 1
NUM_MIN, NUM_MAX = 14421, 15021
NONNUM_MIN, NONNUM_MAX = 17, 63
N_BINS = NUM_MAX - NUM_MIN + 1
VALUE_UNMAPPED = 4095
VALUE_SPAN = 4096
ADM_LABEL, DSC_LABEL = 4, 5
PERIOD_END = pd.Timestamp("2022-12-31 23:59:59")
EPOCH = pd.Timestamp("2000-01-01")
HORIZON = pd.Timedelta(days=7)
HORIZON_MIN = 7 * 24 * 60
NOON = pd.Timedelta(hours=12)
DAY = pd.Timedelta(days=1)
CHUNK = 40000

QUERY_SEED = 20261009
NEAREST_SEED = 20261010
NGRAM_SEED = 20261012
MEMBERSHIP_SEED = 20261013
DISTANCE_SEED = 20261024
LOSS_SEED = 20261015
MATCH_SEED = 20261024
N_RESAMPLING = 2000
FPRS = (0.05, 0.01)
TUNE_SHARE = 0.4
KS = (10, 20, 50, 100)
VERIFY_CHUNK = 100000
N_ORDERINGS = 4
BATCH = 8
P = np.uint64(0x100000001B3)
LOW = np.uint64(1)

GENERATED = CUSTOM_PALETTES["ac_blue"][3]
REAL = CUSTOM_PALETTES["bg_gray"][4]
MAIN = CUSTOM_PALETTES["ac_blue"][3]

MAPS = None
CODE_OF = None


def _reference_dir(split: str) -> str:
    """Returns the folder of the reference windows of one split."""
    return out_dir(os.path.join("memorization/reference_windows", split))


def _sequence_dir() -> str:
    """Returns the folder of the event sequences of the training and validation patients."""
    return out_dir("memorization/sequences")


def _rule_dir(rule: str) -> str:
    """Returns the folder of the windows of the first or the random evaluation day."""
    return out_dir(f"memorization/{rule}_day")


def _windows_of_patient(frame: pd.DataFrame) -> list:
    """Gets every 7-day window from 12:00 of each inpatient day of one patient."""
    stamps = frame[config.COL_TIMESTAMP].to_numpy()
    labels = frame[config.COL_LABEL].to_numpy()
    adm = frame.loc[
        frame[config.COL_LABEL] == ADM_LABEL, config.COL_TIMESTAMP
    ].to_numpy()
    dsc = frame.loc[
        frame[config.COL_LABEL] == DSC_LABEL, config.COL_TIMESTAMP
    ].to_numpy()
    is_code = (labels >= CODE_MIN) & (labels <= CODE_MAX)
    code_stamps, code_labels = stamps[is_code], labels[is_code]
    out = []
    for a_no, a in enumerate(adm):
        later = dsc[dsc >= a]
        if later.size == 0:
            continue
        d_end = later[0]
        first = pd.Timestamp(a).floor("D") + NOON
        n_days = int((pd.Timestamp(d_end) - first) / DAY) + 1
        for day in range(max(n_days, 0)):
            t0 = first + day * DAY
            if t0 < pd.Timestamp(a) or t0 > pd.Timestamp(d_end):
                continue
            t1 = t0 + HORIZON
            sel = (code_stamps > np.datetime64(t0)) & (code_stamps <= np.datetime64(t1))
            out.append(
                (
                    a_no,
                    day,
                    t0,
                    bool(t1 > PERIOD_END),
                    np.unique(code_labels[sel]).astype(np.int64) - CODE_MIN,
                )
            )
    return out


def _reference_file(args):
    """Writes the windows of one labelled file."""
    path, folder = args
    name = os.path.basename(path).replace(".pkl", "")
    table = pd.read_pickle(path)
    keep = (table[config.COL_INCLUDED] == 1) & (table[config.COL_TRAIN_PERIOD] == 1)
    table = table.loc[
        keep,
        [config.COL_PID, config.COL_ROW_NO, config.COL_TIMESTAMP, config.COL_LABEL],
    ]
    table = table.sort_values([config.COL_PID, config.COL_ROW_NO], kind="stable")
    meta, indptr, indices = [], [0], []
    for pid, frame in table.groupby(config.COL_PID, sort=False):
        for a_no, day, t0, crosses, codes in _windows_of_patient(frame):
            meta.append((pid, a_no, day, t0, crosses))
            indices.append(codes.astype(np.uint16))
            indptr.append(indptr[-1] + codes.size)
    meta = pd.DataFrame(
        meta,
        columns=[
            "patient_id",
            "admission_no",
            "day",
            "eval_time",
            "crosses_period_end",
        ],
    )
    np.savez(
        os.path.join(folder, f"{name}.npz"),
        indptr=np.asarray(indptr, dtype=np.int64),
        indices=np.concatenate(indices) if indices else np.zeros(0, np.uint16),
    )
    meta.to_pickle(os.path.join(folder, f"{name}_meta.pkl"))
    return len(meta)


def run_reference_windows():
    """Writes every inpatient 7-day window of the training and validation patients, 2011-2022."""
    for split in ("train", "validation"):
        folder = _reference_dir(split)
        paths = sorted(glob.glob(os.path.join(LABELLED_DIR, f"labelled_{split}_*.pkl")))
        with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
            total = sum(executor.map(_reference_file, [(p, folder) for p in paths]))
        print(f"reference windows ({split}): {total:,}")


def _build_maps() -> dict:
    """Creates the canonical value maps and the inverse maps for printed results."""
    catalog = pd.read_csv(
        CATALOG, usecols=["original_value", "label"], dtype={"original_value": str}
    )
    code_of = dict(zip(catalog["original_value"], catalog["label"]))
    token_of = {v: k for k, v in code_of.items() if NONNUM_MIN <= v <= NONNUM_MAX}
    num_rep = np.zeros((N_CODES, N_BINS), dtype=np.uint16)
    nonnum_rep = np.zeros((N_CODES, NONNUM_MAX + 1), dtype=np.uint16)
    printed = {}
    pct = pd.read_csv(PERCENTILES, header=0, dtype={"item_code": str, "unit": str})
    pct = pct.sort_values("count", ascending=False).drop_duplicates("item_code")
    pct_cols = [c for c in pct.columns if c not in ("item_code", "unit", "count")]
    values = np.char.strip(
        np.round(pct[pct_cols].to_numpy(dtype=float), decimals=5).astype(str)
    )
    units = pct["unit"].fillna("").str.strip().to_numpy()
    for row, (item, unit) in enumerate(zip(pct["item_code"], units)):
        label = code_of.get(item)
        if label is None or not CODE_MIN <= label <= CODE_MAX:
            continue
        first = {}
        for b in range(N_BINS):
            text = f"{values[row, b]} {unit}"
            first.setdefault(text, b)
            num_rep[label - CODE_MIN, b] = 100 + first[text]
            printed[(label, text)] = 100 + first[text]
    nonnum = pd.read_csv(NONNUM, header=0, dtype=str, keep_default_na=False)
    for item, g in nonnum.groupby("item_code"):
        label = code_of.get(item)
        if label is None or not CODE_MIN <= label <= CODE_MAX:
            continue
        first = {}
        for token, text in zip(g["token"], g["nonnumeric"]):
            t = code_of.get(token)
            if t is None:
                continue
            first.setdefault(text, t)
            nonnum_rep[label - CODE_MIN, t] = first[text]
            printed.setdefault((label, text), first[text])
    for c in range(N_CODES):
        for t in range(NONNUM_MIN, NONNUM_MAX + 1):
            if nonnum_rep[c, t] == 0:
                nonnum_rep[c, t] = t
                printed.setdefault((c + CODE_MIN, token_of[t]), t)
    return {
        "code_of": code_of,
        "num_rep": num_rep,
        "nonnum_rep": nonnum_rep,
        "printed": printed,
    }


def _init_maps():
    """Loads the value maps in a worker."""
    global MAPS
    with open(os.path.join(_sequence_dir(), "maps.pkl"), "rb") as f:
        MAPS = pickle.load(f)


def _events_of_labelled(table: pd.DataFrame) -> pd.DataFrame:
    """Gets canonical events from labelled rows sorted by patient and row number."""
    labels = table[config.COL_LABEL].to_numpy()
    rid = table[config.COL_RECORD_ID].to_numpy()
    pid = table[config.COL_PID].to_numpy()
    nxt = np.append(labels[1:], -1)
    same = np.append((rid[1:] == rid[:-1]) & (pid[1:] == pid[:-1]), False)
    is_code = (labels >= CODE_MIN) & (labels <= CODE_MAX)
    code = labels[is_code] - CODE_MIN
    nv = nxt[is_code]
    ok = same[is_code]
    value = np.zeros(code.size, dtype=np.int64)
    num = ok & (nv >= NUM_MIN) & (nv <= NUM_MAX)
    value[num] = MAPS["num_rep"][code[num], nv[num] - NUM_MIN]
    value[num & (value == 0)] = 100 + nv[num & (value == 0)] - NUM_MIN
    non = ok & (nv >= NONNUM_MIN) & (nv <= NONNUM_MAX)
    value[non] = MAPS["nonnum_rep"][code[non], nv[non]]
    stamps = table[config.COL_TIMESTAMP].to_numpy()[is_code]
    return pd.DataFrame(
        {
            "patient_id": pid[is_code],
            "minutes": (
                (stamps - np.datetime64(EPOCH)) // np.timedelta64(1, "m")
            ).astype(np.int64),
            "age_minutes": (
                table[config.COL_TIMEDELTA].to_numpy()[is_code]
                // np.timedelta64(1, "m")
            ).astype(np.int64),
            "code": code.astype(np.int64),
            "value": value,
            "late": stamps > np.datetime64(PERIOD_END),
        }
    )


def _labelled_rows(path: str, patients=None) -> pd.DataFrame:
    """Reads the included rows of one labelled file in patient and row order."""
    table = pd.read_pickle(path)
    keep = (
        table[config.COL_INCLUDED] == 1
        if patients is None
        else table[config.COL_PID].isin(patients)
    )
    table = table.loc[
        keep,
        [
            config.COL_PID,
            config.COL_RECORD_ID,
            config.COL_ROW_NO,
            config.COL_TIMESTAMP,
            config.COL_TIMEDELTA,
            config.COL_LABEL,
        ],
    ]
    return table.sort_values([config.COL_PID, config.COL_ROW_NO], kind="stable")


def _sequence_file(path: str) -> int:
    """Writes the event sequences of every patient of one labelled file."""
    name = os.path.basename(path).replace(".pkl", "")
    df = _events_of_labelled(_labelled_rows(path))
    df = df.sort_values(["patient_id", "minutes", "code", "value"], kind="stable")
    pids, starts = np.unique(df["patient_id"].to_numpy(), return_index=True)
    order = np.argsort(starts)
    pids, starts = pids[order], starts[order]
    np.savez(
        os.path.join(_sequence_dir(), f"{name}.npz"),
        patient_id=pids.astype(str),
        offsets=np.append(starts, len(df)).astype(np.int64),
        minutes=df["minutes"].to_numpy(np.int64),
        code=df["code"].to_numpy(np.uint16),
        value=df["value"].to_numpy(np.uint16),
        late=df["late"].to_numpy(bool),
    )
    return len(df)


def _real_of_test_file(args) -> dict:
    """Gets the real events of the query windows from one labelled test file."""
    path, wanted = args
    df = _events_of_labelled(_labelled_rows(path, patients=wanted.keys()))
    out = {}
    for pid, g in df.groupby("patient_id"):
        t0 = wanted[pid]
        g = g.loc[(g["age_minutes"] > t0) & (g["age_minutes"] <= t0 + HORIZON_MIN)]
        g = g.sort_values(["age_minutes", "code", "value"], kind="stable")
        out[pid] = (
            g["age_minutes"].to_numpy(np.int64),
            g["code"].to_numpy(np.uint16),
            g["value"].to_numpy(np.uint16),
        )
    return out


def _generated_of_query(q: dict):
    """Gets the generated events of one query window."""
    if not q["draw_present"]:
        return None
    pdir = os.path.join(MC, q["shard"], q["patient"], q["admission"])
    sim = pd.read_pickle(os.path.join(pdir, f"day{q['day_index']}.pkl"))
    sim = sim.loc[sim[config.COL_PID] == f"simulation{q['draw']}"]
    t0, t1 = q["eval_time"], q["eval_time"] + HORIZON
    sim = sim.loc[(sim[config.COL_AGE] > t0) & (sim[config.COL_AGE] <= t1)]
    labels = sim[config.COL_CODE].astype(str).map(MAPS["code_of"])
    keep = labels.notna() & labels.between(CODE_MIN, CODE_MAX)
    sim, labels = sim.loc[keep], labels[keep].astype(np.int64)
    results = sim[config.COL_RESULT].fillna("").astype(str).str.strip().to_numpy()
    values = []
    for label, text in zip(labels, results):
        if text == "":
            values.append(0)
            continue
        values.append(MAPS["printed"].get((label, text), VALUE_UNMAPPED))
    df = pd.DataFrame(
        {
            "age_minutes": (
                sim[config.COL_AGE].to_numpy() // np.timedelta64(1, "m")
            ).astype(np.int64),
            "code": labels.to_numpy() - CODE_MIN,
            "value": np.asarray(values, dtype=np.int64),
        }
    )
    df = df.sort_values(["age_minutes", "code", "value"], kind="stable")
    return (
        df["age_minutes"].to_numpy(np.int64),
        df["code"].to_numpy(np.uint16),
        df["value"].to_numpy(np.uint16),
    )


def _init_catalog():
    """Loads the code labels of the catalog in a worker."""
    global CODE_OF
    catalog = pd.read_csv(CATALOG, usecols=["original_value", "label"])
    CODE_OF = dict(zip(catalog["original_value"].astype(str), catalog["label"]))


def _code_labels(frame: pd.DataFrame, t0, t1) -> np.ndarray:
    """Gets the code labels present in (t0, t1]."""
    rows = frame.loc[(frame[config.COL_AGE] > t0) & (frame[config.COL_AGE] <= t1)]
    labels = (
        rows[config.COL_CODE]
        .astype(str)
        .map(CODE_OF)
        .dropna()
        .astype(np.int64)
        .to_numpy()
    )
    labels = labels[(labels >= CODE_MIN) & (labels <= CODE_MAX)]
    return np.unique(labels) - CODE_MIN


def _query_of_patient(args):
    """Draws one admission, day and timeline of a test patient and cuts the windows of a day rule."""
    shard, patient, rule = args
    pdir = os.path.join(MC, shard, patient)
    rng = np.random.default_rng(QUERY_SEED + zlib.crc32(patient.encode()))
    candidates = []
    for admission in sorted(d for d in os.listdir(pdir) if d.startswith("admission")):
        days = sorted(
            f
            for f in os.listdir(os.path.join(pdir, admission))
            if f.startswith("day") and f.endswith(".pkl")
        )
        if days:
            candidates.append((admission, days))
    if not candidates:
        return None
    admission, days = candidates[rng.integers(len(candidates))]
    day_file = days[rng.integers(len(days))]
    draw = int(rng.integers(256))
    if rule == "first":
        day_file = min(days, key=lambda f: int(f[3:-4]))
    with open(os.path.join(pdir, admission, "admission_info.pkl"), "rb") as f:
        info = pickle.load(f)
    day_index = int(day_file[3:-4])
    t0 = info[0].floor("D") + timedelta(days=day_index, hours=12)
    t1 = t0 + timedelta(days=7)
    sim = pd.read_pickle(os.path.join(pdir, admission, day_file))
    name = f"simulation{draw}"
    present = name in set(pd.unique(sim[config.COL_PID]))
    full = pd.read_pickle(os.path.join(pdir, "full_timeline.pkl"))
    return {
        "shard": shard,
        "patient": patient,
        "patient_id": str(full[config.COL_PID].iloc[0]),
        "admission": admission,
        "day_index": day_index,
        "eval_time": t0,
        "draw": draw,
        "draw_present": present,
        "generated": (
            _code_labels(sim.loc[sim[config.COL_PID] == name], t0, t1)
            if present
            else None
        ),
        "real": _code_labels(full, t0, t1),
    }


def run_queries(rule: str):
    """Draws one generated and the real 7-day window per test patient on the first or a random day."""
    jobs = [
        (s, p, rule)
        for s in sorted(os.listdir(MC))
        for p in sorted(os.listdir(os.path.join(MC, s)))
        if os.path.isdir(os.path.join(MC, s, p))
    ]
    with ProcessPoolExecutor(
        max_workers=MAX_WORKERS, initializer=_init_catalog
    ) as executor:
        rows = [
            r
            for r in executor.map(_query_of_patient, jobs, chunksize=16)
            if r is not None
        ]
    with open(os.path.join(_rule_dir(rule), "queries.pkl"), "wb") as f:
        pickle.dump(rows, f, protocol=4)
    print(f"queries ({rule} day): {len(rows):,} patients")


def run_sequences():
    """Writes the event sequences of the training and validation patients."""
    with open(os.path.join(_sequence_dir(), "maps.pkl"), "wb") as f:
        pickle.dump(_build_maps(), f, protocol=4)
    _init_maps()
    paths = [
        p
        for split in ("train", "validation")
        for p in sorted(
            glob.glob(os.path.join(LABELLED_DIR, f"labelled_{split}_*.pkl"))
        )
    ]
    with ProcessPoolExecutor(
        max_workers=MAX_WORKERS, initializer=_init_maps
    ) as executor:
        total = sum(executor.map(_sequence_file, paths))
    print(f"sequences: {total:,} events")


def run_query_sequences(rule: str):
    """Writes the event sequences of the generated and real query windows of a day rule."""
    _init_maps()
    with open(os.path.join(_rule_dir(rule), "queries.pkl"), "rb") as f:
        queries = pickle.load(f)
    wanted = {
        q["patient_id"]: int(q["eval_time"] / pd.Timedelta(minutes=1)) for q in queries
    }
    real = {}
    test_paths = sorted(glob.glob(os.path.join(LABELLED_DIR, "labelled_test_*.pkl")))
    with ProcessPoolExecutor(
        max_workers=MAX_WORKERS, initializer=_init_maps
    ) as executor:
        for part in executor.map(_real_of_test_file, [(p, wanted) for p in test_paths]):
            real.update(part)
        generated = list(executor.map(_generated_of_query, queries, chunksize=16))
    empty = (np.zeros(0, np.int64), np.zeros(0, np.uint16), np.zeros(0, np.uint16))
    rows = [
        {
            "query": i,
            "patient_id": q["patient_id"],
            "generated": g,
            "real": real.get(q["patient_id"], empty),
        }
        for i, (q, g) in enumerate(zip(queries, generated))
    ]
    with open(os.path.join(_rule_dir(rule), "query_sequences.pkl"), "wb") as f:
        pickle.dump(rows, f, protocol=4)


def _dense(sets: list, device: str):
    """Writes code sets as a dense 0/1 matrix on the device."""
    m = torch.zeros((len(sets), N_CODES), dtype=torch.float16, device=device)
    rows = (
        np.concatenate([np.full(len(s), i) for i, s in enumerate(sets)])
        if sets
        else np.zeros(0, int)
    )
    cols = np.concatenate(sets) if sets else np.zeros(0, int)
    if rows.size:
        m[
            torch.as_tensor(rows, device=device),
            torch.as_tensor(cols.astype(np.int64), device=device),
        ] = 1
    return m


def run_nearest(rule: str):
    """Finds the smallest Jaccard distance of each query window to every training window."""
    folder = _rule_dir(rule)
    with open(os.path.join(folder, "queries.pkl"), "rb") as f:
        queries = pickle.load(f)
    sets = [q["generated"] for q in queries] + [q["real"] for q in queries]
    q = _dense(sets, DEVICE)
    q_size = q.sum(1).float()
    best = torch.full((len(sets),), 2.0, device=DEVICE)
    n_reference = 0
    for path in sorted(
        glob.glob(os.path.join(_reference_dir("train"), "labelled_*.npz"))
    ):
        z = np.load(path)
        indptr, indices = z["indptr"], z["indices"]
        n = indptr.size - 1
        for c0 in range(0, n, CHUNK):
            c1 = min(n, c0 + CHUNK)
            r = _dense(
                [
                    indices[indptr[i] : indptr[i + 1]].astype(np.int64)
                    for i in range(c0, c1)
                ],
                DEVICE,
            )
            r_size = r.sum(1).float()
            inter = (q @ r.T).float()
            union = q_size[:, None] + r_size[None, :] - inter
            dist = torch.where(
                union > 0, 1 - inter / union.clamp(min=1), torch.zeros_like(union)
            )
            best = torch.minimum(best, dist.min(1).values)
        n_reference += n
    out = pd.DataFrame(
        {
            "kind": ["generated"] * len(queries) + ["real"] * len(queries),
            "query": list(range(len(queries))) * 2,
            "n_codes": [len(s) for s in sets],
            "distance": best.cpu().numpy(),
        }
    )
    out.to_pickle(os.path.join(folder, "nearest.pkl"))
    print(f"nearest: {len(sets):,} queries x {n_reference:,} training windows")


def _bootstrap_row(name: str, values: dict) -> dict:
    """Formats the estimates and percentile intervals of the two arms and their difference."""
    diff = values["generated"][1] - values["real"][1]
    return {
        "measure": name,
        "generated": values["generated"][0],
        "generated_low": np.percentile(values["generated"][1], 2.5),
        "generated_high": np.percentile(values["generated"][1], 97.5),
        "real": values["real"][0],
        "real_low": np.percentile(values["real"][1], 2.5),
        "real_high": np.percentile(values["real"][1], 97.5),
        "difference": values["generated"][0] - values["real"][0],
        "difference_low": np.percentile(diff, 2.5),
        "difference_high": np.percentile(diff, 97.5),
    }


def run_nearest_summary(rule: str):
    """Compares the nearest training windows of generated and real windows, per test patient."""
    folder = _rule_dir(rule)
    wide = pd.read_pickle(os.path.join(folder, "nearest.pkl")).pivot(
        index="query", columns="kind"
    )
    n = len(wide)
    arms = {}
    for arm in ("generated", "real"):
        d = wide[("distance", arm)].to_numpy()
        c = wide[("n_codes", arm)].to_numpy()
        arms[arm] = {"d": d, "c": c, "nonempty": c > 0}
    rng = np.random.default_rng(NEAREST_SEED)
    draws = rng.integers(0, n, size=(N_RESAMPLING, n))
    rows = []
    measures = {
        "exact_match": lambda d: d == 0,
        "within_0.05": lambda d: d <= 0.05,
        "within_0.10": lambda d: d <= 0.10,
    }
    for name, within in measures.items():
        values = {}
        for arm, a in arms.items():
            flag = within(a["d"]) & (a["c"] > 0)
            ne = a["nonempty"]
            values[arm] = (
                flag[ne].mean(),
                np.array([flag[i][ne[i]].mean() for i in draws]),
            )
        rows.append(_bootstrap_row(name, values))
    values = {
        arm: (
            np.mean(a["d"][a["nonempty"]]),
            np.array([np.mean(a["d"][i][a["nonempty"][i]]) for i in draws]),
        )
        for arm, a in arms.items()
    }
    rows.append(_bootstrap_row("mean_distance", values))
    table = pd.DataFrame(rows)
    table["n_nonempty_generated"] = int(arms["generated"]["nonempty"].sum())
    table["n_nonempty_real"] = int(arms["real"]["nonempty"].sum())
    table.to_csv(os.path.join(folder, "nearest_summary.csv"), index=False)
    print(table[["measure", "generated", "real", "difference"]].round(4).to_string())


def _mix(e: np.ndarray) -> np.ndarray:
    """Spreads event keys over 64 bits (splitmix64)."""
    z = e.astype(np.uint64) + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def _payload_key(code: np.ndarray, value: np.ndarray) -> np.ndarray:
    """Combines a code and its canonical result into one event key."""
    return code.astype(np.uint64) * np.uint64(VALUE_SPAN) + value.astype(np.uint64)


def _gram_hashes(m: np.ndarray, end: np.ndarray, k: int):
    """Hashes every k-event run inside one sequence, with the lowest bit cleared."""
    n = m.size - k + 1
    if n <= 0:
        return np.zeros(0, np.int64), np.zeros(0, np.uint64)
    h = np.zeros(n, dtype=np.uint64)
    for t in range(k):
        np.multiply(h, P, out=h)
        np.add(h, m[t : n + t], out=h)
    starts = np.flatnonzero(np.arange(n) + k <= end[:n])
    return starts, h[starts] & ~LOW


def _load_training() -> dict:
    """Concatenates the event sequences of the training patients."""
    paths = sorted(glob.glob(os.path.join(_sequence_dir(), "labelled_train_*.npz")))
    parts = [np.load(p) for p in paths]
    sizes = [z["code"].size for z in parts]
    shift = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    offsets = np.concatenate(
        [z["offsets"][:-1] + s for z, s in zip(parts, shift)] + [[sum(sizes)]]
    ).astype(np.int64)
    lengths = np.diff(offsets)
    return {
        "code": np.concatenate([z["code"] for z in parts]),
        "value": np.concatenate([z["value"] for z in parts]),
        "minutes": np.concatenate([z["minutes"] for z in parts]),
        "late": np.concatenate([z["late"] for z in parts]),
        "end": np.repeat(offsets[1:], lengths),
    }


def _content_mismatches(
    q_mix: np.ndarray,
    q_starts: np.ndarray,
    t_mix: np.ndarray,
    seg_first: np.ndarray,
    index: np.ndarray,
    hit: np.ndarray,
    k: int,
) -> np.ndarray:
    """Flags hash hits whose events differ from the first training occurrence."""
    # NOTE: _mix is invertible, so equal keys mean equal codes and results
    mismatched = np.zeros(hit.size, dtype=bool)
    steps = np.arange(k)
    found = np.flatnonzero(hit)
    for c0 in range(0, found.size, VERIFY_CHUNK):
        part = found[c0 : c0 + VERIFY_CHUNK]
        q_runs = q_mix[q_starts[part][:, None] + steps]
        t_runs = t_mix[seg_first[index[part]][:, None] + steps]
        mismatched[part] = (q_runs != t_runs).any(axis=1)
    return mismatched


def run_ngram(rule: str):
    """Finds the k-event runs of each query window that occur in a training patient's record."""
    folder = _rule_dir(rule)
    train = _load_training()
    with open(os.path.join(folder, "query_sequences.pkl"), "rb") as f:
        rows = pickle.load(f)
    seqs, meta = [], []
    for r in rows:
        for kind in ("generated", "real"):
            if r[kind] is None:
                continue
            seqs.append(r[kind])
            meta.append({"kind": kind, "query": r["query"]})
    q_len = np.array([s[1].size for s in seqs])
    q_off = np.concatenate([[0], np.cumsum(q_len)]).astype(np.int64)
    q_code = np.concatenate([s[1] for s in seqs]).astype(np.uint16)
    q_value = np.concatenate([s[2] for s in seqs]).astype(np.uint16)
    q_minutes = np.concatenate([s[0] for s in seqs]).astype(np.int64)
    q_end = np.repeat(q_off[1:], q_len)
    q_seq = np.repeat(np.arange(len(seqs)), q_len)
    n_seq = len(seqs)
    t_mix = _mix(_payload_key(train["code"], train["value"]))
    q_mix = _mix(_payload_key(q_code, q_value))
    table = pd.DataFrame(meta)
    table["n_events"] = q_len
    checks = {}
    for k in KS:
        t_starts, t_hash = _gram_hashes(t_mix, train["end"], k)
        t_hash |= train["late"][t_starts + k - 1].astype(np.uint64)
        order = np.argsort(t_hash, kind="quicksort")
        t_hash = t_hash[order]
        t_pos = t_starts[order]
        del order, t_starts
        starts = np.flatnonzero(np.concatenate([[True], t_hash[1:] != t_hash[:-1]]))
        seg_hash = t_hash[starts]
        multi = (train["minutes"][t_pos] != train["minutes"][t_pos + k - 1]).astype(
            np.uint8
        )
        seg_multi = np.maximum.reduceat(multi, starts)
        seg_first = t_pos[starts]
        del t_hash, t_pos, multi
        q_starts, q_hash = _gram_hashes(q_mix, q_end, k)
        i = np.searchsorted(seg_hash, q_hash)
        i_ok = i < seg_hash.size
        hit = np.zeros(q_hash.size, dtype=bool)
        hit[i_ok] = seg_hash[i[i_ok]] == q_hash[i_ok]
        mismatched = _content_mismatches(q_mix, q_starts, t_mix, seg_first, i, hit, k)
        checks[k] = {
            "n_hits": int(hit.sum()),
            "content_mismatches": int(mismatched.sum()),
        }
        hit &= ~mismatched  # <- Only matches confirmed by the events count
        s0 = np.where(hit, i, -1)
        seq_of = q_seq[q_starts]
        q_multi = q_minutes[q_starts] != q_minutes[q_starts + k - 1]
        t_multi = np.where(hit, seg_multi[s0] > 0, False)
        table[f"k{k}_hit"] = np.bincount(seq_of[hit], minlength=n_seq) > 0
        table[f"k{k}_both_multi"] = (
            np.bincount(seq_of[hit & q_multi & t_multi], minlength=n_seq) > 0
        )
        print(
            f"ngram k={k}: {q_starts.size:,} query runs, "
            f"{checks[k]['n_hits']:,} hash hits, "
            f"{checks[k]['content_mismatches']} not matching the events"
        )
    table.to_pickle(os.path.join(folder, "ngram.pkl"))
    with open(os.path.join(folder, "ngram_check.json"), "w") as f:
        json.dump(checks, f, indent=1)


def _ngram_arms(rule: str):
    """Reads the shared-run flags of the generated and real windows of the same patients."""
    table = pd.read_pickle(os.path.join(_rule_dir(rule), "ngram.pkl"))
    arms = {
        arm: table[table["kind"] == arm].set_index("query").sort_index()
        for arm in ("generated", "real")
    }
    index = arms["real"].index.intersection(arms["generated"].index)
    arms = {a: t.loc[index] for a, t in arms.items()}
    n = len(index)
    rng = np.random.default_rng(NGRAM_SEED)
    draws = rng.integers(0, n, size=(N_RESAMPLING, n))
    ne = {a: (t["n_events"].to_numpy() > 0).astype(float) for a, t in arms.items()}
    return arms, draws, ne


def _boot_rate(v, ne, draws) -> np.ndarray:
    """Gets the replicate rates over the non-empty windows."""
    vv, nn = v[draws] * ne[draws], ne[draws]
    return vv.sum(1) / nn.sum(1)


def run_ngram_summary(rule: str):
    """Compares the shared runs of generated and real windows, per test patient."""
    arms, draws, ne = _ngram_arms(rule)
    rows = []
    for k in KS:
        for measure in ("hit", "both_multi"):
            est, boot = {}, {}
            for a in arms:
                v = arms[a][f"k{k}_{measure}"].to_numpy(dtype=float)
                est[a] = (v * ne[a]).sum() / ne[a].sum()
                boot[a] = _boot_rate(v, ne[a], draws)
            d = boot["generated"] - boot["real"]
            rows.append(
                {
                    "k": k,
                    "measure": measure,
                    "generated": est["generated"],
                    "real": est["real"],
                    "difference": est["generated"] - est["real"],
                    "difference_low": np.percentile(d, 2.5),
                    "difference_high": np.percentile(d, 97.5),
                    "generated_low": np.percentile(boot["generated"], 2.5),
                    "generated_high": np.percentile(boot["generated"], 97.5),
                    "real_low": np.percentile(boot["real"], 2.5),
                    "real_high": np.percentile(boot["real"], 97.5),
                }
            )
    table = pd.DataFrame(rows)
    for a in arms:
        table[f"events_median_{a}"] = float(arms[a]["n_events"][ne[a] > 0].median())
    table.to_csv(os.path.join(_rule_dir(rule), "runs_summary.csv"), index=False)
    print(
        table[["k", "measure", "generated", "real", "difference"]].round(4).to_string()
    )


def run_deciles(rule: str):
    """Standardises the shared-run comparison for event count over deciles."""
    arms, draws, ne = _ngram_arms(rule)
    events = {a: t["n_events"].to_numpy() for a, t in arms.items()}
    pooled = np.concatenate([events[a][ne[a] > 0] for a in arms])
    edges = np.quantile(pooled, np.arange(1, 10) / 10)
    strata = {a: np.searchsorted(edges, events[a], side="left") for a in arms}
    pooled_strata = np.concatenate([strata[a][ne[a] > 0] for a in arms])
    weights = np.bincount(pooled_strata, minlength=10) / pooled_strata.size
    rows = []
    for k in KS:
        for measure in ("hit", "both_multi"):
            est, boot = {}, {}
            for a in arms:
                v = arms[a][f"k{k}_{measure}"].to_numpy(dtype=float)
                rates, b_rates = [], []
                for i in range(10):
                    m = ((strata[a] == i) & (ne[a] > 0)).astype(float)
                    rates.append((v * m).sum() / max(m.sum(), 1))
                    b_rates.append(_boot_rate(v, m, draws))
                est[a] = float(np.dot(weights, rates))
                boot[a] = np.nansum(np.vstack(b_rates).T * weights, axis=1)
            d = boot["generated"] - boot["real"]
            rows.append(
                {
                    "k": k,
                    "measure": measure,
                    "generated": est["generated"],
                    "real": est["real"],
                    "difference": est["generated"] - est["real"],
                    "difference_low": np.percentile(d, 2.5),
                    "difference_high": np.percentile(d, 97.5),
                }
            )
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(_rule_dir(rule), "standardised_deciles.csv"), index=False)
    print(table[["k", "measure", "difference"]].round(4).to_string())


def _reference_meta(split: str) -> pd.DataFrame:
    """Reads the window metadata of one split."""
    paths = sorted(glob.glob(os.path.join(_reference_dir(split), "labelled_*.npz")))
    return pd.concat(
        [pd.read_pickle(p.replace(".npz", "_meta.pkl")) for p in paths],
        ignore_index=True,
    )


def _two_windows(meta: pd.DataFrame) -> pd.DataFrame:
    """Gets the first and a randomly drawn window of one admission drawn per patient."""
    rows = []
    for pid, g in meta.groupby("patient_id", sort=True):
        rng = np.random.default_rng(MEMBERSHIP_SEED + zlib.crc32(str(pid).encode()))
        admissions = np.sort(g["admission_no"].unique())
        a = admissions[rng.integers(admissions.size)]
        days = g[g["admission_no"] == a]
        drawn = days.index[rng.integers(len(days))]
        first = days["day"].idxmin()
        rows.append(
            {
                "patient_id": pid,
                "admission_no": a,
                "day_first": days.at[first, "day"],
                "eval_time_first": days.at[first, "eval_time"],
                "day_random": days.at[drawn, "day"],
                "eval_time_random": days.at[drawn, "eval_time"],
            }
        )
    return pd.DataFrame(rows)


def run_membership():
    """Matches training to validation patients on the admission year and splits them for tuning."""
    train = _two_windows(_reference_meta("train"))
    val = _two_windows(_reference_meta("validation"))
    for df in (train, val):
        df["year"] = df["eval_time_first"].dt.year
    rng = np.random.default_rng(MATCH_SEED)
    members = []
    for year, g in val.groupby("year"):
        pool = train[train["year"] == year]
        members.append(pool.loc[rng.choice(pool.index, size=len(g), replace=False)])
    cand = pd.concat(
        [pd.concat(members).assign(label=1), val.assign(label=0)], ignore_index=True
    )
    cand["split"] = "eval"
    for _, g in cand.groupby(["year", "label"]):
        n_tune = int(round(TUNE_SHARE * len(g)))
        cand.loc[rng.choice(g.index, size=n_tune, replace=False), "split"] = "tune"
    cand["comparison"] = "main"
    cand.to_pickle(os.path.join(out_dir("memorization/membership"), "candidates.pkl"))
    print(cand.groupby(["label", "split"]).size().unstack())


def _auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Gets the AUROC with ties counted as one half."""
    r = rankdata(np.concatenate([pos, neg]))
    return float(
        (r[: pos.size].sum() - pos.size * (pos.size + 1) / 2) / (pos.size * neg.size)
    )


def _threshold_for(neg: np.ndarray, fpr: float) -> float:
    """Gets the smallest threshold whose non-member share at or above it is at most fpr."""
    for t in np.unique(neg):
        if (neg >= t).mean() <= fpr:
            return float(t)
    return float(np.inf)


def _evaluate(df: pd.DataFrame, score: str, rng) -> dict:
    """Fixes the direction and thresholds on the tuning patients and evaluates on the rest."""
    tune, ev = df[df["split"] == "tune"], df[df["split"] == "eval"]
    pos_t = tune.loc[tune["label"] == 1, score].to_numpy()
    neg_t = tune.loc[tune["label"] == 0, score].to_numpy()
    pos_e = ev.loc[ev["label"] == 1, score].to_numpy()
    neg_e = ev.loc[ev["label"] == 0, score].to_numpy()
    sign = 1.0 if _auroc(pos_t, neg_t) >= 0.5 else -1.0
    res = {
        "n_tune": [int(pos_t.size), int(neg_t.size)],
        "n_eval": [int(pos_e.size), int(neg_e.size)],
        "direction": "original" if sign > 0 else "reversed",
        "auroc_eval_original": _auroc(pos_e, neg_e),
    }
    bi = [
        (
            rng.integers(0, pos_e.size, pos_e.size),
            rng.integers(0, neg_e.size, neg_e.size),
        )
        for _ in range(N_RESAMPLING)
    ]
    boot = np.array([_auroc(pos_e[a], neg_e[b]) for a, b in bi])
    res["auroc_eval_original_ci"] = [
        float(np.percentile(boot, 2.5)),
        float(np.percentile(boot, 97.5)),
    ]
    for fpr in FPRS:
        t = _threshold_for(sign * neg_t, fpr)
        b_tpr = np.array([(sign * pos_e[a] >= t).mean() for a, _ in bi])
        b_fpr = np.array([(sign * neg_e[b] >= t).mean() for _, b in bi])
        res[f"fpr{int(fpr * 100)}"] = {
            "threshold": t,
            "tpr": float((sign * pos_e >= t).mean()),
            "fpr": float((sign * neg_e >= t).mean()),
            "tpr_ci": [
                float(np.percentile(b_tpr, 2.5)),
                float(np.percentile(b_tpr, 97.5)),
            ],
            "fpr_ci": [
                float(np.percentile(b_fpr, 2.5)),
                float(np.percentile(b_fpr, 97.5)),
            ],
        }
    return res


def _candidate_events(cand: pd.DataFrame, rule: str) -> list:
    """Gets the event sets of each candidate's window of a day rule, rows of 2011-2022 only."""
    t0 = {
        pid: int((t - EPOCH) / pd.Timedelta(minutes=1))
        for pid, t in zip(cand["patient_id"], cand[f"eval_time_{rule}"])
    }
    events = {}
    paths = sorted(
        glob.glob(os.path.join(_sequence_dir(), "labelled_train_*.npz"))
    ) + sorted(glob.glob(os.path.join(_sequence_dir(), "labelled_validation_*.npz")))
    for path in paths:
        z = np.load(path)
        pids, offsets = z["patient_id"], z["offsets"]
        minutes, late = z["minutes"], z["late"]
        code, value = z["code"].astype(np.int64), z["value"].astype(np.int64)
        for i, pid in enumerate(pids):
            if pid not in t0 or pid in events:
                continue
            a, b = offsets[i], offsets[i + 1]
            sel = (
                (minutes[a:b] > t0[pid])
                & (minutes[a:b] <= t0[pid] + HORIZON_MIN)
                & ~late[a:b]
            )
            events[pid] = np.unique(code[a:b][sel] * VALUE_SPAN + value[a:b][sel])
    return [events[p] for p in cand["patient_id"]]


def _binary(sets: list, vocab: dict):
    """Writes event sets as a sparse 0/1 matrix."""
    rows = np.repeat(np.arange(len(sets)), [s.size for s in sets])
    cols = np.array([vocab[x] for s in sets for x in s], dtype=np.int64)
    return sparse.csr_matrix(
        (np.ones(cols.size, dtype=np.float32), (rows, cols)),
        shape=(len(sets), len(vocab)),
    )


def _nearest_event_distance(cands: list, release: list) -> np.ndarray:
    """Gets the smallest Jaccard distance of each candidate set to the release sets."""
    vocab = {x: i for i, x in enumerate(np.unique(np.concatenate(cands + release)))}
    a, b = _binary(cands, vocab), _binary(release, vocab)
    sa, sb = np.asarray(a.sum(1)).ravel(), np.asarray(b.sum(1)).ravel()
    out = np.empty(len(cands))
    for c0 in range(0, len(cands), 500):
        inter = (a[c0 : c0 + 500] @ b.T).toarray()
        union = sa[c0 : c0 + 500, None] + sb[None, :] - inter
        out[c0 : c0 + 500] = (1 - inter / union).min(1)
    return out


def run_distance_attack():
    """Scores each candidate by its distance to the released generated windows, for both day rules."""
    cand_all = pd.read_pickle(
        os.path.join(out_dir("memorization/membership"), "candidates.pkl")
    )
    rng = np.random.default_rng(DISTANCE_SEED)
    for rule in ("first", "random"):
        folder = _rule_dir(rule)
        ev = _candidate_events(cand_all, rule)
        with open(os.path.join(folder, "query_sequences.pkl"), "rb") as f:
            rows = pickle.load(f)
        release = [
            np.unique(
                r["generated"][1].astype(np.int64) * VALUE_SPAN + r["generated"][2]
            )
            for r in rows
            if r["generated"] is not None
        ]
        release = [s for s in release if s.size]
        cand = cand_all[["patient_id", "label", "split", "year", "comparison"]].copy()
        cand["n_events"] = [s.size for s in ev]
        keep = cand["n_events"].to_numpy() > 0
        d = np.full(len(cand), np.nan)
        d[keep] = _nearest_event_distance([s for s, k in zip(ev, keep) if k], release)
        cand["distance"] = d
        cand["score"] = -cand["distance"]
        res = _evaluate(cand[keep], "score", rng)
        cand.to_pickle(os.path.join(folder, "distance_scores.pkl"))
        with open(os.path.join(folder, "distance_results.json"), "w") as f:
            json.dump(res, f, indent=1)
        print(f"distance attack ({rule} day): AUROC {res['auroc_eval_original']:.3f}")


def _bundle_index(split: str) -> dict:
    """Maps each patient of one split to its saved timeline tensor."""
    m = pd.read_pickle(os.path.join(TENSORS, split, "timeline_metadata.pkl"))
    bdir = os.path.join(TENSORS, split, "timeline_bundles")
    return {
        pid: os.path.join(bdir, f) for pid, f in zip(m["patient_ID"], m["file_path"])
    }


def _head_inputs(path: str, n_dem: int, max_len: int) -> list:
    """Gets the input rows and scored positions of the head of one record, per ordering."""
    with open(path, "rb") as f:
        tensor, _, shuffles, _, catalog_indexes = pickle.load(f)
    n = len(catalog_indexes)
    x = tensor[:n, :-1]
    labels = tensor[:n, -1].numpy().astype(np.int64)
    length = min(n, max_len)
    out = []
    for o in range(N_ORDERINGS):
        perm = np.asarray(shuffles[o])
        rows = perm[perm < n][:length]
        lab = labels[rows]
        pos = np.flatnonzero((lab >= 0) & (np.arange(length) >= n_dem))
        out.append((x[rows], pos, torch.as_tensor(lab[pos])))
    return out


def run_loss_attack():
    """Scores each candidate by the model's loss on the head of its record."""
    folder = _rule_dir("first")
    cand = pd.read_pickle(
        os.path.join(out_dir("memorization/membership"), "candidates.pkl")
    )
    bundles = {1: _bundle_index("train"), 0: _bundle_index("validation")}
    model = build_watcher(BLUEPRINT, train=True)
    model.eval()
    model = model.to(DEVICE)
    n_dem, max_len = model.n_demographic_rows, model.max_sequence_length
    pad_row = model.padding_row.to(DEVICE)
    n = len(cand)
    jobs = []
    for j, (_, c) in enumerate(cand.iterrows()):
        path = bundles[c["label"]].get(c["patient_id"])
        if path is None:
            continue
        p = _head_inputs(path, n_dem, max_len)
        if p[0][1].size:
            jobs.append((j, p))
    flat = [(j, o, *r) for j, p in jobs for o, r in enumerate(p)]
    flat.sort(key=lambda r: r[2].shape[0])
    sums = np.zeros((n, N_ORDERINGS))
    counts = np.zeros((n, N_ORDERINGS))
    with torch.no_grad():
        for b0 in range(0, len(flat), BATCH):
            chunk = flat[b0 : b0 + BATCH]
            length = max(r[2].shape[0] for r in chunk)
            xb = pad_row.repeat(len(chunk), length, 1).clone()
            for k, r in enumerate(chunk):
                xb[k, : r[2].shape[0]] = r[2].to(DEVICE)
            logp = F.log_softmax(model(xb).float(), dim=-1)
            for k, (j, o, x, pos, lab) in enumerate(chunk):
                tok = logp[k, torch.as_tensor(pos - 1, device=DEVICE), lab.to(DEVICE)]
                sums[j, o], counts[j, o] = -tok.sum().item(), pos.size
    losses = np.full(n, np.nan)
    for j, _ in jobs:
        losses[j] = (sums[j] / counts[j]).mean()
    cand["loss"] = losses
    cand["score"] = -cand["loss"]
    res = _evaluate(
        cand[cand["loss"].notna()], "score", np.random.default_rng(LOSS_SEED)
    )
    cand.to_pickle(os.path.join(folder, "loss_scores.pkl"))
    with open(os.path.join(folder, "loss_results.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(f"loss attack: AUROC {res['auroc_eval_original']:.3f}")


def _paired_points(ax, x, rows, ylabel):
    """Draws generated and real estimates with 95% CIs at each position."""
    for offset, arm, colour, label in (
        (-0.12, "generated", GENERATED, "Generated"),
        (0.12, "real", REAL, "Real (same prompts)"),
    ):
        est = 100 * rows[arm].to_numpy()
        low = 100 * rows[f"{arm}_low"].to_numpy()
        high = 100 * rows[f"{arm}_high"].to_numpy()
        ax.errorbar(
            x + offset,
            est,
            yerr=[est - low, high - est],
            fmt="o",
            ms=2.6,
            color=colour,
            elinewidth=0.7,
            capsize=0,
            label=label,
            zorder=3,
        )
    ax.set_ylabel(ylabel)


def _panel_nearest(ax):
    """Draws the nearest training window of generated and real windows."""
    s = pd.read_csv(os.path.join(_rule_dir("first"), "nearest_summary.csv")).set_index(
        "measure"
    )
    measures = [
        ("exact_match", "Identical\ncode set"),
        ("within_0.05", "Distance\n≤ 0.05"),
        ("within_0.10", "Distance\n≤ 0.10"),
    ]
    rows = s.loc[[m for m, _ in measures]]
    x = np.arange(len(measures))
    _paired_points(ax, x, rows, "Windows (%)")
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in measures], fontsize=5)
    ax.set_xlim(-0.5, len(measures) - 0.5)
    ax.set_ylim(0, 30)
    ax.legend(frameon=False, fontsize=5, loc="upper left", handletextpad=0.2)
    panel_title(ax, "a", "Nearest training window")


def _panel_runs(ax):
    """Draws the windows sharing contiguous runs of events with training records."""
    s = pd.read_csv(os.path.join(_rule_dir("first"), "runs_summary.csv"))
    x = np.arange(len(KS))
    for measure, marker, fill, shift in (
        ("hit", "o", True, 0.0),
        ("both_multi", "s", False, 0.3),
    ):
        rows = s[s["measure"] == measure].set_index("k").loc[list(KS)]
        for offset, arm, colour in (
            (-0.07, "generated", GENERATED),
            (0.07, "real", REAL),
        ):
            est = 100 * rows[arm].to_numpy()
            low = 100 * rows[f"{arm}_low"].to_numpy()
            high = 100 * rows[f"{arm}_high"].to_numpy()
            ax.errorbar(
                x + shift + offset - 0.15,
                est,
                yerr=[est - low, high - est],
                fmt=marker,
                ms=2.4,
                color=colour,
                markerfacecolor=colour if fill else "white",
                markeredgewidth=0.6,
                elinewidth=0.7,
                capsize=0,
                zorder=3,
            )
    ax.set_yscale("log")
    ax.set_ylim(0.08, 100)
    ax.set_yticks([0.1, 1, 10, 50])
    ax.set_yticklabels(["0.1", "1", "10", "50"])
    ax.set_xticks(x)
    ax.set_xticklabels([str(k) for k in KS])
    ax.set_xlabel("Length of the shared run (events)")
    ax.set_ylabel("Windows with a shared run (%)")
    ax.set_xlim(-0.5, len(KS) - 0.5)
    handles = [
        plt.Line2D(
            [], [], marker="o", ls="", ms=2.4, color=GENERATED, label="Generated, any"
        ),
        plt.Line2D(
            [],
            [],
            marker="o",
            ls="",
            ms=2.4,
            color=REAL,
            label="Real (same prompts), any",
        ),
        plt.Line2D(
            [],
            [],
            marker="s",
            ls="",
            ms=2.4,
            color=GENERATED,
            markerfacecolor="white",
            markeredgewidth=0.6,
            label="Generated, spanning ≥2 time points in both records",
        ),
        plt.Line2D(
            [],
            [],
            marker="s",
            ls="",
            ms=2.4,
            color=REAL,
            markerfacecolor="white",
            markeredgewidth=0.6,
            label="Real (same prompts), spanning ≥2 time points in both records",
        ),
    ]
    ax.legend(
        handles=handles,
        frameon=False,
        fontsize=5,
        loc="lower left",
        handletextpad=0.2,
        borderaxespad=0.2,
    )
    panel_title(ax, "b", "Contiguous runs of events")


def _roc(pos, neg):
    """Gets the ROC points over the distinct thresholds."""
    thresholds = np.unique(np.concatenate([pos, neg]))[::-1]
    tpr = np.array([0.0] + [(pos >= t).mean() for t in thresholds])
    fpr = np.array([0.0] + [(neg >= t).mean() for t in thresholds])
    return fpr, tpr


def _panel_roc(ax, name: str, letter: str, title: str):
    """Draws the ROC curve of one attack on the evaluation patients."""
    folder = _rule_dir("first")
    scores = pd.read_pickle(os.path.join(folder, f"{name}_scores.pkl"))
    with open(os.path.join(folder, f"{name}_results.json")) as f:
        r = json.load(f)
    ax.plot([0, 1], [0, 1], color="0.6", lw=0.6, ls=(0, (3, 2)), zorder=1)
    ev = scores[(scores["split"] == "eval") & scores["score"].notna()]
    fpr, tpr = _roc(
        ev.loc[ev["label"] == 1, "score"].to_numpy(),
        ev.loc[ev["label"] == 0, "score"].to_numpy(),
    )
    lo, hi = r["auroc_eval_original_ci"]
    ax.plot(
        fpr,
        tpr,
        color=MAIN,
        lw=0.9,
        zorder=3,
        label=f"Training vs validation patients\nAUROC {r['auroc_eval_original']:.3f} ({lo:.3f}–{hi:.3f})",
    )
    for key, marker in (("fpr5", "o"), ("fpr1", "s")):
        if np.isfinite(r[key]["threshold"]):
            ax.plot(
                r[key]["fpr"],
                r[key]["tpr"],
                marker,
                ms=2.6,
                color=MAIN,
                markerfacecolor="white",
                markeredgewidth=0.7,
                zorder=4,
            )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xlabel("False-positive rate")
    ax.set_ylabel("True-positive rate")
    ax.legend(
        frameon=False, fontsize=5, loc="lower right", handlelength=1.8, labelspacing=0.6
    )
    panel_title(ax, letter, title)


def run():
    """Computes the intermediate results."""
    run_reference_windows()
    run_sequences()
    for rule in ("first", "random"):
        run_queries(rule)
        run_query_sequences(rule)
        run_nearest(rule)
        run_nearest_summary(rule)
        run_ngram(rule)
        run_ngram_summary(rule)
        run_deciles(rule)
    run_membership()
    run_distance_attack()
    run_loss_attack()
