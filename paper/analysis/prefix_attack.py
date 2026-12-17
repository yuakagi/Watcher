"""Prefix-prompting membership inference: generations from each candidate's own record"""

import os
import re
import glob
import json
import zlib
import pickle
import subprocess
from concurrent.futures import ProcessPoolExecutor
from datetime import timedelta
import numpy as np
import pandas as pd
import torch
from watcher.general_params import watcher_config as config
from watcher.models import WatcherOrchestrator
from watcher.utils import get_matrix_cols
from . import memorization as mem
from ..paths import out_dir

BLUEPRINT = mem.BLUEPRINT
K = 256
RUN = "memorization/prefix_attack"
WORKERS = 4
SCORE_SEED = 20261202
HORIZON = timedelta(days=7)
MC_SETTINGS = {"max_batch_size": 512, "stride": 128, "max_length": 7000}
SUBSETS = tuple(2**i for i in range(K.bit_length()) if 2**i <= K)
SCORES = (
    ("min_event_distance", -1.0),
    ("mean_event_distance", -1.0),
    ("min_code_distance", -1.0),
    ("max_run", 1.0),
)


def _folder() -> str:
    """Returns the output folder."""
    return out_dir(RUN)


def _candidates() -> pd.DataFrame:
    """Reads the membership candidates of Supplementary Fig. 25."""
    cand = pd.read_pickle(
        os.path.join(mem.out_dir("memorization/membership"), "candidates.pkl")
    )
    return cand.reset_index(drop=True)


def _rows_of_file(args):
    """Gets the rows of the wanted patients from one labelled file."""
    path, wanted = args
    table = pd.read_pickle(path)
    table = table.loc[table[config.COL_PID].isin(wanted)]
    return {pid: g for pid, g in table.groupby(config.COL_PID, sort=False)}


def _records(cand: pd.DataFrame) -> dict:
    """Gets and caches the labelled rows of every candidate."""
    path = os.path.join(_folder(), "records.pkl")
    if os.path.exists(path):
        return pd.read_pickle(path)
    wanted = set(cand["patient_id"])
    paths = sorted(glob.glob(os.path.join(mem.LABELLED_DIR, "labelled_train_*.pkl")))
    paths += sorted(
        glob.glob(os.path.join(mem.LABELLED_DIR, "labelled_validation_*.pkl"))
    )
    records = {}
    with ProcessPoolExecutor(max_workers=WORKERS) as executor:
        for part in executor.map(_rows_of_file, [(p, wanted) for p in paths]):
            records.update(part)
    with open(path, "wb") as f:
        pickle.dump(records, f, protocol=4)
    print(f"records: {len(records):,} of {len(wanted):,} candidates")
    return records


def _prompt(table: pd.DataFrame, eval_time):
    """Cuts the record available at the evaluation time, as the Monte Carlo prompts were cut."""
    stamps = table[[config.COL_TIMESTAMP, config.COL_TIMEDELTA]].dropna()
    offset = stamps[config.COL_TIMESTAMP].iloc[0] - stamps[config.COL_TIMEDELTA].iloc[0]
    eval_age = eval_time - offset
    end_age = min(eval_time + HORIZON, mem.PERIOD_END) - offset
    mask = (table[config.COL_TIMEDELTA] <= eval_age) & (
        table[config.COL_TIME_AVAILABLE] <= eval_age
    )
    matrix = table.loc[mask, get_matrix_cols(table)].to_numpy(dtype=np.float64)
    return matrix, eval_age, end_age


def _tasks(prompts: list):
    """Yields the generation tasks, making the tensors in the task process."""
    for matrix, eval_age, target in prompts:
        matrix = torch.tensor(matrix)
        yield (
            matrix[:, :-1].unsqueeze(0).float(),
            matrix[:, -1].tolist(),
            K,
            eval_age,
            HORIZON,
            target,
        )


def _gpu_ids() -> list:
    """Gets the UUIDs of the GPUs named in CUDA_VISIBLE_DEVICES."""
    text = subprocess.check_output(["nvidia-smi", "-L"]).decode("utf-8")
    uuids = dict(re.findall(r"GPU (\d+): .*?\(UUID: (GPU-[-0-9a-z]+)\)", text))
    wanted = os.environ.get("CUDA_VISIBLE_DEVICES", "2,3").split(",")
    return [uuids[i] for i in wanted]


def run_generation():
    """Generates K seven-day trajectories from each candidate's prompt."""
    cand = _candidates()
    records = _records(cand)
    gen_dir = os.path.join(_folder(), "generated")
    os.makedirs(gen_dir, exist_ok=True)
    windows = {}
    tasks = []
    for _, c in cand.iterrows():
        table = records.get(c["patient_id"])
        if table is None:
            continue
        matrix, eval_age, end_age = _prompt(table, c["eval_time_first"])
        windows[c["patient_id"]] = (eval_age, end_age, matrix.shape[0])
        target = os.path.join(gen_dir, f"{c['patient_id']}.pkl")
        if not os.path.exists(target):
            tasks.append((matrix, eval_age, target))
    with open(os.path.join(_folder(), "windows.pkl"), "wb") as f:
        pickle.dump(windows, f, protocol=4)
    print(f"prompts: {len(windows):,}, to generate: {len(tasks):,}, K = {K}")
    if not tasks:
        return
    orch = WatcherOrchestrator(
        task_generator=_tasks(tasks),
        log_dir=os.path.join(_folder(), "logs"),
        blueprint=BLUEPRINT,
        gpu_ids=_gpu_ids(),
        stop_vocab=None,
        return_generated_parts_only=True,
        return_unfinished=False,
        temperature=1.0,
        compile_model=False,
        **MC_SETTINGS,
    )
    orch.start()
    n = 0
    for df, target in orch:
        df[config.COL_AGE] = pd.to_timedelta(df[config.COL_AGE], errors="coerce")
        df.reset_index(drop=True).to_pickle(target)
        n += 1
    print(f"generated {n:,} prompts")


def _real_events(cand: pd.DataFrame) -> dict:
    """Gets the ordered real events of each candidate's 7-day window, rows of 2011-2022 only."""
    t0 = {
        pid: int((t - mem.EPOCH) / pd.Timedelta(minutes=1))
        for pid, t in zip(cand["patient_id"], cand["eval_time_first"])
    }
    out = {}
    paths = sorted(glob.glob(os.path.join(mem._sequence_dir(), "labelled_*.npz")))
    for path in paths:
        z = np.load(path)
        pids, offsets = z["patient_id"], z["offsets"]
        minutes, late = z["minutes"], z["late"]
        code, value = z["code"].astype(np.int64), z["value"].astype(np.int64)
        for i, pid in enumerate(pids):
            if pid not in t0 or pid in out:
                continue
            a, b = offsets[i], offsets[i + 1]
            sel = (
                (minutes[a:b] > t0[pid])
                & (minutes[a:b] <= t0[pid] + mem.HORIZON_MIN)
                & ~late[a:b]
            )
            out[pid] = code[a:b][sel] * mem.VALUE_SPAN + value[a:b][sel]
    return out


def _generated_events(df: pd.DataFrame, eval_age, end_age) -> list:
    """Gets the ordered events of each generated trajectory within the window."""
    df = df.loc[(df[config.COL_AGE] > eval_age) & (df[config.COL_AGE] <= end_age)]
    labels = df[config.COL_CODE].astype(str).map(mem.MAPS["code_of"])
    keep = labels.notna() & labels.between(mem.CODE_MIN, mem.CODE_MAX)
    df, labels = df.loc[keep], labels[keep].astype(np.int64)
    results = df[config.COL_RESULT].fillna("").astype(str).str.strip().to_numpy()
    values = np.array(
        [
            (
                0
                if text == ""
                else mem.MAPS["printed"].get((lab, text), mem.VALUE_UNMAPPED)
            )
            for lab, text in zip(labels, results)
        ],
        dtype=np.int64,
    )
    frame = pd.DataFrame(
        {
            "id": df[config.COL_PID].to_numpy(),
            "minutes": (df[config.COL_AGE].to_numpy() // np.timedelta64(1, "m")).astype(
                np.int64
            ),
            "event": (labels.to_numpy() - mem.CODE_MIN) * mem.VALUE_SPAN + values,
        }
    ).sort_values(["id", "minutes", "event"], kind="stable")
    return [g["event"].to_numpy() for _, g in frame.groupby("id", sort=True)]


def _jaccard(a: np.ndarray, b: np.ndarray) -> float:
    """Gets the Jaccard distance of two sets."""
    a, b = np.unique(a), np.unique(b)
    union = np.union1d(a, b).size
    return 1.0 - np.intersect1d(a, b).size / union if union else np.nan


def _longest_run(a: np.ndarray, b: np.ndarray) -> int:
    """Gets the length of the longest run of consecutive events shared by two sequences."""
    if a.size == 0 or b.size == 0:
        return 0
    prev = np.zeros(b.size + 1, dtype=np.int32)
    best = 0
    for x in a:
        cur = np.zeros(b.size + 1, dtype=np.int32)
        hit = np.flatnonzero(b == x)
        cur[hit + 1] = prev[hit] + 1
        if hit.size:
            best = max(best, int(cur.max()))
        prev = cur
    return best


def _score_patient(args):
    """Scores one candidate by the closeness of its generations to its own continuation."""
    pid, real, path, eval_age, end_age = args
    if not os.path.exists(path):
        return None
    gens = _generated_events(pd.read_pickle(path), eval_age, end_age)
    if real.size == 0:
        return None
    gens = gens + [np.zeros(0, np.int64)] * (K - len(gens))
    rng = np.random.default_rng(SCORE_SEED + zlib.crc32(str(pid).encode()))
    gens = [gens[i] for i in rng.permutation(K)]
    ev = np.array([_jaccard(real, g) if g.size else 1.0 for g in gens])
    co = np.array(
        [
            _jaccard(real // mem.VALUE_SPAN, g // mem.VALUE_SPAN) if g.size else 1.0
            for g in gens
        ]
    )
    runs = np.array([_longest_run(real, g) for g in gens])
    return {
        "patient_id": pid,
        "n_real_events": int(real.size),
        "n_generated_events": float(np.mean([g.size for g in gens])),
        "min_event_distance": float(ev.min()),
        "mean_event_distance": float(ev.mean()),
        "min_code_distance": float(co.min()),
        "max_run": int(runs.max()),
        **{f"min_event_distance_k{k}": float(ev[:k].min()) for k in SUBSETS},
    }


def _init_maps():
    """Loads the value maps of the memorisation analysis in a worker."""
    mem._init_maps()


def _exact_reproduction(scores: pd.DataFrame, rng) -> dict:
    """Gets the share of patients with a generation reproducing every event of the window."""
    out = {}
    for split in ("eval", "all"):
        df = scores if split == "all" else scores[scores["split"] == split]
        exact = {
            label: (df.loc[df["label"] == label, "min_event_distance"] == 0).to_numpy()
            for label in (1, 0)
        }
        diff = [
            exact[1][rng.integers(0, exact[1].size, exact[1].size)].mean()
            - exact[0][rng.integers(0, exact[0].size, exact[0].size)].mean()
            for _ in range(mem.N_RESAMPLING)
        ]
        out[split] = {
            "train": [int(exact[1].sum()), int(exact[1].size)],
            "validation": [int(exact[0].sum()), int(exact[0].size)],
            "difference": float(exact[1].mean() - exact[0].mean()),
            "difference_ci": [
                float(np.percentile(diff, 2.5)),
                float(np.percentile(diff, 97.5)),
            ],
        }
        print(f"exact reproduction ({split}): {out[split]}")
    return out


def run_scores():
    """Scores every candidate and evaluates training against validation patients."""
    cand = _candidates()
    mem._init_maps()
    real = _real_events(cand)
    with open(os.path.join(_folder(), "windows.pkl"), "rb") as f:
        windows = pickle.load(f)
    gen_dir = os.path.join(_folder(), "generated")
    jobs = [
        (pid, real[pid], os.path.join(gen_dir, f"{pid}.pkl"), *windows[pid][:2])
        for pid in cand["patient_id"]
        if pid in real and pid in windows
    ]
    with ProcessPoolExecutor(max_workers=WORKERS, initializer=_init_maps) as executor:
        rows = [r for r in executor.map(_score_patient, jobs, chunksize=8) if r]
    scores = cand[["patient_id", "label", "split", "year", "comparison"]].merge(
        pd.DataFrame(rows), on="patient_id"
    )
    scores.to_pickle(os.path.join(_folder(), "scores.pkl"))
    print(scores.groupby("label")[[s for s, _ in SCORES]].median().round(4))
    rng = np.random.default_rng(SCORE_SEED)
    results = {}
    for name, sign in SCORES:
        scores["score"] = sign * scores[name]
        results[name] = mem._evaluate(scores, "score", rng)
        res = results[name]
        print(
            f"{name}: AUROC {res['auroc_eval_original']:.3f} "
            f"{res['auroc_eval_original_ci']}, TPR@5% {res['fpr5']['tpr']:.3f}, "
            f"TPR@1% {res['fpr1']['tpr']:.3f}"
        )
    for k in SUBSETS:
        scores["score"] = -scores[f"min_event_distance_k{k}"]
        res = mem._evaluate(scores, "score", rng)
        results[f"min_event_distance_k{k}"] = res
        print(f"k = {k}: AUROC {res['auroc_eval_original']:.3f}")
    results["exact_reproduction"] = _exact_reproduction(scores, rng)
    with open(os.path.join(_folder(), "results.json"), "w") as f:
        json.dump(results, f, indent=1)


def run():
    """Computes the intermediate results."""
    run_generation()
    run_scores()
