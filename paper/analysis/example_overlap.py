"""Overlap of the three published example timelines with the training records"""

import os
import glob
import pickle
from datetime import timedelta
import numpy as np
import pandas as pd
from scipy import sparse
from watcher.general_params import watcher_config as config
from . import memorization as mem
from ..paths import example_dir, out_dir

CASES = (
    ("case_of_covid19.csv", "WATCHER_EXAMPLE_COVID19", "admission0", 0, 212),
    ("case_of_rbc_transfusion.csv", "WATCHER_EXAMPLE_RBC_TRANSFUSION", "admission0", 0, 226),
    ("case_of_respiratory_failure.csv", "WATCHER_EXAMPLE_RESPIRATORY_FAILURE", "admission0", 0, 63),
)


def _trajectory(directory: str, admission: str, day: int, draw: int):
    """Reads the published generated timeline and its evaluation time."""
    pdir = os.path.join(directory, admission)
    with open(os.path.join(pdir, "admission_info.pkl"), "rb") as f:
        info = pickle.load(f)
    t0 = info[0].floor("D") + timedelta(days=day, hours=12)
    sim = pd.read_pickle(os.path.join(pdir, f"day{day}.pkl"))
    return sim.loc[sim[config.COL_PID] == f"simulation{draw}"], t0


def _events(sim: pd.DataFrame, t0, t1) -> tuple:
    """Gets the canonical events of a generated timeline in (t0, t1]."""
    sim = sim.loc[(sim[config.COL_AGE] > t0) & (sim[config.COL_AGE] <= t1)]
    labels = sim[config.COL_CODE].astype(str).map(mem.MAPS["code_of"])
    keep = labels.notna() & labels.between(mem.CODE_MIN, mem.CODE_MAX)
    sim, labels = sim.loc[keep], labels[keep].astype(np.int64)
    results = sim[config.COL_RESULT].fillna("").astype(str).str.strip().to_numpy()
    values = [
        0 if text == "" else mem.MAPS["printed"].get((label, text), mem.VALUE_UNMAPPED)
        for label, text in zip(labels, results)
    ]
    df = pd.DataFrame(
        {
            "age_minutes": (
                sim[config.COL_AGE].to_numpy() // np.timedelta64(1, "m")
            ).astype(np.int64),
            "code": labels.to_numpy() - mem.CODE_MIN,
            "value": np.asarray(values, dtype=np.int64),
        }
    ).sort_values(["age_minutes", "code", "value"], kind="stable")
    return (
        df["age_minutes"].to_numpy(np.int64),
        df["code"].to_numpy(np.uint16),
        df["value"].to_numpy(np.uint16),
    )


def _nearest(sets: list) -> np.ndarray:
    """Finds the smallest Jaccard distance of each code set to every training window."""
    q = np.zeros((mem.N_CODES, len(sets)))
    for j, s in enumerate(sets):
        q[s, j] = 1
    q_size = q.sum(0)
    best = np.full(len(sets), 2.0)
    for path in sorted(
        glob.glob(
            os.path.join(
                out_dir("memorization/reference_windows/train"), "labelled_*.npz"
            )
        )
    ):
        z = np.load(path)
        r = sparse.csr_matrix(
            (np.ones(z["indices"].size), z["indices"], z["indptr"]),
            shape=(z["indptr"].size - 1, mem.N_CODES),
        )
        inter = r @ q
        union = np.diff(z["indptr"])[:, None] + q_size[None, :] - inter
        dist = np.where(union > 0, 1 - inter / np.maximum(union, 1), 0.0)
        best = np.minimum(best, dist.min(0))
    return best


def _runs(seqs: list) -> pd.DataFrame:
    """Flags the k-event runs of each sequence that occur in a training patient's record."""
    train = mem._load_training()
    q_len = np.array([s[1].size for s in seqs])
    q_off = np.concatenate([[0], np.cumsum(q_len)]).astype(np.int64)
    q_code = np.concatenate([s[1] for s in seqs]).astype(np.uint16)
    q_value = np.concatenate([s[2] for s in seqs]).astype(np.uint16)
    q_minutes = np.concatenate([s[0] for s in seqs]).astype(np.int64)
    q_end = np.repeat(q_off[1:], q_len)
    q_seq = np.repeat(np.arange(len(seqs)), q_len)
    t_mix = mem._mix(mem._payload_key(train["code"], train["value"]))
    q_mix = mem._mix(mem._payload_key(q_code, q_value))
    table = pd.DataFrame({"n_events": q_len})
    for k in mem.KS:
        t_starts, t_hash = mem._gram_hashes(t_mix, train["end"], k)
        t_hash |= train["late"][t_starts + k - 1].astype(np.uint64)
        order = np.argsort(t_hash, kind="quicksort")
        t_hash, t_pos = t_hash[order], t_starts[order]
        del order, t_starts
        starts = np.flatnonzero(np.concatenate([[True], t_hash[1:] != t_hash[:-1]]))
        seg_hash = t_hash[starts]
        multi = (train["minutes"][t_pos] != train["minutes"][t_pos + k - 1]).astype(
            np.uint8
        )
        seg_multi = np.maximum.reduceat(multi, starts)
        del t_hash, t_pos, multi
        q_starts, q_hash = mem._gram_hashes(q_mix, q_end, k)
        i = np.searchsorted(seg_hash, q_hash)
        i_ok = i < seg_hash.size
        hit = np.zeros(q_hash.size, dtype=bool)
        hit[i_ok] = seg_hash[i[i_ok]] == q_hash[i_ok]
        s0 = np.where(hit, i, -1)
        seq_of = q_seq[q_starts]
        q_multi = q_minutes[q_starts] != q_minutes[q_starts + k - 1]
        t_multi = np.where(hit, seg_multi[s0] > 0, False)
        table[f"k{k}_runs"] = np.bincount(seq_of, minlength=len(seqs))
        table[f"k{k}_hit"] = np.bincount(seq_of[hit], minlength=len(seqs))
        table[f"k{k}_both_multi"] = np.bincount(
            seq_of[hit & q_multi & t_multi], minlength=len(seqs)
        )
        print(f"runs k={k}")
    return table


def run():
    """Computes the intermediate results."""
    cases = [
        (name, example_dir(variable), admission, day, draw)
        for name, variable, admission, day, draw in CASES
    ]
    mem._init_catalog()
    mem._init_maps()
    rows, seqs = [], []
    for name, directory, admission, day, draw in cases:
        sim, t0 = _trajectory(directory, admission, day, draw)
        window = mem._code_labels(sim, t0, t0 + mem.HORIZON)
        rows.append(
            {
                "csv": name,
                "n_rows": len(sim),
                "span_days": (sim[config.COL_AGE].max() - t0) / pd.Timedelta(days=1),
                "n_codes_7d": len(window),
                "codes_7d": window,
            }
        )
        seqs.append(_events(sim, t0, t0 + mem.HORIZON))
        seqs.append(_events(sim, t0, sim[config.COL_AGE].max()))
    table = pd.DataFrame(rows)
    table["nearest_7d"] = _nearest(list(table["codes_7d"]))
    ref = pd.read_pickle(os.path.join(out_dir("memorization/first_day"), "nearest.pkl"))
    ref = ref.loc[ref["n_codes"] > 0]
    for arm in ("generated", "real"):
        d = ref.loc[ref["kind"] == arm, "distance"].to_numpy()
        table[f"share_memorization_{arm}_at_or_below"] = [
            (d <= x).mean() for x in table["nearest_7d"]
        ]
    runs = _runs(seqs)
    runs.insert(0, "window", ["7d", "published"] * len(CASES))
    runs.insert(0, "csv", [c[0] for c in CASES for _ in range(2)])
    folder = out_dir("memorization/examples")
    table.drop(columns="codes_7d").to_csv(
        os.path.join(folder, "nearest.csv"), index=False
    )
    runs.to_csv(os.path.join(folder, "runs.csv"), index=False)
    print(table.drop(columns="codes_7d").round(4).to_string())
    print(runs.to_string())
