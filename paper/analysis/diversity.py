"""Within-prompt diversity of generated 7-day windows against their distance to the real window"""

import os
import pickle
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from watcher.general_params import watcher_config as config
from . import memorization as mem
from ..paths import out_dir

MAX_WORKERS = 8
SEED = 20261201
N_RESAMPLING = 2000


def _jaccard(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Gets the Jaccard distances between the rows of two 0/1 matrices."""
    inter = a @ b.T
    union = a.sum(1)[:, None] + b.sum(1)[None, :] - inter
    return np.where(union > 0, 1 - inter / np.maximum(union, 1), 0.0)


def _diversity_of_query(q: dict):
    """Gets the mean distance between generated windows and to the real window of one prompt."""
    pdir = os.path.join(mem.MC, q["shard"], q["patient"], q["admission"])
    sim = pd.read_pickle(os.path.join(pdir, f"day{q['day_index']}.pkl"))
    t0, t1 = q["eval_time"], q["eval_time"] + mem.HORIZON
    n_draws = sim[config.COL_PID].nunique()
    sim = sim.loc[(sim[config.COL_AGE] > t0) & (sim[config.COL_AGE] <= t1)]
    labels = sim[config.COL_CODE].astype(str).map(mem.CODE_OF)
    keep = labels.notna()
    labels = labels[keep].astype(np.int64)
    ok = (labels >= mem.CODE_MIN) & (labels <= mem.CODE_MAX)
    pairs = pd.DataFrame(
        {"draw": sim.loc[keep, config.COL_PID][ok].to_numpy(), "code": labels[ok]}
    ).drop_duplicates()
    sets = [g["code"].to_numpy() - mem.CODE_MIN for _, g in pairs.groupby("draw")]
    real = q["real"]
    row = {
        "patient": q["patient"],
        "n_draws": n_draws,
        "n_generated_nonempty": len(sets),
        "n_codes_real": len(real),
        "n_codes_generated_mean": np.mean([len(s) for s in sets]) if sets else 0.0,
        "within_generated": np.nan,
        "generated_to_real": np.nan,
    }
    if len(sets) >= 2:
        vocab = np.unique(np.concatenate(sets + [real]))
        index = {c: i for i, c in enumerate(vocab)}
        m = np.zeros((len(sets), vocab.size))
        for i, s in enumerate(sets):
            m[i, [index[c] for c in s]] = 1
        d = _jaccard(m, m)
        row["within_generated"] = d[np.triu_indices(len(sets), k=1)].mean()
        if len(real):
            r = np.zeros((1, vocab.size))
            r[0, [index[c] for c in real]] = 1
            row["generated_to_real"] = _jaccard(m, r).mean()
    return row


def run_diversity():
    """Computes within-prompt diversity for every first-day memorisation query."""
    with open(
        os.path.join(out_dir("memorization/first_day"), "queries.pkl"), "rb"
    ) as f:
        queries = pickle.load(f)
    with ProcessPoolExecutor(
        max_workers=MAX_WORKERS, initializer=mem._init_catalog
    ) as executor:
        rows = list(executor.map(_diversity_of_query, queries, chunksize=16))
    table = pd.DataFrame(rows)
    table.to_csv(
        os.path.join(out_dir("memorization/diversity"), "per_prompt.csv"), index=False
    )
    print(f"diversity: {len(table):,} prompts")


def run_summary():
    """Compares within-generated and generated-to-real distances, with patient bootstrap intervals."""
    folder = out_dir("memorization/diversity")
    table = pd.read_csv(os.path.join(folder, "per_prompt.csv"))
    both = table.dropna(subset=["within_generated", "generated_to_real"])
    w = both["within_generated"].to_numpy()
    g = both["generated_to_real"].to_numpy()
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, len(both), size=(N_RESAMPLING, len(both)))
    rows = []
    for name, v in (
        ("within_generated", w),
        ("generated_to_real", g),
        ("difference", w - g),
    ):
        boot = v[draws].mean(1)
        rows.append(
            {
                "measure": name,
                "mean": v.mean(),
                "low": np.percentile(boot, 2.5),
                "high": np.percentile(boot, 97.5),
                "median": np.median(v),
                "q1": np.percentile(v, 25),
                "q3": np.percentile(v, 75),
            }
        )
    rows.append(
        {
            "measure": "share_within_below_real",
            "mean": (w < g).mean(),
            "low": np.percentile((w < g)[draws].mean(1), 2.5),
            "high": np.percentile((w < g)[draws].mean(1), 97.5),
        }
    )
    summary = pd.DataFrame(rows)
    summary["n_prompts"] = len(both)
    summary["n_prompts_all"] = len(table)
    summary.to_csv(os.path.join(folder, "summary.csv"), index=False)
    print(summary.round(4).to_string())


def run():
    """Computes the intermediate results."""
    run_diversity()
    run_summary()
