"""Per-code Brier scores of the simulation, carry-forward and the population rate"""

import os
import glob
import pickle
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import timedelta
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
from watcher.general_params import watcher_config as config
from watcher.utils.paletes import CUSTOM_PALETTES
from .major_codes import major_codes
from ..paths import DATASET, MAX_WORKERS, MC, out_dir

LABELLED_DIR = os.path.join(DATASET, "timeline_tables/labelled")
TIME_OF_EVAL_HOURS = 12
HORIZONS = (1, 2, 3, 4, 5, 6, 7)
MAX_HORIZON = max(HORIZONS)
CATEGORIES = ("diagnosis", "medication", "laboratory")
GROUPS = ("all",) + CATEGORIES
N_BOOT = 1000
BRIER_SEED = 20261020
EXCLUDED_TYPES = (
    config.RECORD_TYPE_NUMBERS[config.DMG],
    config.RECORD_TYPE_NUMBERS[config.EOT],
)
T_LAB = config.RECORD_TYPE_NUMBERS[config.LAB_R]
CARRY = CUSTOM_PALETTES["ext_orange"][3]
PANEL_GROUPS = [
    ("diagnosis", "Diagnosis", CUSTOM_PALETTES["ac_yellow"][4]),
    ("medication", "Medication orders", CUSTOM_PALETTES["ac_blue"][4]),
    ("laboratory", "Laboratory tests", CUSTOM_PALETTES["ac_red"][4]),
]
H = 7
SUPP_HORIZONS = (1, 2, 3, 4, 5, 6)
AVAILABILITY = {}


def _load_codes() -> dict:
    return {code: category for category in CATEGORIES for code in major_codes(category)}


CODE_OF = _load_codes()


def availability() -> pd.Series:
    """Gets when each laboratory result was available, by patient and collection."""
    parts = []
    for path in sorted(glob.glob(os.path.join(LABELLED_DIR, "labelled_test_*.pkl"))):
        table = pd.read_pickle(path)
        table = table.loc[
            table[config.COL_TYPE] == T_LAB,
            [config.COL_PID, config.COL_TIMEDELTA, config.COL_TIME_AVAILABLE],
        ]
        parts.append(
            table.groupby([config.COL_PID, config.COL_TIMEDELTA])[
                config.COL_TIME_AVAILABLE
            ].max()
        )
    return pd.concat(parts).groupby(level=[0, 1]).max()


def _buckets(ages: pd.Series, origin) -> np.ndarray:
    delta = (ages - origin) / timedelta(days=1)
    return np.clip(np.ceil(delta.to_numpy(dtype=float)), 1, MAX_HORIZON).astype(int)


def _prompt_parts(codes_all, listed, ages, available_by, day_path, t0):
    sim_all = pd.read_pickle(day_path)
    n_total = len(pd.unique(sim_all[config.COL_PID]))
    if n_total == 0:
        return None
    window_end = t0 + timedelta(days=MAX_HORIZON)
    real_mask = ((ages > t0) & (ages <= window_end)).to_numpy() & listed
    real_first = {}
    for c, b in zip(codes_all[real_mask], _buckets(ages[real_mask], t0)):
        if b < real_first.get(c, 99):
            real_first[c] = b
    seen = ((ages <= t0) & (available_by <= t0)).to_numpy() & listed
    carry_last = {}
    days_before = ((t0 - ages[seen]) / timedelta(days=1)).to_numpy(dtype=float)
    for c, d in zip(codes_all[seen], days_before):
        need = int(np.floor(d)) + 1
        if need <= MAX_HORIZON and need < carry_last.get(c, 99):
            carry_last[c] = need
    sim = sim_all.loc[
        ~sim_all[config.COL_TYPE].isin(EXCLUDED_TYPES)
        & (sim_all[config.COL_AGE] <= window_end)
    ]
    s_codes = sim[config.COL_CODE].astype(str).to_numpy()
    keep = np.array([c in CODE_OF for c in s_codes], dtype=bool)
    sim = sim.loc[keep]
    first = (
        pd.DataFrame(
            {
                "id": sim[config.COL_PID].to_numpy(),
                "code": s_codes[keep],
                "b": _buckets(sim[config.COL_AGE], t0),
            }
        )
        .groupby(["id", "code"])["b"]
        .min()
        .reset_index()
    )
    by_code_day = first.groupby(["code", "b"]).size()
    for h in HORIZONS:
        share = Counter()
        for (c, b), k in by_code_day.items():
            if b <= h:
                share[c] += k
        real = {c for c, b in real_first.items() if b <= h}
        carried = {c for c, n in carry_last.items() if n <= h}
        yield h, n_total, share, real, carried


def _prompts(shard: str):
    shard_dir = os.path.join(MC, shard)
    for patient in sorted(os.listdir(shard_dir)):
        pdir = os.path.join(shard_dir, patient)
        path = os.path.join(pdir, "full_timeline.pkl")
        if not os.path.exists(path):
            continue
        full = pd.read_pickle(path)
        pid = full[config.COL_PID].iloc[0]
        timeline = full.loc[~full[config.COL_TYPE].isin(EXCLUDED_TYPES)]
        ages = timeline[config.COL_AGE]
        known = AVAILABILITY.get(pid)
        available_by = ages.copy()
        labs = timeline[config.COL_TYPE] == T_LAB
        if known is not None and labs.any():
            available_by.loc[labs] = ages[labs].map(known).fillna(ages[labs])
        codes_all = timeline[config.COL_CODE].astype(str).to_numpy()
        listed = np.array([c in CODE_OF for c in codes_all], dtype=bool)
        for admission in sorted(
            d for d in os.listdir(pdir) if d.startswith("admission")
        ):
            info_path = os.path.join(pdir, admission, "admission_info.pkl")
            if not os.path.exists(info_path):
                continue
            with open(info_path, "rb") as f:
                info = pickle.load(f)
            for day_file in sorted(
                f
                for f in os.listdir(os.path.join(pdir, admission))
                if f.startswith("day") and f.endswith(".pkl")
            ):
                day_index = int(day_file[3:-4])
                t0 = info[0].floor("D") + timedelta(
                    days=day_index, hours=TIME_OF_EVAL_HOURS
                )
                parts = list(
                    _prompt_parts(
                        codes_all,
                        listed,
                        ages,
                        available_by,
                        os.path.join(pdir, admission, day_file),
                        t0,
                    )
                )
                if parts:
                    yield patient, parts


def _per_code_shard(shard: str):
    start = time.time()
    n_prompts = 0
    codes = {h: defaultdict(lambda: [0.0, 0, 0]) for h in HORIZONS}
    for _, parts in _prompts(shard):
        n_prompts += 1
        for h, n_total, share, real, carried in parts:
            table = codes[h]
            for c in set(share) | real:
                table[c][0] += (share.get(c, 0) / n_total - (c in real)) ** 2
            for c in carried ^ real:
                table[c][1] += 1
            for c in real:
                table[c][2] += 1
    out = {"n_prompts": n_prompts, "codes": {h: dict(t) for h, t in codes.items()}}
    with open(
        os.path.join(out_dir("code_brier/per_code"), f"shard_{shard}.pkl"), "wb"
    ) as f:
        pickle.dump(out, f, protocol=4)
    return shard, n_prompts, time.time() - start


def _in_group(code: str, group: str) -> bool:
    return group == "all" or CODE_OF[code] == group


def _per_prompt_shard(shard: str):
    start = time.time()
    patients = {}
    for patient, parts in _prompts(shard):
        acc = patients.setdefault(
            patient,
            {
                "n_prompts": 0,
                "sim": Counter(),
                "carry": Counter(),
                "real_counts": {h: Counter() for h in HORIZONS},
            },
        )
        acc["n_prompts"] += 1
        for h, n_total, share, real, carried in parts:
            for g in GROUPS:
                r = {c for c in real if _in_group(c, g)}
                p2 = sum(
                    (k / n_total) ** 2 for c, k in share.items() if _in_group(c, g)
                )
                pr = sum(share.get(c, 0) / n_total for c in r)
                cg = {c for c in carried if _in_group(c, g)}
                acc["sim"][(g, h)] += p2 - 2 * pr + len(r)
                acc["carry"][(g, h)] += len(cg) + len(r) - 2 * len(cg & r)
            acc["real_counts"][h].update(real)
    out = {
        patient: {
            "n_prompts": acc["n_prompts"],
            "sim": dict(acc["sim"]),
            "carry": dict(acc["carry"]),
            "real_counts": {h: dict(c) for h, c in acc["real_counts"].items()},
        }
        for patient, acc in patients.items()
    }
    with open(
        os.path.join(out_dir("code_brier/per_prompt"), f"shard_{shard}.pkl"), "wb"
    ) as f:
        pickle.dump(out, f, protocol=4)
    return shard, sum(p["n_prompts"] for p in out.values()), time.time() - start


def _run_shards(process):
    if not AVAILABILITY:
        avail = availability()
        AVAILABILITY.update({pid: s.droplevel(0) for pid, s in avail.groupby(level=0)})
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [executor.submit(process, s) for s in sorted(os.listdir(MC))]
        for future in as_completed(futures):
            shard, n, sec = future.result()
            print(f"shard {shard}: {n:,} prompts, {sec:.0f}s", flush=True)


def run_per_code():
    """Sums the squared errors of every prompt per code and horizon, by shard."""
    _run_shards(_per_code_shard)


def run_per_prompt_brier():
    """Sums the squared errors of every prompt per patient, group and horizon."""
    _run_shards(_per_prompt_shard)


def run_brier_summary():
    """Writes the mean per-prompt Brier scores with bootstrap intervals."""
    patients = {}
    for path in sorted(
        glob.glob(os.path.join(out_dir("code_brier/per_prompt"), "shard_*.pkl"))
    ):
        with open(path, "rb") as f:
            patients.update(pickle.load(f))
    names = sorted(patients)
    codes = sorted(CODE_OF)
    index = {c: k for k, c in enumerate(codes)}
    group_of = np.array([CODE_OF[c] for c in codes])
    masks = {
        g: np.ones(len(codes), bool) if g == "all" else group_of == g for g in GROUPS
    }
    k_of = {g: int(m.sum()) for g, m in masks.items()}
    n = np.array([patients[p]["n_prompts"] for p in names], float)
    sim = {
        (g, h): np.array([patients[p]["sim"].get((g, h), 0.0) for p in names])
        for g in GROUPS
        for h in HORIZONS
    }
    carry = {
        (g, h): np.array([patients[p]["carry"].get((g, h), 0.0) for p in names])
        for g in GROUPS
        for h in HORIZONS
    }
    counts = {}
    for h in HORIZONS:
        m = np.zeros((len(names), len(codes)), np.float32)
        for i, p in enumerate(names):
            for c, k in patients[p]["real_counts"][h].items():
                m[i, index[c]] = k
        counts[h] = m
    rng = np.random.default_rng(BRIER_SEED)
    weights = np.vstack(
        [np.ones(len(names))]
        + [
            rng.multinomial(len(names), np.full(len(names), 1 / len(names)))
            for _ in range(N_BOOT)
        ]
    )
    rows = []
    for h in HORIZONS:
        total = weights @ n
        q = (weights @ counts[h]) / total[:, None]
        for g in GROUPS:
            k = k_of[g]
            b_sim = (weights @ sim[(g, h)]) / (total * k)
            b_carry = (weights @ carry[(g, h)]) / (total * k)
            qq = q[:, masks[g]]
            b_const = (qq * (1 - qq)).sum(axis=1) / k
            row = {"group": g, "horizon": h, "n_codes": k, "n_prompts": int(n.sum())}
            for name, v in (
                ("simulator", b_sim),
                ("carry_forward", b_carry),
                ("best_constant", b_const),
                ("sim_minus_carry", b_sim - b_carry),
                ("sim_minus_const", b_sim - b_const),
                ("skill_vs_const", 1 - b_sim / b_const),
                ("carry_skill_vs_const", 1 - b_carry / b_const),
            ):
                lo, hi = np.percentile(v[1:], [2.5, 97.5])
                row[name], row[f"{name}_low"], row[f"{name}_high"] = v[0], lo, hi
            rows.append(row)
    pd.DataFrame(rows).to_csv(
        os.path.join(out_dir("code_brier/summary"), "brier.csv"), index=False
    )
    print(f"per-prompt Brier scores: {len(names):,} patients, {int(n.sum()):,} prompts")


def run_per_code_brier():
    """Writes the Brier scores of every code and horizon."""
    folder = out_dir("code_brier/per_code")
    n_prompts, sums = 0, {}
    for path in sorted(glob.glob(os.path.join(folder, "shard_*.pkl"))):
        with open(path, "rb") as f:
            part = pickle.load(f)
        n_prompts += part["n_prompts"]
        for h, table in part["codes"].items():
            for c, (s_sim, s_carry, n_real) in table.items():
                acc = sums.setdefault((h, c), [0.0, 0, 0])
                acc[0] += s_sim
                acc[1] += s_carry
                acc[2] += n_real
    rows = []
    for h in HORIZONS:
        for c, g in CODE_OF.items():
            s_sim, s_carry, n_real = sums.get((h, c), (0.0, 0, 0))
            q = n_real / n_prompts
            rows.append(
                {
                    "horizon": h,
                    "code": c,
                    "group": g,
                    "n_real": n_real,
                    "rate": q,
                    "simulator": s_sim / n_prompts,
                    "carry_forward": s_carry / n_prompts,
                    "best_constant": q * (1 - q),
                }
            )
    pd.DataFrame(rows).to_csv(os.path.join(folder, "per_code_brier.csv"), index=False)
    print(f"per-code Brier scores from {n_prompts:,} prompts")


def run():
    """Computes the intermediate results."""
    run_per_code()
    run_per_code_brier()
    run_per_prompt_brier()
    run_brier_summary()
