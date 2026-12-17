"""Empirical persistence baseline for the per-code and per-prompt Brier scores"""

import os
import glob
import pickle
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import timedelta
import numpy as np
import pandas as pd
from watcher.general_params import watcher_config as config
from . import code_brier
from .code_brier import CODE_OF, EXCLUDED_TYPES, GROUPS, HORIZONS, MAX_HORIZON
from .code_brier import N_BOOT, T_LAB, TIME_OF_EVAL_HOURS, BRIER_SEED
from ..paths import DATASET, MC, out_dir

LABELLED_DIR = os.path.join(DATASET, "timeline_tables/labelled")
CODE_MIN, CODE_MAX = 64, 14420
ADM_LABEL, DSC_LABEL = 4, 5
MAX_DAYS = 29
PERIOD_END = pd.Timestamp("2022-12-31 23:59:59")
DAY_NS = np.int64(24 * 3600 * 10**9)
NOON_NS = np.int64(TIME_OF_EVAL_HOURS * 3600 * 10**9)
WINDOW_NS = DAY_NS * MAX_HORIZON
NOT_SEEN = MAX_HORIZON + 1
CODES = sorted(CODE_OF)
INDEX = {c: k for k, c in enumerate(CODES)}
GROUP_OF = np.array([CODE_OF[c] for c in CODES])
MASKS = {g: np.ones(len(CODES), bool) if g == "all" else GROUP_OF == g for g in GROUPS}
WORKERS = 6
PERSISTENCE = {}


def _first_and_last(codes, ages, avail, t0):
    """Gets the first future bucket and the carry-forward need of every code for one prompt."""
    lo = np.searchsorted(ages, t0 - WINDOW_NS, side="right")
    mid = np.searchsorted(ages, t0, side="right")
    hi = np.searchsorted(ages, t0 + WINDOW_NS, side="right")
    first = np.full(len(CODES), NOT_SEEN, np.int64)
    last = np.full(len(CODES), NOT_SEEN, np.int64)
    if hi > mid:
        delta = ages[mid:hi] - t0
        b = np.clip((delta + DAY_NS - 1) // DAY_NS, 1, MAX_HORIZON)
        np.minimum.at(first, codes[mid:hi], b)
    if mid > lo:
        ok = avail[lo:mid] <= t0
        need = (t0 - ages[lo:mid][ok]) // DAY_NS + 1
        np.minimum.at(last, codes[lo:mid][ok], need)
    return first, last


def _train_file(path: str):
    """Counts the joint first-occurrence and carry-forward buckets over the training prompts of one file."""
    start = time.time()
    table = pd.read_pickle(path)
    keep = (table[config.COL_INCLUDED] == 1) & (table[config.COL_TRAIN_PERIOD] == 1)
    table = table.loc[
        keep,
        [
            config.COL_PID,
            config.COL_ROW_NO,
            config.COL_TYPE,
            config.COL_TIMESTAMP,
            config.COL_TIMEDELTA,
            config.COL_TIME_AVAILABLE,
            config.COL_ORIGINAL_VALUE,
            config.COL_LABEL,
        ],
    ]
    table = table.sort_values([config.COL_PID, config.COL_ROW_NO], kind="stable")
    labs = table[config.COL_TYPE] == T_LAB
    lab_avail = (
        table.loc[labs]
        .groupby([config.COL_PID, config.COL_TIMEDELTA])[config.COL_TIME_AVAILABLE]
        .max()
        .rename("lab_available")
    )
    offsets = (
        (table[config.COL_TIMESTAMP] - table[config.COL_TIMEDELTA])
        .groupby(table[config.COL_PID], sort=False)
        .first()
    )
    labels = table[config.COL_LABEL].to_numpy()
    is_code = (labels >= CODE_MIN) & (labels <= CODE_MAX)
    code_index = table[config.COL_ORIGINAL_VALUE].map(INDEX)
    listed = is_code & code_index.notna().to_numpy()
    rows = table.loc[
        listed, [config.COL_PID, config.COL_TYPE, config.COL_TIMEDELTA]
    ].copy()
    rows["code"] = code_index[listed].astype(np.int64).to_numpy()
    rows = rows.join(lab_avail, on=[config.COL_PID, config.COL_TIMEDELTA])
    is_lab = rows[config.COL_TYPE] == T_LAB
    rows["available"] = rows[config.COL_TIMEDELTA]
    rows.loc[is_lab, "available"] = rows.loc[is_lab, "lab_available"].fillna(
        rows.loc[is_lab, config.COL_TIMEDELTA]
    )
    rows = rows.sort_values([config.COL_PID, config.COL_TIMEDELTA], kind="stable")
    code_rows = dict(tuple(rows.groupby(config.COL_PID, sort=False)))
    stays = table.loc[
        np.isin(labels, (ADM_LABEL, DSC_LABEL)),
        [config.COL_PID, config.COL_TIMEDELTA, config.COL_LABEL],
    ].sort_values([config.COL_PID, config.COL_TIMEDELTA], kind="stable")
    joint = np.zeros((len(CODES), NOT_SEEN, NOT_SEEN), np.int64)
    n_prompts, n_crossing = 0, 0
    empty = np.zeros(0, np.int64)
    for pid, frame in stays.groupby(config.COL_PID, sort=False):
        offset = offsets.loc[pid]
        mine = code_rows.get(pid)
        if mine is None:
            ages = codes = avail = empty
        else:
            ages = mine[config.COL_TIMEDELTA].to_numpy().astype(np.int64)
            codes = mine["code"].to_numpy()
            avail = mine["available"].to_numpy().astype(np.int64)
        stay_ages = frame[config.COL_TIMEDELTA].to_numpy().astype(np.int64)
        stay_labels = frame[config.COL_LABEL].to_numpy()
        pairs = np.nonzero(
            (stay_labels[:-1] == ADM_LABEL) & (stay_labels[1:] == DSC_LABEL)
        )[0]
        for i in pairs:
            a, d = stay_ages[i], stay_ages[i + 1]
            date_adm = a // DAY_NS * DAY_NS
            n_days = min(int(d // DAY_NS - a // DAY_NS), MAX_DAYS)
            for day in range(n_days + 1):
                t0 = date_adm + day * DAY_NS + NOON_NS
                if not a <= t0 <= d:
                    continue
                if offset + pd.Timedelta(int(t0 + WINDOW_NS), "ns") > PERIOD_END:
                    n_crossing += 1
                    continue
                n_prompts += 1
                first, last = _first_and_last(codes, ages, avail, t0)
                hit = np.nonzero((first < NOT_SEEN) | (last < NOT_SEEN))[0]
                np.add.at(joint, (hit, first[hit] - 1, last[hit] - 1), 1)
    name = os.path.basename(path).replace(".pkl", "")
    np.savez(
        os.path.join(out_dir("code_brier/persistence/train_counts"), f"{name}.npz"),
        joint=joint,
        n_prompts=n_prompts,
        n_crossing=n_crossing,
    )
    return name, n_prompts, n_crossing, time.time() - start


def run_train_counts():
    """Counts the training prompts of 2011-2022, file by file."""
    paths = sorted(glob.glob(os.path.join(LABELLED_DIR, "labelled_train_*.pkl")))
    with ProcessPoolExecutor(max_workers=WORKERS) as executor:
        futures = [executor.submit(_train_file, p) for p in paths]
        for future in as_completed(futures):
            name, n, n_cross, sec = future.result()
            print(
                f"{name}: {n:,} prompts, {n_cross:,} crossing 2022, {sec:.0f}s",
                flush=True,
            )


def run_persistence():
    """Writes the empirical recurrence probabilities of every code and horizon."""
    joint = np.zeros((len(CODES), NOT_SEEN, NOT_SEEN), np.int64)
    n_prompts, n_crossing = 0, 0
    for path in sorted(
        glob.glob(os.path.join(out_dir("code_brier/persistence/train_counts"), "*.npz"))
    ):
        part = np.load(path)
        joint += part["joint"]
        n_prompts += int(part["n_prompts"])
        n_crossing += int(part["n_crossing"])
    rows = []
    for h in HORIZONS:
        occ = joint[:, :h, :].sum(axis=(1, 2))
        seen = joint[:, :, :h].sum(axis=(1, 2))
        both = joint[:, :h, :h].sum(axis=(1, 2))
        for k, c in enumerate(CODES):
            n_unseen = n_prompts - seen[k]
            rows.append(
                {
                    "horizon": h,
                    "code": c,
                    "group": CODE_OF[c],
                    "n_seen": int(seen[k]),
                    "n_seen_recur": int(both[k]),
                    "n_unseen": int(n_unseen),
                    "n_unseen_occur": int(occ[k] - both[k]),
                    "p_seen": both[k] / seen[k] if seen[k] else np.nan,
                    "p_unseen": (occ[k] - both[k]) / n_unseen,
                }
            )
    table = pd.DataFrame(rows)
    table["p_seen"] = table["p_seen"].fillna(table["p_unseen"])
    table.to_csv(
        os.path.join(out_dir("code_brier/persistence"), "persistence.csv"), index=False
    )
    with open(
        os.path.join(out_dir("code_brier/persistence"), "train_prompts.txt"), "w"
    ) as f:
        f.write(
            f"training prompts: {n_prompts}\nexcluded, window past 2022: {n_crossing}\n"
        )
    print(f"persistence from {n_prompts:,} training prompts ({n_crossing:,} excluded)")


def _load_persistence():
    """Loads the recurrence probabilities as arrays indexed by horizon and code."""
    table = pd.read_csv(
        os.path.join(out_dir("code_brier/persistence"), "persistence.csv")
    )
    out = {}
    for h, g in table.groupby("horizon"):
        g = g.set_index("code").loc[CODES]
        out[h] = (g["p_seen"].to_numpy(), g["p_unseen"].to_numpy())
    return out


def _test_shard(shard: str):
    """Sums the persistence and carry-forward errors of every test prompt of one shard."""
    start = time.time()
    patients = {}
    per_code = {h: np.zeros((3, len(CODES))) for h in HORIZONS}
    n_shard = 0
    shard_dir = os.path.join(MC, shard)
    for patient in sorted(os.listdir(shard_dir)):
        pdir = os.path.join(shard_dir, patient)
        path = os.path.join(pdir, "full_timeline.pkl")
        if not os.path.exists(path):
            continue
        full = pd.read_pickle(path)
        pid = full[config.COL_PID].iloc[0]
        timeline = full.loc[~full[config.COL_TYPE].isin(EXCLUDED_TYPES)]
        ages_td = timeline[config.COL_AGE]
        known = code_brier.AVAILABILITY.get(pid)
        available_by = ages_td.copy()
        labs = timeline[config.COL_TYPE] == T_LAB
        if known is not None and labs.any():
            available_by.loc[labs] = ages_td[labs].map(known).fillna(ages_td[labs])
        codes_all = timeline[config.COL_CODE].astype(str).to_numpy()
        listed = np.array([c in INDEX for c in codes_all], dtype=bool)
        ages = ages_td.to_numpy().astype(np.int64)[listed]
        avail = available_by.to_numpy().astype(np.int64)[listed]
        codes = np.array([INDEX[c] for c in codes_all[listed]], np.int64)
        order = np.argsort(ages, kind="stable")
        ages, codes, avail = ages[order], codes[order], avail[order]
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
                t0 = np.int64(pd.Timedelta(t0).value)
                first, last = _first_and_last(codes, ages, avail, t0)
                acc = patients.setdefault(
                    patient, {"n_prompts": 0, "persistence": {}, "carry": {}}
                )
                acc["n_prompts"] += 1
                n_shard += 1
                for h in HORIZONS:
                    real = first <= h
                    carried = last <= h
                    p_seen, p_unseen = PERSISTENCE[h]
                    err = (np.where(carried, p_seen, p_unseen) - real) ** 2
                    wrong = carried ^ real
                    per_code[h][0] += err
                    per_code[h][1] += wrong
                    per_code[h][2] += real
                    for g in GROUPS:
                        m = MASKS[g]
                        acc["persistence"][(g, h)] = acc["persistence"].get(
                            (g, h), 0.0
                        ) + float(err[m].sum())
                        acc["carry"][(g, h)] = acc["carry"].get((g, h), 0) + int(
                            wrong[m].sum()
                        )
    out = {"n_prompts": n_shard, "patients": patients, "per_code": per_code}
    with open(
        os.path.join(
            out_dir("code_brier/persistence/test_shards"), f"shard_{shard}.pkl"
        ),
        "wb",
    ) as f:
        pickle.dump(out, f, protocol=4)
    return shard, n_shard, time.time() - start


def run_test_pass():
    """Applies the persistence baseline to every test prompt."""
    PERSISTENCE.update(_load_persistence())
    if not code_brier.AVAILABILITY:
        avail = code_brier.availability()
        code_brier.AVAILABILITY.update(
            {pid: s.droplevel(0) for pid, s in avail.groupby(level=0)}
        )
    with ProcessPoolExecutor(max_workers=WORKERS) as executor:
        futures = [executor.submit(_test_shard, s) for s in sorted(os.listdir(MC))]
        for future in as_completed(futures):
            shard, n, sec = future.result()
            print(f"shard {shard}: {n:,} prompts, {sec:.0f}s", flush=True)


def _load_shards(folder: str) -> dict:
    """Merges the per-patient pickles of one folder."""
    merged = {}
    for path in sorted(glob.glob(os.path.join(folder, "shard_*.pkl"))):
        with open(path, "rb") as f:
            merged.update(pickle.load(f))
    return merged


def run_summary():
    """Writes the per-prompt Brier scores and skill scores with the same bootstrap as the main per-code analysis."""
    stored = _load_shards(out_dir("code_brier/per_prompt"))
    mine, per_code, n_test = {}, {h: np.zeros((3, len(CODES))) for h in HORIZONS}, 0
    for path in sorted(
        glob.glob(
            os.path.join(out_dir("code_brier/persistence/test_shards"), "shard_*.pkl")
        )
    ):
        with open(path, "rb") as f:
            part = pickle.load(f)
        mine.update(part["patients"])
        n_test += part["n_prompts"]
        for h in HORIZONS:
            per_code[h] += part["per_code"][h]
    names = sorted(stored)
    assert sorted(mine) == names
    assert all(mine[p]["n_prompts"] == stored[p]["n_prompts"] for p in names)
    assert all(
        mine[p]["carry"][(g, h)] == stored[p]["carry"].get((g, h), 0)
        for p in names
        for g in GROUPS
        for h in HORIZONS
    )
    print(
        f"test prompts and carry-forward errors match the main analysis ({n_test:,} prompts)"
    )
    old_codes = pd.read_csv(
        os.path.join(out_dir("code_brier/per_code"), "per_code_brier.csv")
    )
    rows = []
    for h in HORIZONS:
        for k, c in enumerate(CODES):
            rows.append(
                {
                    "horizon": h,
                    "code": c,
                    "persistence": per_code[h][0, k] / n_test,
                    "carry_check": per_code[h][1, k] / n_test,
                    "n_real_check": int(per_code[h][2, k]),
                }
            )
    codes = old_codes.merge(pd.DataFrame(rows), on=["horizon", "code"])
    assert np.allclose(codes["carry_forward"], codes["carry_check"])
    assert (codes["n_real"] == codes["n_real_check"]).all()
    codes = codes.drop(columns=["carry_check", "n_real_check"])
    codes.to_csv(
        os.path.join(out_dir("code_brier/persistence"), "per_code_brier.csv"),
        index=False,
    )

    codes_all = sorted(CODE_OF)
    index = {c: k for k, c in enumerate(codes_all)}
    group_of = np.array([CODE_OF[c] for c in codes_all])
    masks = {
        g: np.ones(len(codes_all), bool) if g == "all" else group_of == g
        for g in GROUPS
    }
    k_of = {g: int(m.sum()) for g, m in masks.items()}
    n = np.array([stored[p]["n_prompts"] for p in names], float)
    arms = {
        arm: {
            (g, h): np.array([src[p][key].get((g, h), 0.0) for p in names])
            for g in GROUPS
            for h in HORIZONS
        }
        for arm, src, key in (
            ("simulator", stored, "sim"),
            ("carry_forward", stored, "carry"),
            ("persistence", mine, "persistence"),
        )
    }
    counts = {}
    for h in HORIZONS:
        m = np.zeros((len(names), len(codes_all)), np.float32)
        for i, p in enumerate(names):
            for c, k in stored[p]["real_counts"][h].items():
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
    old = pd.read_csv(os.path.join(out_dir("code_brier/summary"), "brier.csv"))
    out = []
    for h in HORIZONS:
        total = weights @ n
        q = (weights @ counts[h]) / total[:, None]
        for g in GROUPS:
            k = k_of[g]
            b = {arm: (weights @ arms[arm][(g, h)]) / (total * k) for arm in arms}
            qq = q[:, masks[g]]
            b["best_constant"] = (qq * (1 - qq)).sum(axis=1) / k
            ref = old.loc[(old["group"] == g) & (old["horizon"] == h)].iloc[0]
            for arm in ("simulator", "carry_forward", "best_constant"):
                assert np.isclose(b[arm][0], ref[arm], rtol=1e-9, atol=0)
            row = {"group": g, "horizon": h, "n_codes": k, "n_prompts": int(n.sum())}
            for name, v in (
                ("simulator", b["simulator"]),
                ("persistence", b["persistence"]),
                ("carry_forward", b["carry_forward"]),
                ("population_rate", b["best_constant"]),
                ("bss_simulator", 1 - b["simulator"] / b["best_constant"]),
                ("bss_persistence", 1 - b["persistence"] / b["best_constant"]),
                ("bss_carry_forward", 1 - b["carry_forward"] / b["best_constant"]),
                ("sim_minus_persistence", b["simulator"] - b["persistence"]),
            ):
                lo, hi = np.percentile(v[1:], [2.5, 97.5])
                row[name], row[f"{name}_low"], row[f"{name}_high"] = v[0], lo, hi
            out.append(row)
    pd.DataFrame(out).to_csv(
        os.path.join(out_dir("code_brier/persistence"), "brier_skill.csv"), index=False
    )
    print("simulator, carry-forward and population-rate scores match the main analysis")


def run_per_code_summary():
    """Writes the share of codes where the simulator beats persistence and carry-forward."""
    codes = pd.read_csv(
        os.path.join(out_dir("code_brier/persistence"), "per_code_brier.csv")
    )
    rows = []
    for (h, g), sub in codes.loc[codes["n_real"] > 0].groupby(["horizon", "group"]):
        rows.append(
            {
                "horizon": h,
                "group": g,
                "n_codes": len(sub),
                "sim_below_persistence": (sub["simulator"] < sub["persistence"]).mean(),
                "sim_below_carry": (sub["simulator"] < sub["carry_forward"]).mean(),
                "persistence_below_constant": (
                    sub["persistence"] < sub["best_constant"]
                ).mean(),
                "sim_below_constant": (sub["simulator"] < sub["best_constant"]).mean(),
            }
        )
    table = pd.DataFrame(rows)
    table.to_csv(
        os.path.join(out_dir("code_brier/persistence"), "per_code_summary.csv"),
        index=False,
    )
    print(table.loc[table["horizon"] == 7].to_string(index=False))


def run():
    """Computes the intermediate results."""
    run_train_counts()
    run_persistence()
    run_test_pass()
    run_summary()
    run_per_code_summary()
