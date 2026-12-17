"""Supplementary Fig. 13: full-vocabulary agreement by prevalence stratum"""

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
import matplotlib.pyplot as plt
from scipy import sparse
from watcher.general_params import watcher_config as config
from watcher.utils import set_figure_params, cm_to_inch
from watcher.utils.paletes import CUSTOM_PALETTES
from ..analysis.major_codes import major_codes
from ..paths import DATASET, MAX_WORKERS, MC, NOTEBOOK_DATA, out_dir
from ..style import save_figure

REF_DIR = os.path.join(DATASET, "references")
COUNT_FILES = {
    "diagnosis": f"{REF_DIR}/code_counts/diagnosis_code/diagnosis_code_counts.csv",
    "laboratory": f"{REF_DIR}/code_counts/lab_test_code/lab_code_counts.csv",
    "medication": f"{REF_DIR}/code_counts/medication_code/med_code_counts.csv",
}
COUNT_COLUMN = "test_ID_and_test_period"
MIN_COUNT = 100
SAMPLING_TABLE = os.path.join(
    NOTEBOOK_DATA, "baseline/data/baseline_sampling_table.pkl"
)
TIME_OF_EVAL_HOURS = 12
HORIZON_DAYS = 7
EXCLUDED_TYPES = (
    config.RECORD_TYPE_NUMBERS[config.DMG],
    config.RECORD_TYPE_NUMBERS[config.EOT],
)
N_RESAMPLING = 1000
N_REFERENCE = 200
SEED = 20261004
MIN_OCCURRENCES = 5
BAND_EDGES = [1e-4, 1e-3, 1e-2, 1e-1]
BAND_LABELS = ["<1e-4", "1e-4 to 1e-3", "1e-3 to 1e-2", "1e-2 to 1e-1", ">1e-1"]
GROUP_LABELS = BAND_LABELS + ["all", "major"]
COMMON_BANDS = [">1e-1", "1e-2 to 1e-1", "1e-3 to 1e-2"]
STATISTICS = [
    "median_ratio",
    "within_2x",
    "median_relative_error",
    "pearson",
    "weighted_relative_error",
]
CODES = CUSTOM_PALETTES["ac_blue"][3]
PAIRS = CUSTOM_PALETTES["ext_teal"][3]
REFERENCE = CUSTOM_PALETTES["bg_gray"][2]
BASELINE = CUSTOM_PALETTES["bg_gray"][5]
GROUPS = [
    "major",
    "all",
    ">1e-1",
    "1e-2 to 1e-1",
    "1e-3 to 1e-2",
    "1e-4 to 1e-3",
    "<1e-4",
]
STRATUM_TICKS = [
    ">10$^{-1}$",
    "10$^{-2}$–10$^{-1}$",
    "10$^{-3}$–10$^{-2}$",
    "10$^{-4}$–10$^{-3}$",
    "<10$^{-4}$",
]
COLUMNS = [
    ("diagnosis", "Diagnoses", CODES, "Fig. 3"),
    ("medication", "Medications", CODES, "Fig. 3"),
    ("laboratory", "Laboratory tests", CODES, "Fig. 3"),
    ("codes", "All codes", CODES, "Fig. 3"),
    ("laboratory pairs", "Laboratory test pairs", PAIRS, "Fig. 4"),
]
LAB_INDEX = {}


def _label_space_path() -> str:
    return os.path.join(out_dir("prevalence/vocabulary"), "label_space.csv")


def _baseline_path() -> str:
    return os.path.join(out_dir("prevalence/baseline"), "baseline_counts.pkl")


def run_vocabulary():
    """Writes the code counts of the evaluation cohort and the codes seen 100 times."""
    folder = out_dir("prevalence/vocabulary")
    frames = []
    for category, path in COUNT_FILES.items():
        table = pd.read_csv(path)
        table = table[[config.COL_ORIGINAL_VALUE, config.COL_TEXT, COUNT_COLUMN]].copy()
        table.columns = ["code", "text", "count"]
        table["category"] = category
        frames.append(table)
    counts = pd.concat(frames, ignore_index=True)
    counts = counts.loc[counts["count"] > 0]
    counts = counts.sort_values("count", ascending=False).reset_index(drop=True)
    counts["share"] = counts["count"] / counts["count"].sum()
    counts["cumulative_share"] = counts["share"].cumsum()
    kept = counts.loc[counts["count"] >= MIN_COUNT].copy()
    kept["index"] = range(len(kept))
    kept.to_csv(os.path.join(folder, "label_space.csv"), index=False)
    counts.to_csv(os.path.join(folder, "all_code_counts.csv"), index=False)
    print(f"vocabulary: {len(kept):,} of {len(counts):,} codes kept")


def _lab_codes() -> list:
    space = pd.read_csv(_label_space_path())
    return space.loc[space["category"] == "laboratory", "code"].astype(str).tolist()


def _baseline_file(args):
    path, block = args
    table = pd.read_pickle(path)
    table = table.loc[
        ~table[config.COL_TYPE].isin(EXCLUDED_TYPES),
        [config.COL_PID, config.COL_TIMEDELTA, config.COL_ORIGINAL_VALUE],
    ]
    table = table.loc[table[config.COL_ORIGINAL_VALUE].notna()]
    table[config.COL_ORIGINAL_VALUE] = table[config.COL_ORIGINAL_VALUE].astype(str)
    codes, pairs, n_windows = Counter(), Counter(), 0
    groups = dict(tuple(table.groupby(config.COL_PID, sort=False)))
    for patient, days in block.groupby(config.COL_PID, sort=False):
        rows = groups.get(patient)
        if rows is None:
            continue
        rows = rows.sort_values(config.COL_TIMEDELTA)
        times = rows[config.COL_TIMEDELTA].to_numpy()
        values = rows[config.COL_ORIGINAL_VALUE].to_numpy()
        for day in pd.to_timedelta(days["sampling_dates"].to_numpy()):
            start = np.timedelta64(day + pd.Timedelta(hours=TIME_OF_EVAL_HOURS))
            end = start + np.timedelta64(pd.Timedelta(days=HORIZON_DAYS))
            lo = np.searchsorted(times, start, side="left")
            hi = np.searchsorted(times, end, side="right")
            present = set(values[lo:hi])
            n_windows += 1
            codes.update(present)
            labs = sorted(LAB_INDEX[c] for c in present if c in LAB_INDEX)
            pairs.update((a, b) for k, a in enumerate(labs) for b in labs[k + 1 :])
    return codes, pairs, n_windows


def run_baseline_counts():
    """Counts the baseline windows that contain each code and laboratory pair."""
    LAB_INDEX.clear()
    LAB_INDEX.update({code: i for i, code in enumerate(_lab_codes())})
    sampling = pd.read_pickle(SAMPLING_TABLE)
    jobs = list(sampling.groupby("source_file"))
    codes, pairs, n_windows = Counter(), Counter(), 0
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        for c, p, n in executor.map(_baseline_file, jobs):
            codes.update(c)
            pairs.update(p)
            n_windows += n
    with open(_baseline_path(), "wb") as f:
        pickle.dump(
            {"codes": dict(codes), "pairs": dict(pairs), "n_windows": n_windows},
            f,
            protocol=4,
        )
    print(
        f"baseline: {n_windows:,} windows, {len(codes):,} values, {len(pairs):,} pairs"
    )


def _real_window(codes: np.ndarray):
    unique = pd.unique(codes)
    labs = sorted(LAB_INDEX[c] for c in unique if c in LAB_INDEX)
    pairs = [(a, b) for k, a in enumerate(labs) for b in labs[k + 1 :]]
    return unique, pairs


def _generated_window(sim: pd.DataFrame, n_div: int):
    n_lab = len(LAB_INDEX)
    distinct = sim[[config.COL_PID, config.COL_CODE]].drop_duplicates()
    timelines, timeline_index = np.unique(
        distinct[config.COL_PID].to_numpy(), return_inverse=True
    )
    shares = distinct[config.COL_CODE].value_counts() / n_div
    lab_position = distinct[config.COL_CODE].map(LAB_INDEX)
    keep = lab_position.notna().to_numpy()
    presence = np.zeros((timelines.size, n_lab), dtype=np.float32)
    presence[timeline_index[keep], lab_position[keep].to_numpy(dtype=np.int64)] = 1.0
    pair_shares = (presence.T @ presence) / n_div
    return shares, pair_shares


def _codes_shard(shard: str):
    start = time.time()
    n_lab = len(LAB_INDEX)
    upper = np.triu(np.ones((n_lab, n_lab), dtype=bool), k=1)
    patients = {}
    n_prompts_total = 0
    shard_dir = os.path.join(MC, shard)
    for patient in sorted(os.listdir(shard_dir)):
        patient_dir = os.path.join(shard_dir, patient)
        path = os.path.join(patient_dir, "full_timeline.pkl")
        if not os.path.exists(path):
            continue
        timeline = pd.read_pickle(path)
        timeline = timeline.loc[~timeline[config.COL_TYPE].isin(EXCLUDED_TYPES)]
        ages = timeline[config.COL_AGE]
        codes = timeline[config.COL_CODE].astype(str).to_numpy()
        record = {
            "n_prompts": 0,
            "real_codes": Counter(),
            "gen_codes": defaultdict(float),
            "real_pairs": Counter(),
        }
        gen_pairs = np.zeros((n_lab, n_lab), dtype=np.float64)
        for admission in sorted(
            d for d in os.listdir(patient_dir) if d.startswith("admission")
        ):
            info_path = os.path.join(patient_dir, admission, "admission_info.pkl")
            if not os.path.exists(info_path):
                continue
            with open(info_path, "rb") as f:
                admission_age = pickle.load(f)[0]
            for day_file in sorted(
                f
                for f in os.listdir(os.path.join(patient_dir, admission))
                if f.startswith("day") and f.endswith(".pkl")
            ):
                day_index = int(day_file[3:-4])
                t0 = admission_age.floor("D") + timedelta(
                    days=day_index, hours=TIME_OF_EVAL_HOURS
                )
                end = t0 + timedelta(days=HORIZON_DAYS)
                sim = pd.read_pickle(os.path.join(patient_dir, admission, day_file))
                n_div = int(sim[config.COL_PID].nunique())
                sim = sim.loc[~sim[config.COL_TYPE].isin(EXCLUDED_TYPES)]
                sim = sim.loc[(sim[config.COL_AGE] > t0) & (sim[config.COL_AGE] <= end)]
                if sim.empty:
                    continue
                sim = sim.assign(**{config.COL_CODE: sim[config.COL_CODE].astype(str)})
                shares, pair_shares = _generated_window(sim, n_div)
                unique, pairs = _real_window(
                    codes[((ages > t0) & (ages <= end)).to_numpy()]
                )
                record["n_prompts"] += 1
                record["real_codes"].update(unique)
                record["real_pairs"].update(pairs)
                for code, share in shares.items():
                    record["gen_codes"][code] += share
                gen_pairs += pair_shares
                n_prompts_total += 1
        if record["n_prompts"]:
            record["gen_codes"] = dict(record["gen_codes"])
            flat = gen_pairs[upper]
            nonzero = np.flatnonzero(flat)
            record["gen_pairs"] = (
                nonzero.astype(np.int32),
                flat[nonzero].astype(np.float32),
            )
            patients[patient] = record
    out_path = os.path.join(out_dir("prevalence/codes"), f"shard_{shard}.pkl")
    with open(out_path, "wb") as f:
        pickle.dump({"patients": patients, "n_prompts": n_prompts_total}, f, protocol=4)
    return shard, n_prompts_total, time.time() - start


def run_codes_256():
    """Counts real and generated codes and laboratory pairs per patient, by shard."""
    LAB_INDEX.clear()
    LAB_INDEX.update({code: i for i, code in enumerate(_lab_codes())})
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [executor.submit(_codes_shard, s) for s in sorted(os.listdir(MC))]
        for future in as_completed(futures):
            shard, n, sec = future.result()
            print(f"shard {shard}: {n:,} prompts, {sec:.0f}s", flush=True)


def _load(n_lab: int) -> dict:
    code_index, rows = {}, []
    for path in sorted(
        glob.glob(os.path.join(out_dir("prevalence/codes"), "shard_*.pkl"))
    ):
        with open(path, "rb") as f:
            rows += list(pickle.load(f)["patients"].values())
    n_prompts = np.array([r["n_prompts"] for r in rows], dtype=np.float64)
    for r in rows:
        for code in list(r["real_codes"]) + list(r["gen_codes"]):
            code_index.setdefault(code, len(code_index))

    def stack(key, width, items):
        indptr, indices, values = [0], [], []
        for r in rows:
            idx, val = items(r[key])
            indices.append(idx)
            values.append(val)
            indptr.append(indptr[-1] + len(idx))
        return sparse.csr_matrix(
            (np.concatenate(values), np.concatenate(indices), np.array(indptr)),
            shape=(len(rows), width),
        )

    def code_items(d):
        return (
            np.array([code_index[c] for c in d], dtype=np.int64),
            np.array(list(d.values()), dtype=np.float64),
        )

    n_pairs = n_lab * (n_lab - 1) // 2
    upper_i, upper_j = np.triu_indices(n_lab, k=1)
    flat_of = np.full((n_lab, n_lab), -1, dtype=np.int64)
    flat_of[upper_i, upper_j] = np.arange(n_pairs)

    def real_pair_items(d):
        keys = np.array(list(d.keys()), dtype=np.int64).reshape(-1, 2)
        return (
            flat_of[keys[:, 0], keys[:, 1]],
            np.array(list(d.values()), dtype=np.float64),
        )

    def gen_pair_items(t):
        return t[0].astype(np.int64), t[1].astype(np.float64)

    codes = [None] * len(code_index)
    for c, i in code_index.items():
        codes[i] = c
    return {
        "n_prompts": n_prompts,
        "codes": np.array(codes),
        "real": stack("real_codes", len(codes), code_items),
        "gen": stack("gen_codes", len(codes), code_items),
        "real_pairs": stack("real_pairs", n_pairs, real_pair_items),
        "gen_pairs": stack("gen_pairs", n_pairs, gen_pair_items),
        "pair_i": upper_i,
        "pair_j": upper_j,
    }


def _band_of(prevalence: np.ndarray) -> np.ndarray:
    return np.digitize(prevalence, BAND_EDGES, right=True)


def _group_masks(bands: np.ndarray, major: np.ndarray) -> list:
    return [bands == level for level in range(len(BAND_LABELS))] + [
        np.ones(bands.size, dtype=bool),
        major,
    ]


def _stratum_statistics(real: np.ndarray, gen: np.ndarray, masks: list) -> np.ndarray:
    out = np.full((len(masks), 5), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = gen / real
        relative = np.abs(gen - real) / real
    for level, mask in enumerate(masks):
        inside = mask & (real > 0)
        if inside.sum() < 3:
            continue
        r = ratio[inside]
        out[level, 0] = np.median(r[r > 0]) if (r > 0).any() else np.nan
        out[level, 1] = np.mean((r >= 0.5) & (r <= 2.0))
        out[level, 2] = np.median(relative[inside])
        out[level, 3] = np.corrcoef(real[inside], gen[inside])[0, 1]
        out[level, 4] = np.abs(gen[inside] - real[inside]).sum() / real[inside].sum()
    return out


def _summarise(kind, real_mat, gen_mat, n_prompts, major_all, base_all, rng):
    total = n_prompts.sum()
    real_counts = np.asarray(real_mat.sum(axis=0)).ravel()
    keep = np.flatnonzero(real_counts >= MIN_OCCURRENCES)
    all_items = real_mat.tocsc().T.tocsr()
    truth = real_counts / total
    n_patients = n_prompts.size
    reference = np.empty((N_REFERENCE, len(GROUP_LABELS), 5))
    for b in range(N_REFERENCE):
        weights = np.bincount(
            rng.integers(0, n_patients, n_patients), minlength=n_patients
        ).astype(np.float64)
        counts_b = all_items @ weights
        chosen = counts_b >= MIN_OCCURRENCES
        prevalence_b = counts_b[chosen] / (weights @ n_prompts)
        reference[b] = _stratum_statistics(
            prevalence_b,
            truth[chosen],
            _group_masks(_band_of(prevalence_b), major_all[chosen]),
        )
    real_mat = real_mat[:, keep].tocsc().T.tocsr()
    gen_mat = gen_mat[:, keep].tocsc().T.tocsr()
    real = real_counts[keep] / total
    gen = np.asarray(gen_mat.sum(axis=1)).ravel() / total
    masks = _group_masks(_band_of(real), major_all[keep])
    point = _stratum_statistics(real, gen, masks)
    base = base_all[keep]
    point_base = _stratum_statistics(real, base, masks)
    replicates_base = np.empty((N_RESAMPLING,) + point.shape)
    replicates = np.empty((N_RESAMPLING,) + point.shape)
    real_draws = np.empty((N_RESAMPLING, keep.size), dtype=np.float32)
    for b in range(N_RESAMPLING):
        weights = np.bincount(
            rng.integers(0, n_patients, n_patients), minlength=n_patients
        ).astype(np.float64)
        n = weights @ n_prompts
        real_b = real_mat @ weights / n
        gen_b = gen_mat @ weights / n
        real_draws[b] = real_b
        replicates[b] = _stratum_statistics(real_b, gen_b, masks)
        replicates_base[b] = _stratum_statistics(real_b, base, masks)
    real_low, real_high = np.percentile(real_draws, [2.5, 97.5], axis=0)
    inside_real = (gen >= real_low) & (gen <= real_high)
    rows = []
    for level, inside in enumerate(masks):
        positive = inside & (gen > 0)
        row = {
            "kind": kind,
            "band": GROUP_LABELS[level],
            "n_items": int(inside.sum()),
            "never_generated": int((gen[inside] == 0).sum()),
            "ratio_q1": (
                float(np.quantile((gen / real)[positive], 0.25))
                if positive.any()
                else np.nan
            ),
            "ratio_q3": (
                float(np.quantile((gen / real)[positive], 0.75))
                if positive.any()
                else np.nan
            ),
            "inside_real_interval": (
                float(inside_real[inside].mean()) if inside.any() else np.nan
            ),
        }
        for k, name in enumerate(STATISTICS):
            ref = reference[:, level, k]
            ref = ref[np.isfinite(ref)]
            if ref.size:
                row[f"reference_{name}"] = float(np.mean(ref))
                row[f"reference_{name}_low"], row[f"reference_{name}_high"] = (
                    np.percentile(ref, [2.5, 97.5])
                )
            base_draws = replicates_base[:, level, k]
            base_draws = base_draws[np.isfinite(base_draws)]
            if base_draws.size > 1:
                base_se = float(np.std(base_draws, ddof=1))
                row[f"baseline_{name}"] = point_base[level, k]
                row[f"baseline_{name}_low"] = point_base[level, k] - 1.96 * base_se
                row[f"baseline_{name}_high"] = point_base[level, k] + 1.96 * base_se
            draws = replicates[:, level, k]
            draws = draws[np.isfinite(draws)]
            se = float(np.std(draws, ddof=1)) if draws.size > 1 else np.nan
            row[name] = point[level, k]
            row[f"{name}_low"] = point[level, k] - 1.96 * se
            row[f"{name}_high"] = point[level, k] + 1.96 * se
            if draws.size > 1:
                row[f"{name}_pct_low"], row[f"{name}_pct_high"] = np.percentile(
                    draws, [2.5, 97.5]
                )
                row[f"{name}_within_1.96sd"] = float(
                    np.mean(np.abs(draws - draws.mean()) <= 1.96 * se)
                )
        rows.append(row)
    return pd.DataFrame(rows)


def run_summary():
    """Writes the agreement statistics by prevalence stratum and pooled above 1e-3."""
    lab = pd.read_csv(_label_space_path())
    lab = lab.query("category == 'laboratory'").reset_index(drop=True)
    n_lab = len(lab)
    data = _load(n_lab)
    n_prompts = data["n_prompts"]
    rng = np.random.default_rng(SEED)
    vocab = pd.read_csv(
        os.path.join(out_dir("prevalence/vocabulary"), "all_code_counts.csv")
    )
    vocab = vocab.set_index("code")
    major = set()
    for category in ("diagnosis", "medication", "laboratory"):
        major |= set(major_codes(category))
    major_items = np.array([c in major for c in data["codes"]])
    major_lab = lab["code"].isin(major).to_numpy()
    major_pairs = major_lab[data["pair_i"]] & major_lab[data["pair_j"]]
    with open(_baseline_path(), "rb") as f:
        baseline = pickle.load(f)
    base_codes = (
        np.array([baseline["codes"].get(c, 0) for c in data["codes"]], dtype=np.float64)
        / baseline["n_windows"]
    )
    flat_of = np.full((n_lab, n_lab), -1, dtype=np.int64)
    flat_of[data["pair_i"], data["pair_j"]] = np.arange(data["pair_i"].size)
    base_pairs = np.zeros(data["pair_i"].size)
    for (a, b), count in baseline["pairs"].items():
        base_pairs[flat_of[a, b]] = count
    base_pairs /= baseline["n_windows"]
    tables = []
    for kind, real_mat, gen_mat, major_all, base_all in (
        ("codes", data["real"], data["gen"], major_items, base_codes),
        (
            "laboratory pairs",
            data["real_pairs"],
            data["gen_pairs"],
            major_pairs,
            base_pairs,
        ),
    ):
        tables.append(
            _summarise(kind, real_mat, gen_mat, n_prompts, major_all, base_all, rng)
        )
    category_of = vocab["category"].reindex(data["codes"]).fillna("other").to_numpy()
    for category in ("diagnosis", "medication", "laboratory"):
        columns = np.flatnonzero(category_of == category)
        tables.append(
            _summarise(
                category,
                data["real"][:, columns],
                data["gen"][:, columns],
                n_prompts,
                major_items[columns],
                base_codes[columns],
                rng,
            )
        )
    out = pd.concat(tables, ignore_index=True)
    out.to_csv(os.path.join(out_dir("prevalence/summary"), "by_band.csv"), index=False)
    common = out.loc[out["band"].isin(COMMON_BANDS)].copy()
    common["n_within_2x"] = common["within_2x"] * common["n_items"]
    common = common.groupby("kind", sort=False)[["n_items", "n_within_2x"]].sum()
    common["within_2x"] = common["n_within_2x"] / common["n_items"]
    common[["n_items", "within_2x"]].reset_index().to_csv(
        os.path.join(out_dir("prevalence/summary"), "within_2x_common.csv"), index=False
    )
    print(f"summary: {int(n_prompts.sum()):,} prompts, {n_prompts.size:,} patients")


def _group_panel(ax, block, statistic, colour, figure_name, show_ticks):
    positions = np.array([0, 1, 2.3, 3.3, 4.3, 5.3, 6.3])
    block = block.set_index("band").reindex(GROUPS)
    for x, value, low, high in zip(
        positions,
        block[f"reference_{statistic}"],
        block[f"reference_{statistic}_low"],
        block[f"reference_{statistic}_high"],
    ):
        if np.isfinite(value):
            ax.add_patch(
                plt.Rectangle(
                    (x - 0.32, low),
                    0.64,
                    high - low,
                    facecolor=REFERENCE,
                    alpha=0.35,
                    lw=0,
                    zorder=1,
                )
            )
            ax.hlines(value, x - 0.32, x + 0.32, color=REFERENCE, lw=1.2, zorder=2)
    ax.vlines(
        positions - 0.13,
        block[f"{statistic}_low"],
        block[f"{statistic}_high"],
        color=colour,
        lw=0.8,
        zorder=3,
    )
    ax.plot(positions - 0.13, block[statistic], "o", ms=2.6, color=colour, zorder=4)
    if f"baseline_{statistic}" in block:
        ax.vlines(
            positions + 0.13,
            block[f"baseline_{statistic}_low"],
            block[f"baseline_{statistic}_high"],
            color=BASELINE,
            lw=0.8,
            zorder=3,
        )
        ax.plot(
            positions + 0.13,
            block[f"baseline_{statistic}"],
            "o",
            ms=2.6,
            color=BASELINE,
            markerfacecolor="white",
            markeredgewidth=0.8,
            zorder=4,
        )
    ax.set_xticks(positions)
    ax.set_xlim(-0.6, 6.9)
    if show_ticks:
        ax.set_xticklabels(
            [figure_name, "All"] + STRATUM_TICKS, rotation=60, ha="right", fontsize=5
        )
    else:
        ax.set_xticklabels([])


def draw_supplementary_figure13():
    """Draws the agreement statistics by prevalence stratum."""
    set_figure_params()
    table = pd.read_csv(os.path.join(out_dir("prevalence/summary"), "by_band.csv"))
    fig, axes = plt.subplots(
        3, 5, figsize=(cm_to_inch(18), cm_to_inch(13.5)), sharey="row"
    )
    rows = [
        ("pearson", "Pearson r"),
        ("median_relative_error", "Median relative error"),
        ("weighted_relative_error", "Weighted relative error"),
    ]
    for column, (kind, title, colour, figure_name) in enumerate(COLUMNS):
        block = table.loc[table["kind"] == kind]
        for row, (statistic, _) in enumerate(rows):
            _group_panel(
                axes[row, column],
                block,
                statistic,
                colour,
                figure_name,
                show_ticks=row == len(rows) - 1,
            )
        axes[0, column].set_title(title, fontsize=6)
    axes[0, 0].set_ylim(0, 1.05)
    axes[1, 0].set_ylim(0, None)
    axes[2, 0].set_ylim(0, None)
    for row, (_, label) in enumerate(rows):
        axes[row, 0].set_ylabel(label)
    fig.suptitle(
        "Agreement between real and generated prevalence by prevalence stratum",
        fontsize=7,
    )
    handles = [
        plt.Line2D(
            [], [], marker="o", ls="", ms=2.6, color=CODES, label="Simulation (95% CI)"
        ),
        plt.Line2D(
            [],
            [],
            marker="o",
            ls="",
            ms=2.6,
            color=BASELINE,
            markerfacecolor="white",
            markeredgewidth=0.8,
            label="Noncontextual baseline (95% CI)",
        ),
        plt.Rectangle(
            (0, 0),
            1,
            1,
            facecolor=REFERENCE,
            alpha=0.35,
            lw=0,
            label=(
                "Resampled-real reference: mean and central 95% of 200 resamples "
                "of the real data"
            ),
        ),
    ]
    fig.legend(
        handles=handles,
        frameon=False,
        fontsize=5,
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.53, 0.0),
        handletextpad=0.4,
        columnspacing=1.6,
    )
    fig.tight_layout(w_pad=0.6, h_pad=0.8, rect=(0, 0.04, 1, 0.97))
    for ax in axes.ravel():
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    save_figure(fig, "SupplementaryFigure13", bbox_inches="tight")
    plt.close(fig)


def run():
    """Computes the intermediate results."""
    run_vocabulary()
    run_baseline_counts()
    run_codes_256()
    run_summary()


def main():
    """Draws the figure or writes the table."""
    draw_supplementary_figure13()
