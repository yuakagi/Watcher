"""Code prevalence in real, generated and baseline timelines (Fig. 3a and b)"""

import os
import glob
import gc
from concurrent.futures import ProcessPoolExecutor, as_completed
from tempfile import TemporaryDirectory
import pickle
import json
from tqdm import tqdm
import numpy as np
import pandas as pd
import scipy
from scipy.stats import pearsonr
from watcher.tasks.src.mc_all_admissions import get_baseline_distribution
from ..paths import MC_RUN, NOTEBOOK_DATA

N_SIM = 256
N_BASELINE = 209854
N_REAL = 103579  # <- Set equal to the number of real future timelines
MAX_HORIZON = 7
MIN_HORIZON = 1
HOUR_OF_SAMPLING = 12
MAX_WORKERS = 25
DATA_DIR = os.path.join(NOTEBOOK_DATA, "codes/data/dimension_wise")
DX_MTX_FILE = os.path.join(DATA_DIR, "matrices/dx_mtx_data.pkl")
MED_MTX_FILE = os.path.join(DATA_DIR, "matrices/med_mtx_data.pkl")
LAB_MTX_FILE = os.path.join(DATA_DIR, "matrices/lab_mtx_data.pkl")
DATA_CHUNK_DIR = os.path.join(DATA_DIR, "code_count_chunks")
CODE_FILE = os.path.join(DATA_DIR, "dimension_wise_codes.json")
PLOT_DATA_FILE = os.path.join(DATA_DIR, "dimension_wise_plot_data.pkl")
BASELINE_DATA_DIR = os.path.join(DATA_DIR, "baseline")
BASELINE_FILE_PATTERN = os.path.join(
    BASELINE_DATA_DIR, "*_days_baseline_distribution.pkl"
)
CODE_COUNT_FILE = os.path.join(MC_RUN, "set_results/adm_code_counts_2.pkl")
BASELINE_SAMPLING_TABLE_PATH = os.path.join(
    NOTEBOOK_DATA, "baseline/data/baseline_sampling_table.pkl"
)


def r_squared(actual, predicted):
    """Computes the coefficient of determination."""
    ss_res = np.sum((actual - predicted) ** 2)
    ss_tot = np.sum((actual - np.mean(actual)) ** 2)
    return 1 - ss_res / ss_tot if ss_tot != 0 else np.nan


def mean_rel_abs_err(actual, predicted):
    """Computes the mean relative absolute error over nonzero real values."""
    mask = np.abs(actual) > 0
    abs_err = np.abs(actual[mask] - predicted[mask])
    rel_abs_err = abs_err / (np.abs(actual)[mask])
    return np.mean(rel_abs_err)


def _save_chunk(day, horizon_key, sim_or_ac, code_type, counts):
    """Saves the code counts of one day, horizon and source."""
    if "simulation" in sim_or_ac:
        path = os.path.join(DATA_CHUNK_DIR, f"sim_{day}_{horizon_key}_{code_type}.pkl")
    else:
        path = os.path.join(DATA_CHUNK_DIR, f"ac_{day}_{horizon_key}_{code_type}.pkl")
    with open(path, "wb") as f:
        pickle.dump(counts, f)


def make_chunks():
    """Splits the code counts from the evaluation into chunks and saves the code list."""
    os.makedirs(DATA_CHUNK_DIR, exist_ok=True)
    # Skip
    if len(os.listdir(DATA_CHUNK_DIR)):
        return
    # Load
    with open(CODE_COUNT_FILE, "rb") as f:
        data = pickle.load(f)
    # Save the selected codes separately
    with open(CODE_FILE, "w") as f:
        codes = {
            "diagnosis": data["target_dx_codes"],
            "drug": data["target_med_codes"],
            "lab": data["target_lab_codes"],
        }
        json.dump(codes, f)

    def _task_gen():
        for day, day_res in data.items():
            if isinstance(day_res, list):
                continue
            for horizon_key, hor_res in day_res.items():
                for sim_or_ac, sim_res in hor_res.items():
                    for code_type, counts in sim_res.items():
                        yield day, horizon_key, sim_or_ac, code_type, counts

    with ProcessPoolExecutor(max_workers=10) as executor:
        futures = [
            executor.submit(
                _save_chunk,
                day=day,
                horizon_key=horizon_key,
                sim_or_ac=sim_or_ac,
                code_type=code_type,
                counts=counts,
            )
            for day, horizon_key, sim_or_ac, code_type, counts in _task_gen()
        ]
        for fut in tqdm(as_completed(futures)):
            _ = fut.result()
            gc.collect()


def _collec_dict_subets(sim_file):
    """Reads the generated code counts of one chunk."""
    with open(sim_file, "rb") as f:
        sim_counts_list = pickle.load(f)
    sub_sim_data_lengths = []
    sub_all_sim_counts = []
    sub_all_sim_sub_total = []
    if sim_counts_list:
        for sc in sim_counts_list:
            sim_sub_total = sc["total"]
            sim_counts = sc["counts"]  # <- Sparse
            sub_sim_data_lengths.append(sim_counts.shape[0])
            sub_all_sim_counts.extend(sim_counts)
            sub_all_sim_sub_total.extend(sim_sub_total)
    return sub_sim_data_lengths, sub_all_sim_counts, sub_all_sim_sub_total


def create_clean_matrices():
    """Stacks the real and generated code counts into one matrix per horizon and code type."""
    os.makedirs(os.path.dirname(DX_MTX_FILE), exist_ok=True)
    for h in tqdm(range(1, MAX_HORIZON + 1)):
        for code_type, file_name in zip(
            ["diagnosis", "drug", "lab"], [DX_MTX_FILE, MED_MTX_FILE, LAB_MTX_FILE]
        ):
            horizon_key = f"{h}_days"
            saved_path = file_name.replace(".pkl", f"_{horizon_key}.pkl")
            if os.path.exists(saved_path):
                continue

            # Collect real code counts
            n_inf = 0
            ac_total_codes = 0
            all_ac_counts = []
            ac_files = glob.glob(
                os.path.join(DATA_CHUNK_DIR, f"ac_*_{horizon_key}_{code_type}.pkl")
            )
            for af in tqdm(ac_files):
                with open(af, "rb") as f:
                    actual_counts_list = pickle.load(f)
                if actual_counts_list:
                    for ac in actual_counts_list:
                        n_inf += 1
                        ac_total_codes += ac["total"][0]
                        all_ac_counts.append(ac["counts"])

            all_ac_counts = scipy.sparse.vstack(all_ac_counts)  # <- 2D, sparse
            ac_sum_total = all_ac_counts.sum(axis=0)
            all_ac_counts.data = np.clip(all_ac_counts.data, 0, 1)
            ac_sum_inf = all_ac_counts.sum(axis=0)
            # Sparse -> dense
            ac_sum_total = np.asarray(ac_sum_total).ravel()
            ac_sum_inf = np.asarray(ac_sum_inf).ravel()
            # Prevalence
            ac_prev_total = ac_sum_total / ac_total_codes
            ac_prev_inf = ac_sum_inf / n_inf
            del all_ac_counts
            ac_saved_data = {
                "ac_prev_total": ac_prev_total,
                "ac_prev_inf": ac_prev_inf,
            }

            # Collect generated code counts
            sim_data_lengths = []
            all_sim_counts = []
            all_sim_sub_total = []
            sim_files = glob.glob(
                os.path.join(DATA_CHUNK_DIR, f"sim_*_{horizon_key}_{code_type}.pkl")
            )
            with TemporaryDirectory(dir=".") as tempdir:
                with ProcessPoolExecutor(max_workers=15) as executor:
                    temp_file_pattern = "temp_all_sim_counts_*.pkl"
                    futures = [
                        executor.submit(_collec_dict_subets, sim_file)
                        for sim_file in sim_files
                    ]
                    n = 0
                    for fut in tqdm(as_completed(futures)):
                        n += 1
                        (
                            sub_sim_data_lengths,
                            sub_all_sim_counts,
                            sub_all_sim_sub_total,
                        ) = fut.result()
                        sim_data_lengths.extend(sub_sim_data_lengths)
                        all_sim_counts.extend(sub_all_sim_counts)
                        all_sim_sub_total.extend(sub_all_sim_sub_total)
                        if all_sim_counts:
                            temp_count_mtx = scipy.sparse.vstack(all_sim_counts)
                            temp_path = os.path.join(
                                tempdir, temp_file_pattern.replace("*", str(n))
                            )
                            with open(temp_path, "wb") as f:
                                pickle.dump(temp_count_mtx, f)
                            all_sim_counts = []
                # Load temp files
                all_sim_counts = None
                for temp_f in os.listdir(tempdir):
                    with open(os.path.join(tempdir, temp_f), "rb") as f:
                        temp_mtx = pickle.load(f)
                    if all_sim_counts is None:
                        all_sim_counts = temp_mtx
                    else:
                        all_sim_counts = scipy.sparse.vstack([all_sim_counts, temp_mtx])
            all_sim_sub_total = np.array(all_sim_sub_total)  # <- 1D
            sim_data_ends = np.cumsum(sim_data_lengths)
            sim_data_starts = sim_data_ends - np.array(sim_data_lengths)
            sim_data_range = sim_data_ends - sim_data_starts
            sim_saved_data = {
                "all_sim_counts": all_sim_counts,
                "all_sim_sub_total": all_sim_sub_total,
                "sim_data_starts": sim_data_starts,
                "sim_data_range": sim_data_range,
            }

            # Save
            saved_data = {"actual": ac_saved_data, "sim": sim_saved_data}
            with open(saved_path, "wb") as f:
                pickle.dump(saved_data, f)
            del all_sim_counts
            gc.collect()


def _count_baseline_codes(horizon_data: pd.DataFrame, codes: dict) -> list:
    """Counts the target codes in one baseline timeline."""
    sub_dx_counts = (
        horizon_data["original_value"]
        .value_counts()
        .reindex(codes["diagnosis"], fill_value=0)
        .astype(int)
        .values
    )
    sub_med_counts = (
        horizon_data["original_value"]
        .value_counts()
        .reindex(codes["drug"], fill_value=0)
        .astype(int)
        .values
    )
    sub_lab_counts = (
        horizon_data["original_value"]
        .value_counts()
        .reindex(codes["lab"], fill_value=0)
        .astype(int)
        .values
    )
    return [sub_dx_counts, sub_med_counts, sub_lab_counts]


def _clean_baseline_data(horizon: int):
    """Creates 2D arrays for diagnosis, drug and lab codes from the baseline data."""
    baseline_file = BASELINE_FILE_PATTERN.replace("*", str(horizon))
    with open(baseline_file, "rb") as f:
        counts = pickle.load(f)
    cleaned_counts = {"diagnosis": [], "drug": [], "lab": []}
    for count in counts:
        cleaned_counts["diagnosis"].append(count[0])
        cleaned_counts["drug"].append(count[1])
        cleaned_counts["lab"].append(count[2])
    for code_type, cleaned_data in cleaned_counts.items():
        cleaned_file = baseline_file.replace(".pkl", f"_{code_type}.pkl")
        with open(cleaned_file, "wb") as f:
            pickle.dump(np.stack(cleaned_data), f)
    # Remove the original file
    os.remove(baseline_file)


def get_baseline_prevalence():
    """Counts the target codes in the baseline timelines."""
    os.makedirs(BASELINE_DATA_DIR, exist_ok=True)
    if len(list(os.listdir(BASELINE_DATA_DIR))) > 0:
        return
    with open(CODE_FILE, "r") as f:
        codes = json.load(f)
    get_baseline_distribution(
        output_dir=BASELINE_DATA_DIR,
        sampling_table_path=BASELINE_SAMPLING_TABLE_PATH,
        n_samples=N_BASELINE,
        max_horizon=MAX_HORIZON,
        min_horizon=MIN_HORIZON,
        hour_of_sampling=HOUR_OF_SAMPLING,
        max_workers=MAX_WORKERS,
        fn=_count_baseline_codes,
        codes=codes,
    )
    # Finally, clean the data
    with ProcessPoolExecutor(max_workers=min(MAX_WORKERS, MAX_HORIZON)) as executor:
        futures = [
            executor.submit(_clean_baseline_data, horizon=h)
            for h in range(MIN_HORIZON, MAX_HORIZON + 1)
        ]
        for fut in tqdm(as_completed(futures)):
            _ = fut.result()


def prepare_dimension_wise_data():
    """Compares real prevalence with 256 generated sets and with baseline draws."""
    if os.path.exists(PLOT_DATA_FILE):
        return

    plot_data = {}

    def make_empirical_sampler(horizon: int, code_type: str):
        """Returns a function that samples n rows of the baseline counts (n_samples, n_codes)."""
        baseline_file = BASELINE_FILE_PATTERN.replace("*", str(horizon)).replace(
            ".pkl", f"_{code_type}.pkl"
        )
        with open(baseline_file, "rb") as f:
            counts = pickle.load(f)
        values = np.asarray(counts)

        def sampler(n):
            sampled_idx = np.random.choice(len(values), size=n, replace=True)
            sampled_counts = values[sampled_idx]
            return sampled_counts

        return sampler

    for horizon in range(MIN_HORIZON, MAX_HORIZON + 1):
        horizon_key = f"{horizon}_days"
        results = {"per_total": {}, "per_simulation": {}}
        code_types = ["diagnosis", "drug", "lab"]

        for code_type, f in zip(code_types, [DX_MTX_FILE, MED_MTX_FILE, LAB_MTX_FILE]):
            f_name = f.replace(".pkl", f"_{horizon_key}.pkl")
            with open(f_name, "rb") as f:
                mtx_data = pickle.load(f)
            empirical_sampler = make_empirical_sampler(horizon, code_type)
            # Real data
            ac_data = mtx_data["actual"]
            ac_prev_total = ac_data["ac_prev_total"]
            ac_prev_inf = ac_data["ac_prev_inf"]
            # Generated data
            sim_data = mtx_data["sim"]
            all_sim_counts = sim_data["all_sim_counts"]
            all_sim_sub_total = sim_data["all_sim_sub_total"]
            sim_data_starts = sim_data["sim_data_starts"]
            sim_data_range = sim_data["sim_data_range"]
            # Shuffle the generated timelines within each prompt
            all_shuffled_idx = []
            for sim_s, sim_r in zip(sim_data_starts, sim_data_range):
                original_idx = np.arange(sim_s, sim_s + sim_r)
                shuffle_idx = np.random.permutation(original_idx)
                all_shuffled_idx.extend(shuffle_idx.tolist())
            all_sim_counts = all_sim_counts.tolil()
            all_sim_sub_total = all_sim_sub_total[all_shuffled_idx]
            all_sim_counts = all_sim_counts[all_shuffled_idx, :]
            all_sim_counts = all_sim_counts.tocsr()
            # Others
            boot_prev_total, boot_prev_inf = [], []
            boot_prev_total_ctl, boot_prev_inf_ctl = [], []
            rs_total, rs_inf = [], []
            r2s_total, r2s_inf = [], []
            rs_total_ctl, rs_inf_ctl = [], []
            r2s_total_ctl, r2s_inf_ctl = [], []
            maes_total, maes_inf = [], []
            maes_total_ctl, maes_inf_ctl = [], []
            # Iteration over the 256 generated sets
            max_sim_idx = sim_data_starts + sim_data_range  # <- Exclusive
            for sim_no in tqdm(range(N_SIM)):
                sim_indexes = sim_data_starts + sim_no
                sim_out_of_bounds = sim_indexes >= max_sim_idx
                sim_indexes = sim_indexes[~sim_out_of_bounds]
                sim_total_codes = all_sim_sub_total[sim_indexes].sum()
                sim_sum_total = all_sim_counts[sim_indexes].sum(axis=0)
                sampled_counts = all_sim_counts[sim_indexes].copy()
                sampled_counts.data = np.clip(sampled_counts.data, 0, 1)
                n_sim_inf = sampled_counts.shape[0]
                sim_sum_inf = sampled_counts.sum(axis=0)
                sim_sum_total = np.asarray(sim_sum_total).ravel()
                sim_sum_inf = np.asarray(sim_sum_inf).ravel()
                # Baseline
                ctl_arr = empirical_sampler(n=N_REAL)
                ctl_total_codes = ctl_arr.sum(axis=0)
                ctl_sum_total = ctl_total_codes.sum()
                ctl_prev_total = ctl_total_codes / ctl_sum_total
                ctl_prev_inf = np.clip(ctl_arr, 0, 1).sum(axis=0) / N_REAL
                # Prevalences
                sim_prev_total = sim_sum_total / sim_total_codes
                sim_prev_inf = sim_sum_inf / n_sim_inf
                boot_prev_total.append(sim_prev_total)
                boot_prev_inf.append(sim_prev_inf)
                boot_prev_total_ctl.append(ctl_prev_total)
                boot_prev_inf_ctl.append(ctl_prev_inf)
                # Generated vs real
                r_total, _ = pearsonr(ac_prev_total, sim_prev_total)
                r_inf, _ = pearsonr(ac_prev_inf, sim_prev_inf)
                rs_total.append(r_total)
                rs_inf.append(r_inf)
                r2s_total.append(r_squared(ac_prev_total, sim_prev_total))
                r2s_inf.append(r_squared(ac_prev_inf, sim_prev_inf))
                maes_total.append(mean_rel_abs_err(ac_prev_total, sim_prev_total))
                maes_inf.append(mean_rel_abs_err(ac_prev_inf, sim_prev_inf))
                # Baseline vs real
                r_total_ctl, _ = pearsonr(ac_prev_total, ctl_prev_total)
                r_inf_ctl, _ = pearsonr(ac_prev_inf, ctl_prev_inf)
                rs_total_ctl.append(r_total_ctl)
                rs_inf_ctl.append(r_inf_ctl)
                r2s_total_ctl.append(r_squared(ac_prev_total, ctl_prev_total))
                r2s_inf_ctl.append(r_squared(ac_prev_inf, ctl_prev_inf))
                maes_total_ctl.append(mean_rel_abs_err(ac_prev_total, ctl_prev_total))
                maes_inf_ctl.append(mean_rel_abs_err(ac_prev_inf, ctl_prev_inf))

            # Summarize
            sim_prev_total = np.mean(np.array(boot_prev_total), axis=0)
            sim_prev_inf = np.mean(np.array(boot_prev_inf), axis=0)
            ctl_prev_total = np.mean(np.array(boot_prev_total_ctl), axis=0)
            ctl_prev_inf = np.mean(np.array(boot_prev_inf_ctl), axis=0)

            def _interval(values):
                return tuple(np.percentile(values, (50, 2.5, 97.5)))

            results["per_total"][code_type] = {
                "real": ac_prev_total,
                "synthetic": sim_prev_total,
                "control": ctl_prev_total,
                "r": _interval(rs_total),
                "r2": _interval(r2s_total),
                "mae": _interval(maes_total),
                "r_ctl": _interval(rs_total_ctl),
                "r2_ctl": _interval(r2s_total_ctl),
                "mae_ctl": _interval(maes_total_ctl),
            }
            results["per_simulation"][code_type] = {
                "real": ac_prev_inf,
                "synthetic": sim_prev_inf,
                "control": ctl_prev_inf,
                "r": _interval(rs_inf),
                "r2": _interval(r2s_inf),
                "mae": _interval(maes_inf),
                "r_ctl": _interval(rs_inf_ctl),
                "r2_ctl": _interval(r2s_inf_ctl),
                "mae_ctl": _interval(maes_inf_ctl),
            }
        plot_data[horizon_key] = results

    with open(PLOT_DATA_FILE, "wb") as f:
        pickle.dump(plot_data, f)


def run():
    """Builds the code prevalence data of Fig. 3a and b."""
    make_chunks()
    create_clean_matrices()
    get_baseline_prevalence()
    prepare_dimension_wise_data()
    print("code prevalence done")
