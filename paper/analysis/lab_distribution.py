"""Distributions of numeric laboratory results in real, generated and baseline timelines (Fig. 4e and f)"""

import os
import gc
import glob
from concurrent.futures import ProcessPoolExecutor, as_completed
import warnings
import pickle
import json
from tqdm import tqdm
import numpy as np
from numba import njit
import pandas as pd
from scipy.stats import ks_2samp
from watcher.utils import extract_numeric_from_text
from watcher.tasks.src.mc_all_admissions import get_baseline_distribution
from ..paths import MC_RUN, NOTEBOOK_DATA

MIN_MEASUREMENTS = 1
N_SIM = 256
N_BASELINE = 209854
N_REAL = 103579  # <- Set equal to the number of real future timelines
MAX_HORIZON = 7
MIN_HORIZON = 1
HOUR_OF_SAMPLING = 12
MAX_WORKERS = 15
DATA_DIR = os.path.join(NOTEBOOK_DATA, "labs/data/dist")
CODE_LIST_PATH = os.path.join(DATA_DIR, "dist_code_list.json")
BASELINE_DATA_DIR = os.path.join(DATA_DIR, "baseline")
BASELINE_FILE_PATTERN = os.path.join(
    BASELINE_DATA_DIR, "*_days_baseline_distribution.pkl"
)
PLOT_DATA_PATH = os.path.join(DATA_DIR, "lab_dist_plot_data.pkl")
CLEANED_DATA_PATTERN = os.path.join(
    DATA_DIR, "cleaned_data", "lab_dist_<sim_or_act>_<horizon>_days.pkl"
)
DIST_DATA_SOURCE = os.path.join(MC_RUN, "set_results/lab_dist_results")
SOURCE_DATA_PATTERN = os.path.join(
    DIST_DATA_SOURCE, "**", "lab_dist_<sim_or_act>_<horizon>_days.pkl"
)
BASELINE_SAMPLING_TABLE_PATH = os.path.join(
    NOTEBOOK_DATA, "baseline/data/baseline_sampling_table.pkl"
)


def _batch_concat(df_list, codes):
    """Concatenates one batch of tables into an array."""
    arrays = []
    patient_ids = []
    for df in df_list:
        if "patient_id" in df.columns:
            patient_ids.extend(df["patient_id"].values)
        arrays.append(df[codes].values)
    del df_list
    arrays = np.concatenate(arrays, axis=0)
    return arrays, patient_ids


def batch_concat(dfs, batch_size=100, max_workers=10):
    """Concatenates many tables with the same columns in parallel batches."""
    codes = list(dfs[0].columns)
    has_pid = "patient_id" in codes
    if has_pid:
        # NOTE: patient_id is kept separately
        codes.remove("patient_id")

    def _gen(dfs, batch_size):
        while dfs:
            yield dfs[0:batch_size]
            dfs = dfs[batch_size:]

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(_batch_concat, batch, codes)
            for batch in _gen(dfs, batch_size)
        ]
        arrays = []
        patient_ids = []
        for future in tqdm(as_completed(futures)):
            sub_arrays, sub_patient_ids = future.result()
            arrays.append(sub_arrays)
            patient_ids.extend(sub_patient_ids)
            gc.collect()
    arrays = np.concatenate(arrays, axis=0)
    all_df = pd.DataFrame(arrays, columns=codes)
    if has_pid:
        all_df["patient_id"] = patient_ids
        all_df = all_df[["patient_id"] + codes]
    return all_df


@njit
def fast_histograms_normalized_2d_bins(mtx, bins_2d):
    """Computes a normalized histogram for every row with its own bin edges."""
    n_codes, n_samples = mtx.shape
    n_bins = bins_2d.shape[1] - 1  # <- Bin count per row
    hist = np.zeros((n_codes, n_bins), dtype=np.float64)
    for i in range(n_codes):
        row = mtx[i]
        bin_edges = bins_2d[i]
        for val in row:
            bin_idx = np.searchsorted(bin_edges, val, side="right") - 1
            if 0 <= bin_idx < n_bins:
                hist[i, bin_idx] += 1
        row_sum = hist[i].sum()
        if row_sum > 0:
            hist[i] /= row_sum
    return hist


def clean_source_data(concat_batch_size: int = 100):
    """Concatenates the real and generated laboratory tables from the evaluation."""
    with warnings.catch_warnings():
        # Suppress future warnings and dataframe fragmentation warnings
        warnings.simplefilter("ignore")
        selected_codes = None
        for horizon in tqdm(
            range(MIN_HORIZON, MAX_HORIZON + 1), total=MAX_HORIZON - MIN_HORIZON + 1
        ):
            sim_path = SOURCE_DATA_PATTERN.replace("<sim_or_act>", "sim").replace(
                "<horizon>", str(horizon)
            )
            act_path = SOURCE_DATA_PATTERN.replace("<sim_or_act>", "act").replace(
                "<horizon>", str(horizon)
            )
            sim_clean_path = CLEANED_DATA_PATTERN.replace(
                "<sim_or_act>", "sim"
            ).replace("<horizon>", str(horizon))
            act_clean_path = CLEANED_DATA_PATTERN.replace(
                "<sim_or_act>", "act"
            ).replace("<horizon>", str(horizon))

            # Real
            if os.path.exists(act_clean_path):
                print(
                    f"Skipping {horizon} days horizon for real data, already cleaned."
                )
            else:
                act_file = glob.glob(act_path, recursive=True)[
                    0
                ]  # <- Only one file per horizon
                with open(act_file, "rb") as f:
                    act_data = pd.read_pickle(f)
                print("Aggregating actual data for horizon", horizon)
                act_df = batch_concat(act_data, batch_size=concat_batch_size)
                act_df = act_df.reset_index(drop=True)
                act_df = act_df.drop("patient_id", axis=1)
                os.makedirs(os.path.dirname(act_clean_path), exist_ok=True)
                with open(act_clean_path, "wb") as f:
                    pickle.dump(act_df, f)
                del act_data, act_df

            # Generated
            if os.path.exists(sim_clean_path):
                print(
                    f"Skipping {horizon} days horizon for simulation data, already cleaned."
                )
            else:
                sim_file = glob.glob(sim_path, recursive=True)[
                    0
                ]  # <- Only one file per horizon
                with open(sim_file, "rb") as f:
                    sim_data = pd.read_pickle(f)
                lengths = [len(df) for df in sim_data]
                lengths = [0] + lengths
                cumsum_lengths = np.cumsum(lengths)
                cumsum_lengths = cumsum_lengths[:-1]
                print("Aggregating simulation data for horizon", horizon)
                sim_df = batch_concat(sim_data, batch_size=concat_batch_size)
                selected_codes = list(sim_df.columns)
                selected_codes.remove("patient_id")
                del sim_data  # <- This is large
                sim_df = sim_df.reset_index(drop=True)
                # Assign sample numbers
                sim_df["sample_no"] = pd.NA
                sim_df.loc[cumsum_lengths, "sample_no"] = np.arange(len(cumsum_lengths))
                sim_df["sample_no"] = sim_df["sample_no"].ffill()
                # Shuffle rows for resampling
                sim_df["random_no"] = np.random.rand(len(sim_df))
                sim_df = sim_df.sort_values(by=["sample_no", "random_no"])
                sim_df = sim_df.drop(columns=["random_no"])
                # NOTE: run_no starts from 1, so 1 is added to the factorized values
                sim_df["run_no"] = sim_df.groupby("sample_no")["patient_id"].transform(
                    lambda x: pd.factorize(x)[0] + 1
                )
                sim_df = sim_df[["run_no"] + selected_codes]
                sim_df = sim_df.sort_values(by=["run_no"]).reset_index(drop=True)
                # NOTE: sim_df has 'run_no' and the codes. Slice it by 'run_no' to get each run.
                os.makedirs(os.path.dirname(sim_clean_path), exist_ok=True)
                with open(sim_clean_path, "wb") as f:
                    pickle.dump(sim_df, f)
                print("Saved cleaned data for horizon", horizon)
                del sim_df
                gc.collect()

    # Save the code list
    if selected_codes is not None:
        with open(CODE_LIST_PATH, "w") as f:
            json.dump(selected_codes, f, indent=4)
        print("Saved code list to", CODE_LIST_PATH)


def _collect_pivot_tables_dist(lab_df: pd.DataFrame, codes: list[str]) -> pd.DataFrame:
    """Pivots the numeric results of one baseline timeline (rows: time points, columns: codes)."""
    lab_df = lab_df[
        ["patient_id", "timedelta", "original_value", "numeric", "type"]
    ].copy()
    # Filter and extract numeric values
    lab_df = lab_df[lab_df["type"] == 6]
    lab_df["result"] = lab_df["original_value"].shift(-1, fill_value=None).values
    lab_df["is_numeric"] = lab_df["numeric"].notna().shift(-1, fill_value=False)
    lab_df = lab_df[lab_df["is_numeric"]]
    # Filter codes
    code_mask = lab_df["original_value"].isin(codes)
    lab_df = lab_df[code_mask]
    lab_df = lab_df.rename(columns={"original_value": "code", "timedelta": "age"})
    lab_df = lab_df[["patient_id", "age", "code", "result"]]
    # Extract numeric values from text
    lab_df["numeric"] = extract_numeric_from_text(lab_df["result"])
    lab_df = lab_df.dropna(subset=["numeric"])
    # Remove duplicates per (patient_id, age, code)
    lab_df = lab_df.drop_duplicates(subset=["patient_id", "age", "code"])
    # Pivot to wide format
    pv = lab_df.pivot(index=["patient_id", "age"], columns="code", values="numeric")
    del lab_df
    pv = pv.reindex(columns=codes)
    pv = pv.reset_index(drop=False)
    pv = pv.drop("age", axis=1)
    # NOTE: For accurate resampling, at least one row must be present
    if pv.empty:
        empty_row = {col: np.nan for col in pv.columns}
        empty_row["patient_id"] = "dummy"
        pv = pd.DataFrame([empty_row])
    # float32 is sufficient for clinical laboratory data
    pv[codes] = pv[codes].astype(np.float32)
    gc.collect()
    return pv


def _clean_baseline_tables(
    concat_batch_size: int = 1000,
    codes: list[str] = None,
    max_workers: int = MAX_WORKERS,
):
    """Concatenates the baseline pivot tables of each horizon and numbers the samples."""
    if codes is None:
        codes = json.load(open(CODE_LIST_PATH, "r"))
    for file in glob.glob(BASELINE_FILE_PATTERN):
        print("Processing file:", file)
        with open(file, "rb") as f:
            pv_list = pickle.load(f)
        if isinstance(pv_list, pd.DataFrame):
            print(f"The file seems to be already cleaned. Skipping {file}.")
            continue
        lengths = [len(df) for df in pv_list]
        lengths = [0] + lengths
        cumsum_lengths = np.cumsum(lengths)
        cumsum_lengths = cumsum_lengths[:-1]
        ctl_df = batch_concat(
            pv_list, batch_size=concat_batch_size, max_workers=max_workers
        )
        ctl_df = ctl_df.reset_index(drop=True)
        # Assign sample numbers
        ctl_df["sample_no"] = pd.NA
        ctl_df.loc[cumsum_lengths, "sample_no"] = np.arange(len(cumsum_lengths))
        ctl_df["sample_no"] = ctl_df["sample_no"].ffill()
        ctl_df = ctl_df.drop(columns=["patient_id"])
        ctl_df = ctl_df[["sample_no"] + codes]
        ctl_df = ctl_df.sort_values(by=["sample_no"]).reset_index(drop=True)
        # NOTE: ctl_df has 'sample_no' and the codes. Resample it by 'sample_no'.
        with open(file, "wb") as f:
            pickle.dump(ctl_df, f)
        del pv_list, ctl_df


def get_baseline_pv_dist(concat_batch_size: int = 1000):
    """Collects the numeric results of the baseline timelines."""
    os.makedirs(BASELINE_DATA_DIR, exist_ok=True)
    if len(list(os.listdir(BASELINE_DATA_DIR))) > 0:
        return
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        codes = json.load(open(CODE_LIST_PATH, "r"))
        get_baseline_distribution(
            output_dir=BASELINE_DATA_DIR,
            sampling_table_path=BASELINE_SAMPLING_TABLE_PATH,
            n_samples=N_BASELINE,
            max_horizon=MAX_HORIZON,
            min_horizon=MIN_HORIZON,
            hour_of_sampling=HOUR_OF_SAMPLING,
            max_workers=MAX_WORKERS,
            fn=_collect_pivot_tables_dist,
            codes=codes,
        )
        print("Cleaning baseline pivot tables...")
        _clean_baseline_tables(concat_batch_size=concat_batch_size, codes=codes)


def _bootstrap(sim_sample, ctl_sample, valid_codes, bins, act_mtx):
    """Computes histograms and KS statistics for one generated set and one baseline draw."""
    sim_mtx = sim_sample[valid_codes].values.T
    ctl_mtx = ctl_sample[valid_codes].values.T
    sim_hist = fast_histograms_normalized_2d_bins(sim_mtx, bins)
    ctl_hist = fast_histograms_normalized_2d_bins(ctl_mtx, bins)
    ks_list = []
    ks_list_ctl = []
    for i in range(len(valid_codes)):
        ac_sample_i = act_mtx[i]
        sim_sample_i = sim_mtx[i]
        ctl_sample_i = ctl_mtx[i]
        ac_sample_i = ac_sample_i[~np.isnan(ac_sample_i)]
        sim_sample_i = sim_sample_i[~np.isnan(sim_sample_i)]
        ctl_sample_i = ctl_sample_i[~np.isnan(ctl_sample_i)]
        ks_stat, _ = ks_2samp(ac_sample_i, sim_sample_i)
        ks_list.append(ks_stat)
        ks_stat_ctl, _ = ks_2samp(ac_sample_i, ctl_sample_i)
        ks_list_ctl.append(ks_stat_ctl)
    return sim_hist, ctl_hist, ks_list, ks_list_ctl


def collect_plot_data_dist(
    code_list_path: str = CODE_LIST_PATH,
    saved_path: str = PLOT_DATA_PATH,
):
    """Compares real distributions with 256 generated sets and with baseline draws."""
    if os.path.exists(saved_path):
        return

    def make_empirical_sampler(horizon: int):
        """Returns a sampler function that draws from the empirical distribution."""
        baseline_file = BASELINE_FILE_PATTERN.replace("*", f"{horizon}")
        with open(baseline_file, "rb") as f:
            all_base_df = pickle.load(f)
        all_sample_numbers = all_base_df["sample_no"].unique()

        def sampler(n):
            sample_numbers = np.random.choice(all_sample_numbers, size=n, replace=False)
            sliced_df = all_base_df.loc[
                all_base_df["sample_no"].isin(sample_numbers)
            ].copy()
            return sliced_df

        return sampler

    plot_data = {}
    with open(code_list_path, "r") as f:
        selected_codes = json.load(f)

    valid_codes = None
    for horizon in range(MIN_HORIZON, MAX_HORIZON + 1):
        horizon_key = f"{horizon}_days"
        plot_data[horizon_key] = {}
        ac_path = CLEANED_DATA_PATTERN.replace("<sim_or_act>", "act").replace(
            "<horizon>", str(horizon)
        )
        act_df = pd.read_pickle(ac_path)
        sim_path = CLEANED_DATA_PATTERN.replace("<sim_or_act>", "sim").replace(
            "<horizon>", str(horizon)
        )
        sim_df = pd.read_pickle(sim_path)
        baseline_sampler = make_empirical_sampler(horizon)
        ctl_df = baseline_sampler(N_BASELINE)  # <- All points for the first statistics
        # Select valid codes
        if valid_codes is None:
            act_measurements_count = (
                act_df[selected_codes].notna().sum(axis=0).values >= MIN_MEASUREMENTS
            )
            sim_measurements_count = (
                sim_df[selected_codes].notna().sum(axis=0).values >= MIN_MEASUREMENTS
            )
            valid_code_mask = act_measurements_count & sim_measurements_count
            valid_codes = [
                code for code, valid in zip(selected_codes, valid_code_mask) if valid
            ]

        # Counts
        n_ac_measurements = len(act_df)
        n_sim_measurements = len(sim_df)
        n_ctl_measurements = len(ctl_df)
        n_ac_records = int(np.sum(~np.isnan(act_df[valid_codes].values)))
        n_sim_records = int(np.sum(~np.isnan(sim_df[valid_codes].values)))
        n_ctl_records = int(np.sum(~np.isnan(ctl_df[valid_codes].values)))
        print(
            f"{horizon_key}: {n_ac_measurements:,} real and {n_sim_measurements:,} "
            f"generated measurements; {n_ac_records:,} and {n_sim_records:,} records"
        )
        plot_data[horizon_key]["measurements"] = {
            "n_actual_measurements": n_ac_measurements,
            "n_sim_measurements": n_sim_measurements,
            "n_ctl_measurements": n_ctl_measurements,
            "n_actual_records": n_ac_records,
            "n_sim_records": n_sim_records,
            "n_ctl_records": n_ctl_records,
        }
        # Bin ranges
        ac_mins = np.nanmin(act_df[valid_codes].values, axis=0)
        ac_maxs = np.nanmax(act_df[valid_codes].values, axis=0)
        sim_mins = np.nanmin(sim_df[valid_codes].values, axis=0)
        sim_maxs = np.nanmax(sim_df[valid_codes].values, axis=0)
        ctl_mins = np.nanmin(ctl_df[valid_codes].values, axis=0)
        ctl_maxs = np.nanmax(ctl_df[valid_codes].values, axis=0)
        combined_mins = np.nanmin(np.stack([ac_mins, sim_mins, ctl_mins]), axis=0)
        combined_maxs = np.nanmax(np.stack([ac_maxs, sim_maxs, ctl_maxs]), axis=0)
        # NOTE: These bins are for the plots, not for the KS test
        n_codes = len(valid_codes)
        bins = np.array(
            [
                np.linspace(combined_mins[i], combined_maxs[i], 51)
                for i in range(n_codes)
            ]
        )
        act_mtx = act_df[valid_codes].values.T  # <- (n_codes, n_samples)
        ac_dist = fast_histograms_normalized_2d_bins(act_mtx, bins)
        del act_df, ctl_df

        mean_sim_dist = None
        mean_ctl_dist = None
        boot_ks = []
        boot_ks_ctl = []

        def _task_gen():
            for run_no in sim_df["run_no"].unique():
                sim_sample = sim_df[sim_df["run_no"] == run_no].copy()
                ctl_sample = baseline_sampler(N_REAL)
                yield sim_sample, ctl_sample, valid_codes, bins, act_mtx

        with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = [executor.submit(_bootstrap, *task) for task in _task_gen()]
            n_done = 0
            for future in tqdm(
                as_completed(futures),
                total=len(sim_df["run_no"].unique()),
                desc=f"Bootstrapping {horizon_key}",
            ):
                sim_hist, ctl_hist, ks_list, ks_list_ctl = future.result()
                n_done += 1
                if mean_sim_dist is None:
                    mean_sim_dist = sim_hist
                else:
                    mean_sim_dist += (sim_hist - mean_sim_dist) / n_done
                if mean_ctl_dist is None:
                    mean_ctl_dist = ctl_hist
                else:
                    mean_ctl_dist += (ctl_hist - mean_ctl_dist) / n_done
                boot_ks.append(ks_list)
                boot_ks_ctl.append(ks_list_ctl)

        plot_data[horizon_key]["ac_dist"] = ac_dist
        plot_data[horizon_key]["sim_dist"] = mean_sim_dist
        plot_data[horizon_key]["ctl_dist"] = mean_ctl_dist
        plot_data[horizon_key]["codes"] = valid_codes
        plot_data[horizon_key]["ks_low"] = np.percentile(boot_ks, 2.5, axis=0)
        plot_data[horizon_key]["ks_med"] = np.median(boot_ks, axis=0)
        plot_data[horizon_key]["ks_up"] = np.percentile(boot_ks, 97.5, axis=0)
        plot_data[horizon_key]["ks_ctl_low"] = np.percentile(boot_ks_ctl, 2.5, axis=0)
        plot_data[horizon_key]["ks_ctl_med"] = np.median(boot_ks_ctl, axis=0)
        plot_data[horizon_key]["ks_ctl_up"] = np.percentile(boot_ks_ctl, 97.5, axis=0)
        plot_data[horizon_key]["bins"] = bins
        # NOTE: The per-set values are kept for the comparisons
        plot_data[horizon_key]["boot_ks"] = boot_ks
        plot_data[horizon_key]["boot_ks_ctl"] = boot_ks_ctl

    with open(saved_path, "wb") as f:
        pickle.dump(plot_data, f)
    print("Saved plot data to", saved_path)


def run():
    """Builds the laboratory distribution data of Fig. 4e and f."""
    clean_source_data(concat_batch_size=1000)
    get_baseline_pv_dist()
    collect_plot_data_dist(code_list_path=CODE_LIST_PATH, saved_path=PLOT_DATA_PATH)
