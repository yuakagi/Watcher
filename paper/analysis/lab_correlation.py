"""Correlations between laboratory results in real, generated and baseline timelines (Fig. 4c)"""

import os
import pickle
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from .lab_distribution import (
    BASELINE_FILE_PATTERN,
    CLEANED_DATA_PATTERN,
    CODE_LIST_PATH,
)
from ..paths import NOTEBOOK_DATA

N_REAL = 103579  # <- Set equal to the number of real future timelines
MAX_HORIZON = 7
MIN_HORIZON = 1
MAX_WORKERS = 25
MIN_CORR_PERIODS_FRAC = 0.005
MIN_MEASUREMENTS = 1
DATA_DIR = os.path.join(NOTEBOOK_DATA, "labs/data/corr")
PLOT_DATA_PATH = os.path.join(DATA_DIR, "lab_corr_plot_data.pkl")
PLOTTED_CODE_LIST_PATH = os.path.join(DATA_DIR, "corr_plotted_codess.json")


def r_squared(actual, predicted):
    """Computes the coefficient of determination."""
    ss_res = np.sum((actual - predicted) ** 2)
    ss_tot = np.sum((actual - np.mean(actual)) ** 2)
    return 1 - ss_res / ss_tot if ss_tot != 0 else np.nan


def flatten_upper_tri(matrix: np.ndarray):
    """Flattens the upper triangle without the diagonal and NaNs."""
    mask = ~np.tril(np.ones(matrix.shape, dtype=bool))
    flt = matrix[mask].flatten()
    flt = flt[~np.isnan(flt)]
    return flt


def _bootstrap_mask(
    sim_sample: pd.DataFrame,
    ctl_sample: pd.DataFrame,
    valid_codes: list[str],
    min_periods: int,
):
    """Finds the cells defined in both a generated set and a baseline draw."""
    scorr = (
        sim_sample[valid_codes].corr(method="pearson", min_periods=min_periods).values
    )
    ccorr = (
        ctl_sample[valid_codes].corr(method="pearson", min_periods=min_periods).values
    )
    sc_valid = ~np.isnan(scorr)
    cc_valid = ~np.isnan(ccorr)
    valid_mask = sc_valid & cc_valid
    return valid_mask


def _bootstrap_metrics(
    acorr: np.ndarray,
    sim_sample: pd.DataFrame,
    ctl_sample: pd.DataFrame,
    valid_codes: list[str],
    valid_mask: np.ndarray,
):
    """Compares the real correlations with one generated set and one baseline draw."""
    scorr = sim_sample[valid_codes].corr(method="pearson").values  # <- No min_periods
    ccorr = ctl_sample[valid_codes].corr(method="pearson").values  # <- No min_periods
    acorr[~valid_mask] = np.nan
    scorr[~valid_mask] = np.nan
    ccorr[~valid_mask] = np.nan
    # Real vs generated
    ac_flat = flatten_upper_tri(acorr)
    sim_flat = flatten_upper_tri(scorr)
    r2 = r_squared(ac_flat, sim_flat)
    r, _ = pearsonr(ac_flat, sim_flat)
    # Real vs baseline
    ctl_flat = flatten_upper_tri(ccorr)
    r2_ctl = r_squared(ac_flat, ctl_flat)
    r_ctl, _ = pearsonr(ac_flat, ctl_flat)
    return scorr, ccorr, r, r2, r_ctl, r2_ctl


def collect_plot_data_corr(
    code_list_path: str = CODE_LIST_PATH,
    saved_path: str = PLOT_DATA_PATH,
):
    """Compares real correlation matrices with 256 generated sets and with baseline draws."""
    if os.path.exists(saved_path):
        print("Plot data already exists at", saved_path)
        return

    def load_baseline_data(horizon: int):
        """Loads the baseline data for the given horizon."""
        baseline_file = BASELINE_FILE_PATTERN.replace("*", str(horizon))
        with open(baseline_file, "rb") as f:
            all_base_df = pickle.load(f)
        return all_base_df

    def sample_baseline_table(n: int, horizon: int, n_iter: int = 1):
        """Samples from the empirical distribution of the baseline data."""
        all_base_df = load_baseline_data(horizon)
        all_sample_numbers = all_base_df["sample_no"].unique()
        sampled_numbers_list = []
        for _ in range(n_iter):
            sample_numbers = np.random.choice(all_sample_numbers, size=n, replace=False)
            sampled_numbers_list.append(sample_numbers)
        return all_base_df, sampled_numbers_list

    plot_data = {}
    with open(code_list_path, "r") as f:
        selected_codes = json.load(f)

    valid_codes = None
    valid_mask = None
    min_periods = None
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
        ctl_df = load_baseline_data(horizon)  # <- All points for the first statistics
        # Counts
        n_ac_measurements = len(act_df)
        n_sim_measurements = len(sim_df)
        n_ctl_measurements = len(ctl_df)
        n_ac_records = int(np.sum(~np.isnan(act_df[selected_codes].values)))
        n_sim_records = int(np.sum(~np.isnan(sim_df[selected_codes].values)))
        n_ctl_records = int(np.sum(~np.isnan(ctl_df[selected_codes].values)))
        plot_data[horizon_key]["measurements"] = {
            "n_actual_measurements": n_ac_measurements,
            "n_sim_measurements": n_sim_measurements,
            "n_ctl_measurements": n_ctl_measurements,
            "n_actual_records": n_ac_records,
            "n_sim_records": n_sim_records,
            "n_ctl_records": n_ctl_records,
        }
        # Minimum number of paired observations, as a fraction of real measurements
        if min_periods is None:
            min_periods = int(np.ceil(MIN_CORR_PERIODS_FRAC * n_ac_measurements))
            print(f"Using {min_periods} as min periods for {horizon_key} horizon")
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
        # Real correlations
        acorr = act_df[valid_codes].corr(
            method="pearson", min_periods=min_periods
        )  # <- min_periods is used here
        acorr = acorr.values
        del act_df, ctl_df

        # NOTE: All baseline draws are made first so that both loops use the same draws
        all_base_df, sampled_numbers_list = sample_baseline_table(
            N_REAL, horizon, n_iter=len(sim_df["run_no"].unique())
        )

        def _task_gen_mask():
            for run_no, base_idx in zip(
                sim_df["run_no"].unique(), sampled_numbers_list
            ):
                sim_sample = sim_df[sim_df["run_no"] == run_no].copy()
                ctl_sample = all_base_df[all_base_df["sample_no"].isin(base_idx)].copy()
                yield sim_sample, ctl_sample, valid_codes, min_periods

        def _task_gen_metrics(valid_mask: np.ndarray):
            for run_no, base_idx in zip(
                sim_df["run_no"].unique(), sampled_numbers_list
            ):
                sim_sample = sim_df[sim_df["run_no"] == run_no].copy()
                ctl_sample = all_base_df[all_base_df["sample_no"].isin(base_idx)].copy()
                yield acorr, sim_sample, ctl_sample, valid_codes, valid_mask

        mean_sim_corr = None
        mean_ctl_corr = None
        r2s = []
        rs = []
        r2s_ctl = []
        rs_ctl = []
        # Common mask of cells defined in every set and draw
        if valid_mask is None:
            ac_valid = ~np.isnan(acorr)
            sc_ctl_valid = None
            with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
                futures = [
                    executor.submit(_bootstrap_mask, *task) for task in _task_gen_mask()
                ]
                for future in tqdm(
                    as_completed(futures),
                    total=len(sim_df["run_no"].unique()),
                    desc=f"Checking valid cells {horizon_key}",
                ):
                    sub_mask = future.result()
                    if sc_ctl_valid is None:
                        sc_ctl_valid = sub_mask
                    else:
                        sc_ctl_valid &= sub_mask
            valid_mask = ac_valid & sc_ctl_valid

        with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = [
                executor.submit(_bootstrap_metrics, *task)
                for task in _task_gen_metrics(valid_mask)
            ]
            n_done = 0
            for future in tqdm(
                as_completed(futures),
                total=len(sim_df["run_no"].unique()),
                desc=f"Bootstrapping {horizon_key}",
            ):
                scorr, ccorr, r, r2, r_ctl, r2_ctl = future.result()
                n_done += 1
                if mean_sim_corr is None:
                    mean_sim_corr = scorr
                else:
                    mean_sim_corr += (scorr - mean_sim_corr) / n_done
                if mean_ctl_corr is None:
                    mean_ctl_corr = ccorr
                else:
                    mean_ctl_corr += (ccorr - mean_ctl_corr) / n_done
                r2s.append(r2)
                rs.append(r)
                r2s_ctl.append(r2_ctl)
                rs_ctl.append(r_ctl)

        metrics = {
            "r": tuple(np.percentile(rs, (50, 2.5, 97.5))),
            "r2": tuple(np.percentile(r2s, (50, 2.5, 97.5))),
            "r_ctl": tuple(np.percentile(rs_ctl, (50, 2.5, 97.5))),
            "r2_ctl": tuple(np.percentile(r2s_ctl, (50, 2.5, 97.5))),
        }
        print("N codes plotted:", len(valid_codes))
        # Lower triangle only, within the common mask
        tri_mask = np.triu(np.ones_like(acorr, dtype=bool))
        ac_corr_matrix_plot = acorr.copy()
        ac_corr_matrix_plot[tri_mask | ~valid_mask] = np.nan
        sim_corr_matrix_plot = mean_sim_corr.copy()
        sim_corr_matrix_plot[tri_mask | ~valid_mask] = np.nan
        ctl_corr_matrix_plot = mean_ctl_corr.copy()
        ctl_corr_matrix_plot[tri_mask | ~valid_mask] = np.nan
        plot_data[horizon_key]["ac_corr_matrix_plot"] = ac_corr_matrix_plot
        plot_data[horizon_key]["sim_corr_matrix_plot"] = sim_corr_matrix_plot
        plot_data[horizon_key]["ctl_corr_matrix_plot"] = ctl_corr_matrix_plot
        plot_data[horizon_key]["codes_plotted"] = valid_codes
        plot_data[horizon_key]["metrics"] = metrics

    with open(saved_path, "wb") as f:
        pickle.dump(plot_data, f)
    print("Saved plot data to", saved_path)


def save_plotted_codes_separately(plot_data_path: str, output_path: str):
    """Saves the plotted codes of every horizon."""
    with open(plot_data_path, "rb") as f:
        all_plot_data = pickle.load(f)
    plotted_codes = {
        horizon_key: plot_data["codes_plotted"]
        for horizon_key, plot_data in all_plot_data.items()
    }
    with open(output_path, "w") as f:
        json.dump(plotted_codes, f, indent=4)


def run():
    """Builds the laboratory correlation data of Fig. 4c."""
    os.makedirs(DATA_DIR, exist_ok=True)
    collect_plot_data_corr(code_list_path=CODE_LIST_PATH, saved_path=PLOT_DATA_PATH)
    save_plotted_codes_separately(
        plot_data_path=PLOT_DATA_PATH, output_path=PLOTTED_CODE_LIST_PATH
    )
