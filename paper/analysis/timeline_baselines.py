"""Baseline distributions of timeline length and unique time points"""

import os
import pandas as pd
from watcher.tasks.src.mc_all_admissions import get_baseline_distribution
from ..paths import NOTEBOOK_DATA

N_BASELINE = 209854
MAX_HORIZON = 7
MIN_HORIZON = 1
HOUR_OF_SAMPLING = 12
MAX_WORKERS = 25
DATA_DIR = os.path.join(NOTEBOOK_DATA, "temporal/data")
BASELINE_SAMPLING_TABLE_PATH = os.path.join(
    NOTEBOOK_DATA, "baseline/data/baseline_sampling_table.pkl"
)


def _get_baseline_lengths(horizon_data: pd.DataFrame, **kwargs):
    """Counts the rows of one baseline timeline."""
    sampled_length = len(horizon_data)
    return sampled_length


def _get_baseline_ages(horizon_data: pd.DataFrame, **kwargs):
    """Counts the unique time points of one baseline timeline."""
    sampled_count = horizon_data["timedelta"].nunique()
    return sampled_count


def get_baseline(kind: str, fn):
    """Draws the baseline distribution of one quantity.

    Args:
        kind (str): 'length' or 'age'
        fn (Callable): Function applied to each baseline timeline
    """
    baseline_data_dir = os.path.join(DATA_DIR, kind, "baseline")
    os.makedirs(baseline_data_dir, exist_ok=True)
    if len(list(os.listdir(baseline_data_dir))) > 0:
        return
    get_baseline_distribution(
        output_dir=baseline_data_dir,
        sampling_table_path=BASELINE_SAMPLING_TABLE_PATH,
        n_samples=N_BASELINE,
        max_horizon=MAX_HORIZON,
        min_horizon=MIN_HORIZON,
        hour_of_sampling=HOUR_OF_SAMPLING,
        max_workers=MAX_WORKERS,
        fn=fn,
        kwargs={},
    )


def run():
    """Draws the length and time-point baselines."""
    get_baseline("length", _get_baseline_lengths)
    get_baseline("age", _get_baseline_ages)
    print("timeline baselines done")
