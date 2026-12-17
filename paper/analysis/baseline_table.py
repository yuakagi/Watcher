"""Sampling table of the baseline timelines (inpatient days of 2022 in the training records)"""

import os
import pandas as pd
from watcher.tasks.src.mc_all_admissions import create_baseline_sampling_table
from ..paths import DATASET, NOTEBOOK_DATA

DATA_DIR = os.path.join(NOTEBOOK_DATA, "baseline/data")
MAX_WORKERS = 20
HOUR_OF_SAMPLING = 12  # <- 12 for 12:00, 0 for 00:00
MAX_DAYS = 29  # <- 29 for the 30th day, be careful with this value
MIN_DAYS = 0  # <- 0 for the 1st day
TRAIN_ONLY = True
PERIOD_START = "2022/01/01"
PERIOD_END = "2022/12/31"
TRAIN_DATA_DIR = os.path.join(DATASET, "timeline_tables/labelled")
SAMPLING_TABLE_FILE = os.path.join(DATA_DIR, "baseline_sampling_table.pkl")


def run():
    """Creates the sampling table used by every baseline."""
    if not os.path.exists(SAMPLING_TABLE_FILE):
        create_baseline_sampling_table(
            tables_dir=TRAIN_DATA_DIR,
            saved_dir=DATA_DIR,
            hour_of_sampling=HOUR_OF_SAMPLING,
            max_workers=MAX_WORKERS,
            max_days=MAX_DAYS,
            min_days=MIN_DAYS,
            train_only=TRAIN_ONLY,
            period_start=PERIOD_START,
            period_end=PERIOD_END,
        )
    print(f"baseline sampling table: {len(pd.read_pickle(SAMPLING_TABLE_FILE)):,} days")
