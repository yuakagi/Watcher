"""Laboratory codes and baseline co-occurrence of the laboratory co-occurrence comparison (Fig. 4a and b)"""

import os
import pickle
import json
import numpy as np
import pandas as pd
from watcher.tasks.src.mc_all_admissions import get_baseline_distribution
from ..paths import MC_RUN, NOTEBOOK_DATA

N_BASELINE = 209854
MAX_HORIZON = 7
MIN_HORIZON = 1
HOUR_OF_SAMPLING = 12
MAX_WORKERS = 25
DATA_DIR = os.path.join(NOTEBOOK_DATA, "labs/data/cooc")
BASELINE_DATA_DIR = os.path.join(DATA_DIR, "baseline")
CODE_FILE = os.path.join(DATA_DIR, "lab_cooc_codes.json")
BASELINE_SAMPLING_TABLE_PATH = os.path.join(
    NOTEBOOK_DATA, "baseline/data/baseline_sampling_table.pkl"
)
COOC_DATA_SOURCE = os.path.join(MC_RUN, "set_results/adm_lab_cooc_debug.pkl")


def save_codes(data_path: str):
    """Saves the laboratory codes included in the co-occurrence evaluation."""
    with open(data_path, "rb") as f:
        data = pickle.load(f)
    codes = data["codes"]
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(CODE_FILE, "w") as f:
        json.dump(codes, f)


def _count_baseline_lab_cooc(horizon_data: pd.DataFrame, codes: list):
    """Flags the presence of each laboratory code in one baseline timeline."""
    sub_lab_counts = (
        horizon_data["original_value"]
        .value_counts()
        .reindex(codes, fill_value=0)
        .astype(bool)
        .values.astype(np.uint8)
    )
    return sub_lab_counts


def get_baseline_cooc(codes: list):
    """Flags the laboratory codes in the baseline timelines."""
    os.makedirs(BASELINE_DATA_DIR, exist_ok=True)
    if len(list(os.listdir(BASELINE_DATA_DIR))) > 0:
        return
    get_baseline_distribution(
        output_dir=BASELINE_DATA_DIR,
        sampling_table_path=BASELINE_SAMPLING_TABLE_PATH,
        n_samples=N_BASELINE,
        max_horizon=MAX_HORIZON,
        min_horizon=MIN_HORIZON,
        hour_of_sampling=HOUR_OF_SAMPLING,
        max_workers=MAX_WORKERS,
        fn=_count_baseline_lab_cooc,
        codes=codes,
    )


def run():
    """Saves the code list and draws the baseline co-occurrence."""
    save_codes(data_path=COOC_DATA_SOURCE)
    get_baseline_cooc(codes=json.load(open(CODE_FILE, "r")))
    print("laboratory co-occurrence baseline done")
