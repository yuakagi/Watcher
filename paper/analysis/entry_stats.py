"""Cohort statistics and entry counts of the training timelines (Fig. 2a)"""

import os
import json
import glob
from datetime import timedelta
from tqdm import tqdm
import pandas as pd
from ..paths import ENTRY_STATS_DATASET, NOTEBOOKS

TABLES_DIR = os.path.join(ENTRY_STATS_DATASET, "timeline_tables")
LABELLED_PATTERN = "labelled/in_distribution/labelled_*.pkl"
INCLUDED_ID_PATH = os.path.join(
    ENTRY_STATS_DATASET,
    "references/data_split_params/in_distribution_patient_id_lists",
    "included_patient_id_list.json",
)
ADMISSION_RECORDS = os.path.join(
    TABLES_DIR, "intermediate_tables/cleaned/admission_records_UT.pkl"
)
STATS_FILE = os.path.join(NOTEBOOKS, "random_stats.json")


def collect_stats() -> dict:
    """Collects patient, timeline and admission statistics for every split.

    Returns:
        stats (dict): Statistics by split, with entry counts for the training split
    """
    adm_df = pd.read_pickle(ADMISSION_RECORDS)
    with open(INCLUDED_ID_PATH, "r") as f:
        all_ids = json.load(f)["UT"]

    stats = {}
    test_adm_ids = []
    for flag in ["train", "validation", "test", "test_adm"]:
        substats = {
            "ages": [],
            "sexes": [],
            "tl_periods": [],
            "tl_lengths": [],
            "adm_days": [],
            "deaths": [],
            "depts": [],
        }
        if flag == "train":
            substats["entry_details"] = {
                "time_progression": 0,
                "numeric": 0,
                "token": 0,
                "dx_code": 0,
                "med_code": 0,
                "lab_code": 0,
            }
        if "test" in flag:
            cls = "test"
        else:
            cls = flag
        # Get valid ids
        if flag == "test_adm":
            # NOTE: 'test_adm_ids' is created during flag == "test"
            ids = test_adm_ids
        else:
            ids = all_ids[cls].copy()
        # Find files
        labelled_files = glob.glob(
            os.path.join(TABLES_DIR, LABELLED_PATTERN.replace("*", f"{cls}_*"))
        )
        for lf in tqdm(labelled_files):
            ldf = pd.read_pickle(lf)
            # Filter by ids
            ldf = ldf.loc[ldf["patient_id"].isin(ids)]
            # Filter by time
            if flag in ["train", "validation"]:
                # Exclude test period
                ldf = ldf.loc[ldf["train_period"] == 1]
            # General
            tl_starts = ldf["row_number"] == 0
            tl_ends = ldf["patient_id"] != ldf["patient_id"].shift(-1, fill_value="")
            init_tds = ldf.loc[tl_starts, "timedelta"].reset_index(drop=True)
            end_tds = ldf.loc[tl_ends, "timedelta"].reset_index(drop=True)
            ages = (init_tds // timedelta(days=365.25)).tolist()
            sexes = (
                (ldf.loc[ldf["row_number"] == 1, "original_value"] == "[M]")
                .astype(int)
                .tolist()
            )
            tl_periods = (end_tds - init_tds).dt.days.tolist()
            tl_lengths = ldf["patient_id"].value_counts().values.tolist()
            # Admissions
            admissions = ldf.loc[(ldf["original_value"] == "[ADM]")].reset_index(
                drop=True
            )
            admissions["disposition"] = 0
            discharges = ldf.loc[(ldf["original_value"] == "[DSC]")].reset_index(
                drop=True
            )
            discharges["disposition"] = (
                (
                    ldf.loc[
                        (ldf["original_value"] == "[DSC]").shift(1, fill_value=False),
                        "original_value",
                    ]
                    == "[DSC_EXP]"
                )
                .astype(int)
                .values
            )
            # Add to the stats
            substats["ages"] += ages
            substats["sexes"] += sexes
            substats["tl_periods"] += tl_periods
            substats["tl_lengths"] += tl_lengths

            # Admission summary
            if discharges.size and admissions.size:
                # Create rows of complete admissions
                adm_and_dsc = pd.concat([admissions, discharges]).reset_index(drop=True)
                adm_and_dsc = adm_and_dsc.sort_values(
                    by=["patient_id", "timedelta"], ascending=True
                )
                adm_and_dsc["next_event"] = adm_and_dsc["original_value"].shift(-1)
                adm_and_dsc["next_patient"] = adm_and_dsc["patient_id"].shift(-1)
                adm_and_dsc["disposition"] = adm_and_dsc["disposition"].shift(-1)
                adm_and_dsc["time_discharged"] = adm_and_dsc["timedelta"].shift(-1)
                adm_and_dsc["test_period_discharge"] = adm_and_dsc["test_period"].shift(
                    -1
                )
                valid_rows = (adm_and_dsc["original_value"] == "[ADM]") & (
                    (adm_and_dsc["next_event"] == "[DSC]")
                    & (adm_and_dsc["patient_id"] == adm_and_dsc["next_patient"])
                )
                admissions = adm_and_dsc[valid_rows]
                admissions = pd.merge(
                    admissions,
                    adm_df[["unique_record_id", "department"]],
                    on="unique_record_id",
                    how="left",
                )
                adm_depts = admissions["department"].str.strip().tolist()
                adm_deaths = admissions["disposition"].astype(int).tolist()
                adm_days = (
                    admissions["time_discharged"] - admissions["timedelta"]
                ).dt.days.tolist()
                # Add to the stats
                substats["adm_days"] += adm_days
                substats["deaths"] += adm_deaths
                substats["depts"] += adm_depts

                if flag == "test":
                    # Prepare for test admission cohort
                    test_adm_mask = (admissions["test_period"] == 1) & (
                        admissions["test_period_discharge"] == 1
                    )
                    test_adm_ids += (
                        admissions.loc[test_adm_mask, "patient_id"].unique().tolist()
                    )

            # Collect stats for training data
            if flag == "train":
                # Time progression
                time_mask = ldf["years"].notna()
                dmg_time_mask = time_mask & (
                    ldf["row_number"] == 0
                )  # <- Not joining the model updates
                n_time = time_mask.sum() - dmg_time_mask.sum()
                # Numeric
                n_numeric = ldf["numeric"].notna().sum()
                # Mask for codes
                code_mask = ldf["c1"] != 0
                # Dx codes
                n_dx = (ldf["type"].isin([3]) & code_mask).sum()
                # Med codes
                n_med = (ldf["type"].isin([4, 5]) & code_mask).sum()
                # Lab codes
                n_lab = (ldf["type"].isin([6]) & code_mask).sum()
                # Others (tokens)
                n_tokens = (
                    len(ldf)
                    - (n_dx + n_med + n_lab + n_numeric + n_time)
                    - dmg_time_mask.sum()
                )
                # Write
                substats["entry_details"]["time_progression"] += int(n_time)
                substats["entry_details"]["numeric"] += int(n_numeric)
                substats["entry_details"]["dx_code"] += int(n_dx)
                substats["entry_details"]["med_code"] += int(n_med)
                substats["entry_details"]["lab_code"] += int(n_lab)
                substats["entry_details"]["token"] += int(n_tokens)

        stats[flag] = substats.copy()

    return stats


def run():
    """Writes the statistics read by Fig. 2a."""
    stats = collect_stats()
    with open(STATS_FILE, "w") as f:
        json.dump(stats, f)
    print(f"entry counts: {stats['train']['entry_details']}")
