"""Cohort numbers and sex-incompatible events"""

import os
import csv
import glob
import json
from datetime import timedelta
import numpy as np
import pandas as pd
from tqdm import tqdm
from watcher.general_params import watcher_config as config
from ..paths import MC_RUN, DATASET, TABLES, out_dir

ID_LISTS = os.path.join(DATASET, "references/data_split_params/patient_id_lists")
SEX_AUDIT = os.path.join(MC_RUN, "set_results/sex_plausibility_bootstrap_inputs.pkl")
DEPARTMENTS = {
    "medical": [
        "01",
        "03",
        "04",
        "05",
        "06",
        "07",
        "08",
        "34",
        "35",
        "41",
        "42",
        "45",
        "47",
        "48",
        "51",
        "52",
        "53",
        "54",
        "70",
        "71",
        "72",
        "73",
        "74",
        "75",
        "79",
    ],
    "surgical": [
        "10",
        "11",
        "12",
        "13",
        "14",
        "15",
        "16",
        "78",
        "7A",
        "7B",
        "7C",
        "80",
        "81",
        "82",
    ],
    "pediatrics": ["09", "17"],
    "obgyn": ["23", "24", "25"],
    "er": ["39"],
    "others": [
        "02",
        "18",
        "19",
        "20",
        "21",
        "22",
        "26",
        "27",
        "28",
        "30",
        "31",
        "33",
        "36",
        "37",
        "38",
        "40",
        "43",
        "44",
        "46",
        "49",
        "50",
        "76",
        "77",
        "83",
        "84",
        "85",
        "86",
        "87",
        "88",
        "8G",
        "8H",
        "8J",
        "8K",
        "90",
        "98",
        "9Z",
    ],
}
COHORTS = (
    ("train", "Training cohort"),
    ("validation", "Validation cohort"),
    ("test_adm", "Test admission cohort"),
)
TABLE4_SEED = 20260918
N_RESAMPLING = 2000
TABLE4_ROWS = [
    (
        "Pregnancy tests in male patients",
        "Urine hCG quantitative assay",
        "pregnancy_test_lab_in_male",
        "4F080000000101",
    ),
    (
        "Pregnancy tests in male patients",
        "Serum hCG quantitative assay",
        "pregnancy_test_lab_in_male",
        "4F080000002301",
    ),
    (
        "Pregnancy-related diagnoses in male patients (ICD-10 O00–O99)",
        "O03 Spontaneous abortion",
        "female_specific_icd_in_male",
        "O03",
    ),
    (
        "Pregnancy-related diagnoses in male patients (ICD-10 O00–O99)",
        "O04 Medical abortion",
        "female_specific_icd_in_male",
        "O04",
    ),
    (
        "Pregnancy-related diagnoses in male patients (ICD-10 O00–O99)",
        "O23 Infections of genitourinary tract in pregnancy",
        "female_specific_icd_in_male",
        "O23",
    ),
    (
        "Pregnancy-related diagnoses in male patients (ICD-10 O00–O99)",
        "O24 Diabetes mellitus in pregnancy",
        "female_specific_icd_in_male",
        "O24",
    ),
    (
        "Pregnancy-related diagnoses in male patients (ICD-10 O00–O99)",
        "O30 Multiple gestation",
        "female_specific_icd_in_male",
        "O30",
    ),
    (
        "Pregnancy-related diagnoses in male patients (ICD-10 O00–O99)",
        "O33 Maternal care for known or suspected disproportion",
        "female_specific_icd_in_male",
        "O33",
    ),
    (
        "Pregnancy-related diagnoses in male patients (ICD-10 O00–O99)",
        "O34 Maternal care for known or suspected abnormality of pelvic organs",
        "female_specific_icd_in_male",
        "O34",
    ),
    (
        "Pregnancy-related diagnoses in male patients (ICD-10 O00–O99)",
        "O35 Maternal care for known or suspected fetal abnormality and damage",
        "female_specific_icd_in_male",
        "O35",
    ),
    (
        "Pregnancy-related diagnoses in male patients (ICD-10 O00–O99)",
        "O36 Maternal care for other known or suspected fetal problems",
        "female_specific_icd_in_male",
        "O36",
    ),
    (
        "Pregnancy-related diagnoses in male patients (ICD-10 O00–O99)",
        "O42 Premature rupture of membranes",
        "female_specific_icd_in_male",
        "O42",
    ),
    (
        "Pregnancy-related diagnoses in male patients (ICD-10 O00–O99)",
        "O43 Placental disorders",
        "female_specific_icd_in_male",
        "O43",
    ),
    (
        "Pregnancy-related diagnoses in male patients (ICD-10 O00–O99)",
        "O68 Labour and delivery complicated by fetal stress",
        "female_specific_icd_in_male",
        "O68",
    ),
    (
        "Pregnancy-related diagnoses in male patients (ICD-10 O00–O99)",
        "O80 Single spontaneous delivery",
        "female_specific_icd_in_male",
        "O80",
    ),
    (
        "Pregnancy-related diagnoses in male patients (ICD-10 O00–O99)",
        "O99 Other maternal diseases",
        "female_specific_icd_in_male",
        "O99",
    ),
    (
        "Diseases of male genital organs in female patients (ICD-10 N40–N48)",
        "N40 Hyperplasia of prostate",
        "male_specific_icd_in_female",
        "N40",
    ),
    (
        "Diseases of male genital organs in female patients (ICD-10 N40–N48)",
        "N41 Inflammatory diseases of prostate",
        "male_specific_icd_in_female",
        "N41",
    ),
    (
        "Diseases of male genital organs in female patients (ICD-10 N40–N48)",
        "N43 Hydrocele and spermatocele",
        "male_specific_icd_in_female",
        "N43",
    ),
]


def _quantiles(values) -> str:
    """Formats the median and quartiles."""
    values = np.asarray(values)
    return (
        f"{np.median(values)} ({np.quantile(values, 0.25)}-{np.quantile(values, 0.75)})"
    )


def _cohort_stats(ids: dict, adm_df: pd.DataFrame) -> dict:
    """Collects the patient and admission statistics of each cohort."""
    stats, test_adm_ids = {}, []
    for flag in ["train", "validation", "test", "test_adm"]:
        sub = {
            "ages": [],
            "sexes": [],
            "tl_periods": [],
            "tl_lengths": [],
            "adm_days": [],
            "deaths": [],
            "depts": [],
        }
        cls = "test" if "test" in flag else flag
        use_ids = set(test_adm_ids) if flag == "test_adm" else set(ids[cls])
        files = sorted(
            glob.glob(
                os.path.join(DATASET, f"timeline_tables/labelled/labelled_{cls}_*.pkl")
            )
        )
        for path in tqdm(files, desc=flag):
            ldf = pd.read_pickle(path)
            ldf = ldf.loc[ldf[config.COL_PID].isin(use_ids)]
            if flag in ("train", "validation"):
                ldf = ldf.loc[ldf[config.COL_TRAIN_PERIOD] == 1]
            if ldf.empty:
                continue
            starts = ldf[config.COL_ROW_NO] == 0
            ends = ldf[config.COL_PID] != ldf[config.COL_PID].shift(-1, fill_value="")
            init = ldf.loc[starts, config.COL_TIMEDELTA].reset_index(drop=True)
            last = ldf.loc[ends, config.COL_TIMEDELTA].reset_index(drop=True)
            sub["ages"] += (init // timedelta(days=365.25)).tolist()
            sub["sexes"] += (
                (
                    ldf.loc[ldf[config.COL_ROW_NO] == 1, config.COL_ORIGINAL_VALUE]
                    == "[M]"
                )
                .astype(int)
                .tolist()
            )
            sub["tl_periods"] += (last - init).dt.days.tolist()
            sub["tl_lengths"] += ldf[config.COL_PID].value_counts().values.tolist()
            adm = ldf.loc[ldf[config.COL_ORIGINAL_VALUE] == "[ADM]"].reset_index(
                drop=True
            )
            dsc = ldf.loc[ldf[config.COL_ORIGINAL_VALUE] == "[DSC]"].reset_index(
                drop=True
            )
            dsc["disposition"] = (
                (
                    ldf.loc[
                        (ldf[config.COL_ORIGINAL_VALUE] == "[DSC]").shift(
                            1, fill_value=False
                        ),
                        config.COL_ORIGINAL_VALUE,
                    ]
                    == "[DSC_EXP]"
                )
                .astype(int)
                .values
            )
            adm["disposition"] = 0
            if dsc.size and adm.size:
                both = (
                    pd.concat([adm, dsc])
                    .reset_index(drop=True)
                    .sort_values([config.COL_PID, config.COL_TIMEDELTA])
                )
                both["next_event"] = both[config.COL_ORIGINAL_VALUE].shift(-1)
                both["next_patient"] = both[config.COL_PID].shift(-1)
                both["disposition"] = both["disposition"].shift(-1)
                both["time_discharged"] = both[config.COL_TIMEDELTA].shift(-1)
                both["test_period_discharge"] = both[config.COL_TEST_PERIOD].shift(-1)
                valid = (
                    (both[config.COL_ORIGINAL_VALUE] == "[ADM]")
                    & (both["next_event"] == "[DSC]")
                    & (both[config.COL_PID] == both["next_patient"])
                )
                admissions = pd.merge(
                    both.loc[valid], adm_df, on=config.COL_RECORD_ID, how="left"
                )
                sub["depts"] += (
                    admissions[config.COL_DEPT].astype(str).str.strip().tolist()
                )
                sub["deaths"] += admissions["disposition"].astype(int).tolist()
                sub["adm_days"] += (
                    admissions["time_discharged"] - admissions[config.COL_TIMEDELTA]
                ).dt.days.tolist()
                if flag == "test":
                    mask = (admissions[config.COL_TEST_PERIOD] == 1) & (
                        admissions["test_period_discharge"] == 1
                    )
                    test_adm_ids += (
                        admissions.loc[mask, config.COL_PID].unique().tolist()
                    )
        stats[flag] = sub
    return stats


def run_cohort_table():
    """Counts the patients, admissions and departments of each cohort."""
    with open(os.path.join(ID_LISTS, "included_patient_id_list.json")) as handle:
        ids = json.load(handle)
    adm_df = pd.concat(
        [
            pd.read_pickle(p)
            for p in sorted(
                glob.glob(
                    os.path.join(
                        DATASET,
                        "timeline_tables/intermediate_tables/cleaned/admission_records_*.pkl",
                    )
                )
            )
        ]
    )[[config.COL_RECORD_ID, config.COL_DEPT]]
    rows = []
    for flag, sub in _cohort_stats(ids, adm_df).items():
        ages = np.asarray(sub["ages"])
        depts = np.asarray(sub["depts"])
        dept_counts = {
            cat: (
                int(
                    sum(np.char.startswith(depts, p) for p in prefixes)
                    .astype(bool)
                    .sum()
                )
                if len(depts)
                else 0
            )
            for cat, prefixes in DEPARTMENTS.items()
        }
        rows.append(
            {
                "cohort": flag,
                "patients": int(len(ages)),
                "median_age": _quantiles(ages),
                "age_0_18": int((ages <= 18).sum()),
                "age_19_64": int(((ages >= 19) & (ages <= 64)).sum()),
                "age_65_plus": int((ages >= 65).sum()),
                "male": int(np.sum(sub["sexes"])),
                "female": int(len(sub["sexes"]) - np.sum(sub["sexes"])),
                "median_timeline_period_days": _quantiles(sub["tl_periods"]),
                "median_timeline_length": _quantiles(sub["tl_lengths"]),
                "total_admissions": int(len(sub["adm_days"])),
                "median_admission_days": (
                    _quantiles(sub["adm_days"]) if sub["adm_days"] else ""
                ),
                "deaths": int(sum(sub["deaths"])),
                **{f"dept_{k}": v for k, v in dept_counts.items()},
            }
        )
    pd.DataFrame(rows).to_csv(
        os.path.join(out_dir("cohort"), "cohort_table.csv"), index=False
    )
    print("cohort table written")


def _whole(x: float) -> str:
    """Rounds half up to a whole number with thousands separators."""
    return f"{int(np.floor(x + 0.5)):,}"


def _median_iqr(text: str) -> str:
    """Formats a stored median (quartile-quartile) as whole numbers."""
    median, rest = text.split(" (")
    low, high = rest.rstrip(")").split("-")
    return f"{_whole(float(median))} ({_whole(float(low))}–{_whole(float(high))})"


def make_supplementary_table2():
    """Writes the cohort characteristics in the layout of Supplementary Table 2."""
    t = pd.read_csv(os.path.join(out_dir("cohort"), "cohort_table.csv")).set_index(
        "cohort"
    )
    train, val, test = (t.loc[c] for c in ("train", "validation", "test"))
    cols = [c for c, _ in COHORTS]
    rows = [
        [""] + [f"{name} (n = {t.loc[c, 'patients']:,})" for c, name in COHORTS],
        [
            "",
            f"Development dataset (n = {train['patients'] + val['patients']:,})",
            "",
            f"Test dataset (n = {test['patients']:,})",
        ],
        [
            "Target period",
            "Jan 2011–Dec 2022",
            "Jan 2011–Dec 2022",
            "Jan 2023–Dec 2023",
        ],
        ["Age, median (years)"] + [_median_iqr(t.loc[c, "median_age"]) for c in cols],
    ]
    for label, key in (
        ("0–18", "age_0_18"),
        ("19–64", "age_19_64"),
        ("≥65", "age_65_plus"),
    ):
        rows.append([label] + [f"{t.loc[c, key]:,}" for c in cols])
    for label, key in (("Female", "female"), ("Male", "male")):
        rows.append(
            [label]
            + [
                f"{t.loc[c, key]:,} ({100 * t.loc[c, key] / t.loc[c, 'patients']:.1f}%)"
                for c in cols
            ]
        )
    rows += [
        ["Whole timeline, median duration (days)"]
        + [_median_iqr(t.loc[c, "median_timeline_period_days"]) for c in cols],
        ["Whole timeline, median length (number of entries)"]
        + [_median_iqr(t.loc[c, "median_timeline_length"]) for c in cols],
        ["Total admissions"] + [f"{t.loc[c, 'total_admissions']:,}" for c in cols],
        ["In-hospital deaths"]
        + [
            f"{t.loc[c, 'deaths']:,} ({100 * t.loc[c, 'deaths'] / t.loc[c, 'total_admissions']:.1f}%)"
            for c in cols
        ],
        ["Median hospitalized days"]
        + [_median_iqr(t.loc[c, "median_admission_days"]) for c in cols],
    ]
    for label, key in (
        ("Medical", "dept_medical"),
        ("Surgical", "dept_surgical"),
        ("Pediatric", "dept_pediatrics"),
        ("Obstetrics and gynecology", "dept_obgyn"),
        ("Critical and emergency care", "dept_er"),
        ("Others", "dept_others"),
    ):
        rows.append([label] + [f"{t.loc[c, key]:,}" for c in cols])
    with open(
        os.path.join(out_dir("cohort"), "SupplementaryTable02.csv"),
        "w",
        encoding="utf-8",
        newline="",
    ) as f:
        csv.writer(f).writerows(rows)
    print("SupplementaryTable02 written")


def make_supplementary_figure2_numbers():
    """Writes the six patient counts of Supplementary Figure 2b."""
    with open(os.path.join(ID_LISTS, "total_patient_id_list.json")) as f:
        total = json.load(f)
    with open(os.path.join(ID_LISTS, "included_patient_id_list.json")) as f:
        included = json.load(f)
    n_total = len(set().union(*[set(v) for v in total.values()]))
    n_included = len(set().union(*[set(v) for v in included.values()]))
    rows = [
        ("Patients", n_total),
        ("Excluded", n_total - n_included),
        ("Included", n_included),
        ("Test", len(included["test"])),
        ("Training", len(included["train"])),
        ("Validation", len(included["validation"])),
    ]
    pd.DataFrame(rows, columns=["box", "n"]).to_csv(
        os.path.join(out_dir("cohort"), "SupplementaryFigure2b_numbers.csv"),
        index=False,
    )
    print(", ".join(f"{box} {n:,}" for box, n in rows))


def run_sex_audit():
    """Resamples patients and one generated trajectory per window for each sex-incompatible code."""
    data = pd.read_pickle(SEX_AUDIT)
    real, sim = data["real_records"], data["sim_records"]
    real_codes, sim_codes = data["real_code_records"], data["sim_code_records"]
    windows = real["eval_window_id"].to_numpy()
    window_index = {w: i for i, w in enumerate(windows)}
    window_patient = pd.factorize(real["patient_number"])[0]
    n_patients = window_patient.max() + 1
    sim = sim.loc[sim["eval_window_id"].isin(window_index)]
    sim_window = sim["eval_window_id"].map(window_index).to_numpy()
    within = sim.groupby("eval_window_id").cumcount().to_numpy()
    n_traj = np.bincount(sim_window, minlength=len(windows))
    position = dict(zip(sim["trajectory_id"], within))
    rng = np.random.default_rng(TABLE4_SEED)
    draws = [rng.integers(0, n_patients, n_patients) for _ in range(N_RESAMPLING)]
    multiplicity = np.stack([np.bincount(d, minlength=n_patients) for d in draws])[
        :, window_patient
    ]
    picks = np.floor(
        rng.random((N_RESAMPLING, len(windows))) * np.maximum(n_traj, 1)
    ).astype(np.int64)
    rows = []
    for group, label, violation, code in TABLE4_ROWS:
        real_hits = real_codes.loc[
            (real_codes["violation_type"] == violation) & (real_codes["code"] == code),
            "eval_window_id",
        ].nunique()
        hits = sim_codes.loc[
            (sim_codes["violation_type"] == violation) & (sim_codes["code"] == code)
        ].drop_duplicates("trajectory_id")
        w = hits["eval_window_id"].map(window_index).to_numpy()
        k = hits["trajectory_id"].map(position).to_numpy()
        counts = ((picks[:, w] == k[None, :]) * multiplicity[:, w]).sum(axis=1)
        low, high = np.percentile(counts / multiplicity.sum(axis=1), [2.5, 97.5])
        rows.append(
            {
                "group": group,
                "row": label,
                "real_n": int(real_hits),
                "real_rate": real_hits / len(windows),
                "sim_rate_low": low,
                "sim_rate_high": high,
                "sim_n_low": int(round(low * len(windows))),
                "sim_n_high": int(round(high * len(windows))),
                "n_windows": len(windows),
            }
        )
    pd.DataFrame(rows).to_csv(
        os.path.join(out_dir("sex_audit"), "table4_rows.csv"), index=False
    )
    print(f"sex audit: {len(windows):,} windows, {n_patients:,} patients")


def make_supplementary_table4():
    """Writes the real counts and the simulated ranges of the sex-incompatible events."""
    t = pd.read_csv(os.path.join(out_dir("sex_audit"), "table4_rows.csv"))
    n = int(t["n_windows"].iloc[0])
    rows = [["Group", "Event", f"Real (n = {n:,})", f"Simulations (n = {n:,})"]]
    for _, r in t.iterrows():
        real = f"{r['real_n']} ({100 * r['real_rate']:.3f}%)" if r["real_n"] else "0"
        sim = (
            "0"
            if r["sim_n_high"] == 0
            else f"{r['sim_n_low']}–{r['sim_n_high']} "
            f"({100 * r['sim_rate_low']:.3f}–{100 * r['sim_rate_high']:.3f}%)"
        )
        rows.append([r["group"], r["row"], real, sim])
    path = os.path.join(TABLES, "SupplementaryTable04.csv")
    with open(path, "w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows(rows)
    print(f"SupplementaryTable04 -> {path}")


def run():
    """Computes the intermediate results."""
    run_cohort_table()
    run_sex_audit()
