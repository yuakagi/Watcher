"""Rule-based checks for clinically implausible event sequences

The rules here are the ones decidable from the sequence of tokens alone, so
they need no clinical code lists and no judgement about which codes are
incompatible with which patients. Each takes one trajectory and returns counts
and denominators; walking the patients and forming the rates is the caller's
job, as it is for the sex-specific audit in mc_adm_evaluations.

⚠️ Which window to pass is also the caller's decision, and it matters. The
   evaluation window is censored at discharge, so a post-discharge check run on
   the censored window returns no violations by construction. Those checks have
   to see the timeline before censoring.
"""

import numpy as np
import pandas as pd
from .general_ivds import GENERAL_IVDS
from ....general_params import watcher_config as config
from ....utils import extract_numeric_from_text

# ****************
# * Record types *
# ****************
T_DMG = config.RECORD_TYPE_NUMBERS[config.DMG]
T_ADM = config.RECORD_TYPE_NUMBERS[config.ADM]
T_DSC = config.RECORD_TYPE_NUMBERS[config.DSC]
T_PSC = config.RECORD_TYPE_NUMBERS[config.PSC_O]
T_INJ = config.RECORD_TYPE_NUMBERS[config.INJ_O]
T_LAB = config.RECORD_TYPE_NUMBERS[config.LAB_R]
T_EOT = config.RECORD_TYPE_NUMBERS[config.EOT]

ORDER_TYPES = (T_PSC, T_INJ, T_LAB)

# NOTE: Death is not a token of its own. It is the disposition carried in the
#       result column of a discharge row -- see DISCHARGE_STATUS_TOKENS.
DEATH_TOKEN = config.DISCHARGE_STATUS_TOKENS[0]

# **************************
# * Red-cell identities    *
# **************************
# An analyser computes these three from the other three, so in real data they
# hold to within rounding. Nothing tells the model about them, which is what
# makes them a check the model is not given the answer to.
#
# ⚠️ The factor depends on the unit the red-cell count is reported in. 1,000 is
#    right for 10^4/uL, which is the convention in Japanese laboratories; it
#    would be 10 for 10^6/uL. Confirm it against the unit strings in the data
#    before reporting an absolute rate. A wrong factor inflates the real and the
#    simulated rate alike, so the difference between them survives it, but the
#    rates themselves do not.
RED_CELL_IDENTITIES = (
    {
        "name": "mcv",
        "target": GENERAL_IVDS["whole blood mean corpuscular volume"],
        "numerator": GENERAL_IVDS["whole blood hematocrit"],
        "denominator": GENERAL_IVDS["whole blood red blood cell count"],
        "factor": 1000.0,
    },
    {
        "name": "mch",
        "target": GENERAL_IVDS["whole blood mean corpuscular hemoglobin"],
        "numerator": GENERAL_IVDS["whole blood hemoglobin"],
        "denominator": GENERAL_IVDS["whole blood red blood cell count"],
        "factor": 1000.0,
    },
    {
        "name": "mchc",
        "target": GENERAL_IVDS["whole blood mean corpuscular hemoglobin concentration"],
        "numerator": GENERAL_IVDS["whole blood hemoglobin"],
        "denominator": GENERAL_IVDS["whole blood hematocrit"],
        "factor": 100.0,
    },
)

# TODO: Two further identities were described but their codes are not in the
#       list above: the white-cell differential summing to 100, and estimated
#       GFR from creatinine, age and sex. Only the total white-cell count and
#       serum creatinine are present. Confirm against the data dictionary
#       whether the differential and the reported eGFR exist as codes, and
#       either add them here or drop them from what is claimed.


def empty_audit_record() -> dict:
    """Creates a record with every count at zero.

    Returns:
        dict: The shape every trajectory-level record takes.
    """
    record = {
        # Denominators.
        "n_events": 0,
        "n_orders": 0,
        "n_discharges": 0,
        "has_death": 0,
        # Rule 1: events after death.
        "n_events_after_death": 0,
        "has_event_after_death": 0,
        # Rule 2: orders or results outside an admission.
        "n_orders_outside_admission": 0,
        "has_order_outside_admission": 0,
        # Rule 3: discharge with no admission open.
        "n_discharges_without_admission": 0,
        "has_discharge_without_admission": 0,
    }
    for identity in RED_CELL_IDENTITIES:
        name = identity["name"]
        record[f"n_{name}_evaluable"] = 0
        record[f"n_{name}_violations"] = 0
        record[f"has_{name}_violation"] = 0
    return record


def audit_sequence(df: pd.DataFrame, initially_admitted: bool = True) -> dict:
    """Counts violations of the three sequence rules in one trajectory.

    The three are counted in one pass because they all depend on the same
    thing: how many admissions are open at each point.

    NOTE:
        ⚠️ End-of-timeline rows are skipped. They are structural rather than
        clinical, and counting them would put one violation on every trajectory
        that ends in a death.

    NOTE:
        Rows at the same time as the death are not counted. A specimen drawn at
        the moment of death is a real record, and the timestamps here are
        discretised, so an equal time carries no information about order.

    NOTE:
        ⚠️ A discharge followed by a new admission reopens the admission, and
        orders after that are legitimate. Counting everything after the first
        discharge would be wrong.

    Args:
        df (pd.DataFrame): One trajectory, with the standard columns.
        initially_admitted (bool): Whether an admission is already open at the
            first row. True for a generated window: the evaluation time is
            chosen so that the admission has begun and has not ended, so the
            window always starts inside one. Pass False when the prompt is
            concatenated in front, because then the admission row is present.

    Returns:
        dict: Counts and denominators, in the shape of empty_audit_record().
    """
    record = empty_audit_record()
    if df.empty:
        return record

    df = df.sort_values(config.COL_AGE, kind="stable")
    types = df[config.COL_TYPE].to_numpy()
    ages = df[config.COL_AGE].to_numpy()
    results = df[config.COL_RESULT].astype(str).to_numpy()

    open_admissions = 1 if initially_admitted else 0
    death_age = None

    for row_type, age, result in zip(types, ages, results):
        if row_type == T_EOT:
            continue  # <- structural, not a clinical event
        record["n_events"] += 1

        if (death_age is not None) and (age > death_age):
            record["n_events_after_death"] += 1

        if row_type == T_ADM:
            open_admissions += 1
        elif row_type == T_DSC:
            record["n_discharges"] += 1
            if open_admissions == 0:
                record["n_discharges_without_admission"] += 1
            else:
                open_admissions -= 1
            if (death_age is None) and (result == DEATH_TOKEN):
                death_age = age
        elif row_type in ORDER_TYPES:
            record["n_orders"] += 1
            if open_admissions == 0:
                record["n_orders_outside_admission"] += 1

    record["has_death"] = int(death_age is not None)
    for count_key, flag_key in (
        ("n_events_after_death", "has_event_after_death"),
        ("n_orders_outside_admission", "has_order_outside_admission"),
        ("n_discharges_without_admission", "has_discharge_without_admission"),
    ):
        record[flag_key] = int(record[count_key] > 0)
    return record


def red_cell_identity_deviations(df: pd.DataFrame) -> pd.DataFrame:
    """Gives the relative deviation from each red-cell identity, row by row.

    Only times at which all three values of an identity were recorded are
    evaluated. Qualitative results such as "(1+)" become NaN when the number is
    extracted and drop out on their own.

    Args:
        df (pd.DataFrame): One trajectory, with the standard columns.

    Returns:
        pd.DataFrame: Columns identity, age, observed, expected, deviation.
    """
    rows = []
    if df.empty:
        return pd.DataFrame(
            columns=["identity", config.COL_AGE, "observed", "expected", "deviation"]
        )

    labs = df.loc[df[config.COL_TYPE] == T_LAB].copy()
    if labs.empty:
        return pd.DataFrame(
            columns=["identity", config.COL_AGE, "observed", "expected", "deviation"]
        )
    labs["value"] = extract_numeric_from_text(labs[config.COL_RESULT].astype(str))
    labs = labs.dropna(subset=["value"])

    for identity in RED_CELL_IDENTITIES:
        wanted = (identity["target"], identity["numerator"], identity["denominator"])
        subset = labs.loc[labs[config.COL_CODE].isin(wanted)]
        for age, at_time in subset.groupby(config.COL_AGE):
            # NOTE: A code can repeat at one time. The last value is taken, so
            #       that a corrected result supersedes the one it corrects.
            by_code = at_time.groupby(config.COL_CODE)["value"].last()
            if not all(code in by_code.index for code in wanted):
                continue
            denominator = by_code[identity["denominator"]]
            if denominator == 0:
                continue  # <- no identity to check
            expected = by_code[identity["numerator"]] / denominator * identity["factor"]
            observed = by_code[identity["target"]]
            if expected == 0:
                continue
            rows.append(
                {
                    "identity": identity["name"],
                    config.COL_AGE: age,
                    "observed": float(observed),
                    "expected": float(expected),
                    "deviation": float(abs(observed - expected) / abs(expected)),
                }
            )
    return pd.DataFrame(
        rows,
        columns=["identity", config.COL_AGE, "observed", "expected", "deviation"],
    )


def audit_red_cell_identities(df: pd.DataFrame, tolerance: float = 0.05) -> dict:
    """Counts how often each red-cell identity is broken in one trajectory.

    NOTE:
        Laboratory values are generated from discretised percentile bins, so an
        exact identity is not attainable and a tolerance is unavoidable. The
        deviations themselves are available from
        red_cell_identity_deviations, and both should be reported: the
        distribution says how far off the values are, the rate says how often
        they are further off than a pre-specified amount.

    Args:
        df (pd.DataFrame): One trajectory, with the standard columns.
        tolerance (float): Relative deviation counted as a violation.

    Returns:
        dict: Counts, with the same keys empty_audit_record() carries.
    """
    if tolerance < 0:
        raise ValueError(f"tolerance must not be negative, got {tolerance}.")
    record = {}
    deviations = red_cell_identity_deviations(df)
    for identity in RED_CELL_IDENTITIES:
        name = identity["name"]
        mine = deviations.loc[deviations["identity"] == name, "deviation"]
        n_violations = int((mine > tolerance).sum())
        record[f"n_{name}_evaluable"] = int(mine.size)
        record[f"n_{name}_violations"] = n_violations
        record[f"has_{name}_violation"] = int(n_violations > 0)
    return record


def audit_trajectory(
    df: pd.DataFrame,
    initially_admitted: bool = True,
    tolerance: float = 0.05,
) -> dict:
    """Runs every rule in this module over one trajectory.

    Args:
        df (pd.DataFrame): One trajectory, with the standard columns.
        initially_admitted (bool): See audit_sequence.
        tolerance (float): See audit_red_cell_identities.

    Returns:
        dict: One flat record, in the shape of empty_audit_record().
    """
    record = audit_sequence(df, initially_admitted=initially_admitted)
    record.update(audit_red_cell_identities(df, tolerance=tolerance))
    return record
