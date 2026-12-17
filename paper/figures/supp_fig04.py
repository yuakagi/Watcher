"""Supplementary Fig. 4: excerpts of a generated and the real timeline near discharge (the listings were laid out by hand from these outputs)"""

import os
import re
import pandas as pd
from watcher.general_params import watcher_config as config
from ..paths import FIGURES, example_dir

PROMPT_FILE = "admission0/day1.pkl"
SIMULATION = "simulation28"
GENERATED_FROM = pd.Timedelta("3 days 12:00:00")  # <- Excerpts near discharge
REAL_FROM = pd.Timedelta("3 days 00:00:00")
RECORD_TYPES = {
    2: "discharge event",
    3: "diagnosis",
    4: "drug order",
    5: "drug order",
    6: "laboratory test",
}
COLUMNS = ["Record type", "Patient age", "Code / token", "Entry name", "Value / status"]


def listing(df: pd.DataFrame) -> pd.DataFrame:
    """Converts timeline rows to the displayed columns."""
    df = df.copy()
    df[config.COL_TYPE] = df[config.COL_TYPE].map(RECORD_TYPES)
    df[config.COL_AGE] = df[config.COL_AGE].astype(str)
    # NOTE: Parentheses in catalog texts (e.g., '(with additive)') are dropped for display
    df[config.COL_TEXT] = df[config.COL_TEXT].map(
        lambda t: re.sub(r"\s?\([^)]*\)", "", t)
    )
    df[config.COL_RESULT] = df[config.COL_RESULT].fillna("").astype(str)
    df[config.COL_RESULT] = df[config.COL_RESULT].str.replace(
        " no_unit", "", regex=False
    )
    df[config.COL_RESULT] = df[config.COL_RESULT].replace(config.TOKEN_DESCRIPTIONS)
    df = df[
        [
            config.COL_TYPE,
            config.COL_AGE,
            config.COL_CODE,
            config.COL_TEXT,
            config.COL_RESULT,
        ]
    ]
    df.columns = COLUMNS
    return df


def generated_timeline() -> pd.DataFrame:
    """Loads the generated timeline of the example."""
    directory = example_dir("WATCHER_EXAMPLE_NEWBORN")
    df = pd.read_pickle(os.path.join(directory, PROMPT_FILE))
    df = df[df[config.COL_PID] == SIMULATION]
    return df


def real_timeline() -> pd.DataFrame:
    """Loads the real timeline of the example up to the discharge."""
    directory = example_dir("WATCHER_EXAMPLE_NEWBORN")
    df = pd.read_pickle(os.path.join(directory, "full_timeline.pkl"))
    with open(os.path.join(directory, "admission0/admission_info.pkl"), "rb") as f:
        discharge_age = pd.read_pickle(f)[1]
    df = df[df[config.COL_AGE] <= discharge_age]
    return df


def main():
    """Draws the figure or writes the table."""
    generated = generated_timeline()
    generated = generated[generated[config.COL_AGE] >= GENERATED_FROM]
    real = real_timeline()
    real = real[real[config.COL_AGE] >= REAL_FROM]
    for panel, df in (("a", generated), ("b", real)):
        df = listing(df)
        path = os.path.join(FIGURES, f"SupplementaryFigure04{panel}.csv")
        df.to_csv(path, index=False)
        print(f"{len(df)} rows -> {path}")
