"""Supplementary Table 3: laboratory tests in the correlation analysis (names as in the catalog; display names and WHO essential IVD marks were edited by hand)"""

import os
import pandas as pd
from ..analysis.fidelity_sets import plotted_codes
from ..paths import BLUEPRINT, TABLES


def main():
    """Draws the figure or writes the table."""
    catalog = pd.read_csv(os.path.join(BLUEPRINT, "catalogs/watcher_catalog.csv"))
    df = pd.DataFrame({"code": plotted_codes()})
    df = df.merge(
        catalog[["original_value", "text"]], left_on="code", right_on="original_value"
    )
    # NOTE: Catalog texts read "specimen,panel,test,"; the specimen loses the additive flag.
    parts = df["text"].str.split(",", expand=True)
    df["Specimen"] = parts[0].str.replace("(with additive)", "", regex=False)
    df["Test name"] = parts[1] + " (" + parts[2] + ")"
    df["Number"] = range(1, len(df) + 1)
    df = df.rename(columns={"code": "Code"})
    df = df[["Number", "Test name", "Specimen", "Code"]]
    path = os.path.join(TABLES, "SupplementaryTable03.csv")
    df.to_csv(path, index=False)
    print(f"{len(df)} tests -> {path}")
