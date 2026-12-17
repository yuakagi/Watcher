"""Effect sizes for the next observed laboratory value at seven days"""

import os
import pandas as pd
from ..figures.supp_fig15 import HORIZON, _table
from ..paths import out_dir
from .next_lab_value import LAB_ERROR


def next_value_effects() -> pd.DataFrame:
    """Gets the paired MAE difference in IQR units and the relative reduction."""
    df = _table(pd.read_csv(LAB_ERROR))
    df = df.loc[df["horizon"] == HORIZON]  # <- Rows of Supplementary Fig. 15b
    df["relative_reduction"] = df["carry_minus_simulator"] / df["carry_error"]
    keep = [
        "label",
        "n_comparable",
        "n_patients_comparable",
        "model_error",
        "carry_error",
        "carry_minus_simulator",
        "carry_minus_simulator_ci_low",
        "carry_minus_simulator_ci_high",
        "relative_reduction",
    ]
    return df[keep].sort_values("carry_minus_simulator").reset_index(drop=True)


def run():
    """Computes the intermediate results."""
    df = next_value_effects()
    df.to_csv(
        os.path.join(out_dir("next_lab_value/effects"), "next_value_effects_7d.csv"),
        index=False,
    )
    for _, r in df.iloc[[0, -1]].iterrows():
        print(
            f"{r['label']}: {r['carry_minus_simulator']:.3f} IQR "
            f"(95% CI {r['carry_minus_simulator_ci_low']:.3f}-"
            f"{r['carry_minus_simulator_ci_high']:.3f}), "
            f"relative reduction {100 * r['relative_reduction']:.1f}%"
        )
    print(
        f"relative reduction {100 * df['relative_reduction'].min():.1f}-"
        f"{100 * df['relative_reduction'].max():.1f}%"
    )
    print(df.round(4).to_string(index=False))
