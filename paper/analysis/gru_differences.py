"""Paired differences between the GRU trained on generated and on real timelines"""

import os
import pandas as pd
from .treatment_gru_panels import LABELS
from .treatment_gru import SUMMARY, N_BOOT
from ..paths import out_dir


def gru_differences() -> pd.DataFrame:
    """Gets AUROC and Brier of both sources and their difference with 95% CIs."""
    metrics = pd.read_csv(os.path.join(SUMMARY, "metrics.csv"))
    diffs = pd.read_csv(os.path.join(SUMMARY, "differences.csv"))
    diffs = diffs.loc[diffs["difference"] == "gru_gen - gru_real"]
    rows = []
    for group, label in LABELS.items():
        row = {"group": group, "label": label}
        for metric in ("auroc", "brier"):
            for model, name in (("gru_real", "real"), ("gru_gen", "generated")):
                m = metrics.loc[
                    (metrics["group"] == group)
                    & (metrics["model"] == model)
                    & (metrics["metric"] == metric)
                ].iloc[0]
                row[f"{metric}_{name}"] = m["estimate"]
            d = diffs.loc[(diffs["group"] == group) & (diffs["metric"] == metric)].iloc[
                0
            ]
            row[f"{metric}_difference"] = d["estimate"]
            row[f"{metric}_difference_low"] = d["low"]
            row[f"{metric}_difference_high"] = d["high"]
        rows.append(row)
    return pd.DataFrame(rows)


def run():
    """Computes the intermediate results."""
    df = gru_differences()
    out = out_dir("treatment_gru/differences")
    df.to_csv(os.path.join(out, "gru_paired_differences.csv"), index=False)
    for metric in ("auroc", "brier"):
        d = df[f"{metric}_difference"]
        excl = (df[f"{metric}_difference_low"] > 0) | (
            df[f"{metric}_difference_high"] < 0
        )
        print(
            f"{metric}: difference {d.min():.4g} to {d.max():.4g}, "
            f"CI excludes 0 in {int(excl.sum())}/{len(df)} groups "
            f"({N_BOOT} patient-level bootstrap replicates)"
        )
    print(df.round(5).to_string(index=False))
