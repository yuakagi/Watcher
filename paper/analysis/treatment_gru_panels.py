"""Plotting helpers for the downstream treatment-order prediction"""

import pandas as pd
import matplotlib

matplotlib.use("Agg")
from watcher.utils.paletes import CUSTOM_PALETTES

REAL = CUSTOM_PALETTES["bg_gray"][4]
GENERATED = CUSTOM_PALETTES["ac_blue"][3]
KEY_BACKGROUND = CUSTOM_PALETTES["bg_tone"][0]
LABELS = {
    "antibacterial": "Antibacterials",
    "electrolyte_solution": "Isotonic crystalloids",
    "systemic_corticosteroid": "Systemic corticosteroids",
    "loop_diuretic": "Loop diuretics",
    "insulin": "Insulin",
    "anticoagulant": "Anticoagulants",
    "ffp": "FFP",
    "prbc": "PRBC",
    "pltc": "PLTC",
    "nsaid": "NSAIDs",
    "opioid": "Opioid analgesics",
    "antiemetic": "Antiemetics",
    "acid_suppressant": "Acid suppressants",
    "antipsychotic": "Antipsychotics",
    "vasopressor": "Vasopressors",
}


def _dots(ax, values, y, colour, shift, filled=True, marker="o"):
    """Draws estimates with their intervals."""
    est, low, high = (values[c].to_numpy(float) for c in ("estimate", "low", "high"))
    ax.errorbar(
        est,
        y + shift,
        xerr=[est - low, high - est],
        fmt=marker,
        ms=2.4,
        color=colour,
        elinewidth=0.7,
        capsize=0,
        mfc=colour if filled else "white",
        mew=0.7,
        zorder=3,
    )


def _pick(table: pd.DataFrame, groups: list, **kw) -> pd.DataFrame:
    """Gets the rows of one model and metric in the order of the groups."""
    sub = table
    for k, v in kw.items():
        sub = sub[sub[k] == v]
    return sub.set_index("group").loc[groups]
