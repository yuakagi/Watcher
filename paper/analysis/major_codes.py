"""Major codes: the most frequent codes covering 90% of training records"""

import os
import pandas as pd
from watcher.general_params import watcher_config as config
from watcher.general_params.watcher_settings import BaseSettingsManager, get_settings
from ..paths import DATASET, out_dir

CATEGORIES = (
    ("DX_CODE_COUNTS_PTH", "diagnosis"),
    ("MED_CODE_COUNTS_PTH", "medication"),
    ("LAB_CODE_COUNTS_PTH", "laboratory"),
)


def build_major_codes(coverage: float = 90):
    """Writes the major codes of each category."""
    out = out_dir("major_codes")
    sm = BaseSettingsManager(dataset_dir=DATASET, debug=False, debug_chunks=10)
    sm.write()
    try:
        dtype = {"original_value": str, "train_ID_and_train_period": int}
        for key, name in CATEGORIES:
            df = pd.read_csv(get_settings(key), usecols=list(dtype), dtype=dtype)
            df = df.rename(
                columns={
                    "original_value": config.COL_ITEM_CODE,
                    "train_ID_and_train_period": "count",
                }
            )
            df = df.sort_values("count", ascending=False).copy()
            df["cs"] = df["count"].cumsum()
            selected = df[df["cs"] <= df["count"].sum() * coverage / 100]
            selected = selected[config.COL_ITEM_CODE].unique().tolist()
            with open(os.path.join(out, f"major_{name}.txt"), "w") as f:
                f.write("\n".join(selected) + "\n")
            print(f"{name}: {len(selected)} codes")
    finally:
        sm.delete()


def major_codes(name: str) -> list:
    """Reads the major codes of one category."""
    path = os.path.join(out_dir("major_codes"), f"major_{name}.txt")
    if not os.path.exists(path):
        build_major_codes()
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]
