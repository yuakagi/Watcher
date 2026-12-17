"""Patterns flagged as clear errors in the plausibility rating, counted in the training records"""

import os
import glob
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
from watcher.general_params import watcher_config as config
from ..paths import DATASET, MAX_WORKERS, out_dir

T_DX = config.RECORD_TYPE_NUMBERS[config.DX]
T_INJ = config.RECORD_TYPE_NUMBERS[config.INJ_O]
MEROPENEM = "J01DH02"
METOCLOPRAMIDE = "A03FA01"
PD_L1 = ("L01FF03", "L01FF04", "L01FF05")
PD_1 = ("L01FF01", "L01FF02", "L01FF06")
PROPHYLAXIS = ("J01DC09", "J01DB04")
FENTANYL = "N01AH01"
BULK = 50
SWITCH_DAYS = 9
READMISSION_DAYS = 14
COLS = [
    config.COL_PID,
    config.COL_RECORD_ID,
    config.COL_TYPE,
    config.COL_TIMESTAMP,
    config.COL_ORIGINAL_VALUE,
    config.COL_INCLUDED,
    config.COL_TRAIN_PERIOD,
]


def _stays(df: pd.DataFrame):
    """Gets admissions and discharges, with the status and the next admission of each discharge."""
    pid, ts, value = config.COL_PID, config.COL_TIMESTAMP, config.COL_ORIGINAL_VALUE
    adm = df.loc[df[value] == "[ADM]", [pid, ts]].sort_values(ts)
    dsc = df.loc[df[value] == "[DSC]", [pid, config.COL_RECORD_ID, ts]]
    dsc = dsc.drop_duplicates(config.COL_RECORD_ID).sort_values(ts)
    status = df.loc[df[value].isin(["[DSC_ALV]", "[DSC_EXP]"])]
    status = status.drop_duplicates(config.COL_RECORD_ID).set_index(
        config.COL_RECORD_ID
    )
    dsc["alive"] = dsc[config.COL_RECORD_ID].map(status[value]) == "[DSC_ALV]"
    dsc = pd.merge_asof(
        dsc,
        adm.rename(columns={ts: "next_adm"}),
        left_on=ts,
        right_on="next_adm",
        by=pid,
        direction="forward",
        allow_exact_matches=False,
    )
    return adm, dsc


def _locate(rows: pd.DataFrame, adm: pd.DataFrame, dsc: pd.DataFrame) -> pd.DataFrame:
    """Adds the last admission and the discharges around each row."""
    pid, ts = config.COL_PID, config.COL_TIMESTAMP
    rows = rows.sort_values(ts)
    rows = pd.merge_asof(
        rows,
        adm.rename(columns={ts: "last_adm"}),
        left_on=ts,
        right_on="last_adm",
        by=pid,
        direction="backward",
    )
    d = dsc[[pid, config.COL_RECORD_ID, ts, "alive", "next_adm"]]
    rows = pd.merge_asof(
        rows,
        d.rename(
            columns={
                ts: "last_dsc",
                config.COL_RECORD_ID: "last_dsc_id",
                "alive": "last_dsc_alive",
                "next_adm": "last_dsc_next_adm",
            }
        ),
        left_on=ts,
        right_on="last_dsc",
        by=pid,
        direction="backward",
        allow_exact_matches=False,
    )
    rows = pd.merge_asof(
        rows,
        d[[pid, config.COL_RECORD_ID, ts, "alive"]].rename(
            columns={
                ts: "next_dsc",
                config.COL_RECORD_ID: "next_dsc_id",
                "alive": "next_dsc_alive",
            }
        ),
        left_on=ts,
        right_on="next_dsc",
        by=pid,
        direction="forward",
    )
    rows["in_stay"] = rows["last_adm"].notna() & (
        rows["last_dsc"].isna() | (rows["last_adm"] > rows["last_dsc"])
    )
    return rows


def _count(path: str) -> dict:
    """Counts the flagged patterns in the records of one file used for training."""
    pid, ts, value = config.COL_PID, config.COL_TIMESTAMP, config.COL_ORIGINAL_VALUE
    df = pd.read_pickle(path)[COLS]
    df = df.loc[(df[config.COL_INCLUDED] == 1) & (df[config.COL_TRAIN_PERIOD] == 1)]
    df = df.loc[df[value].notna()]
    adm, dsc = _stays(df)
    out = {"patients": int(df[pid].nunique())}

    inj = _locate(df.loc[df[config.COL_TYPE] == T_INJ], adm, dsc)
    stay = inj.loc[inj["in_stay"] & inj["next_dsc_alive"].fillna(False).astype(bool)]
    days_before = (stay["next_dsc"].dt.normalize() - stay[ts].dt.normalize()).dt.days
    mero = stay.loc[stay[value] == MEROPENEM]
    mero_days = days_before.loc[mero.index]
    out["meropenem_stays"] = int(mero["next_dsc_id"].nunique())
    out["meropenem_stays_both_2_days_before_discharge"] = len(
        set(mero.loc[mero_days == 1, "next_dsc_id"])
        & set(mero.loc[mero_days == 2, "next_dsc_id"])
    )

    io = inj.loc[inj[value].isin(PD_L1 + PD_1), [pid, ts, value]]
    switched = set()
    for p, g in io.groupby(pid):
        first = g.loc[g[value].isin(PD_L1), ts]
        later = g.loc[g[value].isin(PD_1), ts]
        for t in first:
            gap = later - t
            if (
                (gap > pd.Timedelta(0)) & (gap <= pd.Timedelta(days=SWITCH_DAYS))
            ).any():
                switched.add(p)
    out["pd_l1_then_pd_1_patients"] = len(switched)

    size = inj.groupby([pid, ts, value]).size()
    meto = size.xs(METOCLOPRAMIDE, level=value)
    out["metoclopramide_bulk_patients"] = int(
        meto[meto >= BULK].index.get_level_values(0).nunique()
    )

    after = inj.loc[~inj["in_stay"] & inj["last_dsc_alive"].fillna(False).astype(bool)]
    after = after.assign(
        readmitted=after["last_dsc_next_adm"].notna()
        & (
            after["last_dsc_next_adm"] - after[ts]
            <= pd.Timedelta(days=READMISSION_DAYS)
        )
    )
    sets = after.groupby(["last_dsc_id", ts]).agg(
        codes=(value, set), readmitted=("readmitted", "first")
    )
    periop = sets.loc[
        sets["codes"].map(lambda c: bool(c & set(PROPHYLAXIS)) and FENTANYL in c)
    ]
    out["perioperative_after_discharge"] = int(
        periop.index.get_level_values(0).nunique()
    )
    out["perioperative_after_discharge_readmitted"] = int(
        periop.loc[periop["readmitted"]].index.get_level_values(0).nunique()
    )

    dx = df.loc[(df[config.COL_TYPE] == T_DX) & ~df[value].str.startswith("[")]
    dx = dx.loc[~dx[value].str.endswith("(prov.)")]
    times = dx.groupby([pid, dx[ts].dt.normalize(), value])[ts].nunique()
    out["same_diagnosis_twice_one_day_patients"] = int(
        times[times >= 2].index.get_level_values(0).nunique()
    )
    return out


def run():
    """Computes the intermediate results."""
    paths = sorted(
        glob.glob(
            os.path.join(DATASET, "timeline_tables/labelled/labelled_train_*.pkl")
        )
    )
    with ProcessPoolExecutor(max_workers=min(MAX_WORKERS, 6)) as executor:
        parts = list(executor.map(_count, paths))
    total = pd.DataFrame(parts).sum()
    total.rename("count").to_csv(
        os.path.join(out_dir("plausibility/training_patterns"), "flagged_patterns.csv")
    )
    print(total.to_string())
