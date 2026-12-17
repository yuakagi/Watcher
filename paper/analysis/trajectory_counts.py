"""Generated trajectories per prompt, empty ones included"""

import os
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
from watcher.general_params import watcher_config as config
from ..paths import MC, MAX_WORKERS, out_dir

COUNTS = os.path.join(out_dir("trajectory_counts"), "trajectory_counts.pkl")


def _count_shard(shard: str) -> list:
    rows = []
    for patient in sorted(os.listdir(os.path.join(MC, shard))):
        pdir = os.path.join(MC, shard, patient)
        for adm in sorted(d for d in os.listdir(pdir) if d.startswith("admission")):
            adir = os.path.join(pdir, adm)
            for day_file in sorted(
                f
                for f in os.listdir(adir)
                if f.startswith("day") and f.endswith(".pkl")
            ):
                sim = pd.read_pickle(os.path.join(adir, day_file))
                pid = sim[config.COL_PID]
                rows.append(
                    {
                        "shard": shard,
                        "patient_number": patient,
                        "admission_id": adm,
                        "day_index": int(day_file[3:-4]),
                        "n_all": int(pid.nunique()),
                        "n_nonempty": int(pid[sim[config.COL_TYPE] != 0].nunique()),
                    }
                )
    return rows


def build_trajectory_counts():
    """Counts the trajectories of every prompt."""
    rows = []
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        for part in executor.map(_count_shard, sorted(os.listdir(MC))):
            rows += part
    table = pd.DataFrame(rows)
    table["eval_window_id"] = (
        table["patient_number"]
        + "::"
        + table["admission_id"]
        + "::day"
        + table["day_index"].astype(str)
    )
    table.to_pickle(COUNTS)
    print(f"prompts {len(table):,}; trajectories {table.n_all.sum():,}")


def trajectory_counts() -> dict:
    """(patient, admission, day) -> trajectories of the prompt."""
    if not os.path.exists(COUNTS):
        build_trajectory_counts()
    table = pd.read_pickle(COUNTS)
    return {
        (r.patient_number, r.admission_id, int(r.day_index)): int(r.n_all)
        for r in table.itertuples()
    }
