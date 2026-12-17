"""Negative control: the GRU trained on timelines assembled from independently drawn 6-hour steps"""

import os
import glob
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from . import treatment_gru
from .treatment_gru import N_FOLDS, N_GROUPS, N_STEPS, GROUP_NAMES, SPLIT_SEED
from ..paths import MAX_WORKERS
from . import gru_attributions
from ..paths import out_dir

OUT = out_dir("treatment_gru/negative_control")
SEEDS = (0, 1, 2)
DEVICES = gru_attributions.DEVICES
SHUFFLE_OFFSET = 5


def shuffled(real: dict, train_s: np.ndarray, rng) -> dict:
    """Assembles training timelines whose steps, demographics and labels come from different examples."""
    m = train_s.size
    src = [rng.permutation(train_s) for _ in range(N_STEPS)]
    static_src = rng.permutation(train_s)
    label_src = rng.permutation(train_s)
    out = {
        "value": np.stack([real["value"][src[s], s] for s in range(N_STEPS)], axis=1),
        "text": np.stack([real["text"][src[s], s] for s in range(N_STEPS)], axis=1),
        "lab_hours": np.stack(
            [real["lab_hours"][src[s], s] for s in range(N_STEPS)], axis=1
        ),
        "static": real["static"][static_src],
        "label": real["label"][label_src],
        "eligible": real["eligible"][label_src],
    }
    bags = np.stack([src[s] * N_STEPS + s for s in range(N_STEPS)], axis=1).ravel()
    ptr, ci = real["code_ptr"], real["code_idx"]
    starts, ends = ptr[bags], ptr[bags + 1]
    lengths = ends - starts
    out["code_ptr"] = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    offsets = out["code_ptr"][:-1]
    flat = np.repeat(starts - offsets, lengths) + np.arange(lengths.sum())
    out["code_idx"] = ci[flat]
    assert out["code_ptr"].size == m * N_STEPS + 1
    return out


def _pred_path(fold: int, seed: int) -> str:
    """Names the held-out predictions of one negative-control GRU."""
    return os.path.join(OUT, f"pred_f{fold}_neg_gru_s{seed}.npz")


def _task(args):
    """Trains one negative-control GRU and predicts the real held-out examples."""
    fold, seed, device, state = args
    real = state["data"]["real"]
    train_s = gru_attributions.split(state, fold, "real")["train_s"]
    rng = np.random.default_rng(SPLIT_SEED + 1000 * fold + 10 * seed + SHUFFLE_OFFSET)
    data = shuffled(real, train_s, rng)
    res = gru_attributions.train(
        state,
        fold,
        "real",
        seed,
        device,
        train_data=data,
        train_ids=np.arange(train_s.size),
    )
    np.savez_compressed(
        _pred_path(fold, seed),
        index=res["test_r"],
        prob=res["pred"],
        best=res["best"],
        epochs=res["epochs"],
    )
    print(
        f"negative control f{fold} s{seed}: {res['epochs']} epochs, tuning loss {res['best']:.5f}",
        flush=True,
    )


def _worker(args):
    """Runs a list of tasks on one device."""
    tasks, device = args
    state = gru_attributions.load_features()
    for t in tasks:
        _task((*t, device, state))


def run_negative_train():
    """Trains the negative-control GRU for every fold and seed."""
    tasks = [
        (f, seed)
        for f in range(N_FOLDS)
        for seed in SEEDS
        if not os.path.exists(_pred_path(f, seed))
    ]
    per_device = [tasks[i :: len(DEVICES)] for i in range(len(DEVICES))]
    with mp.get_context("spawn").Pool(len(DEVICES)) as pool:
        pool.map(_worker, list(zip(per_device, DEVICES)))


def run_negative_summary():
    """Summarises the negative control against the constant and the real-trained GRU."""
    real, pred, const = treatment_gru._load_predictions()
    n = len(real["patient"])
    neg = {}
    for seed in SEEDS:
        arr = np.full((n, N_GROUPS), np.nan, dtype=np.float32)
        for path in glob.glob(os.path.join(OUT, f"pred_f*_neg_gru_s{seed}.npz")):
            z = np.load(path)
            arr[z["index"]] = z["prob"]
        neg[seed] = arr
    w, index = treatment_gru._boot_weights(real["patient"])
    keys = [("real", s) for s in treatment_gru.SEEDS] + [("neg", s) for s in SEEDS]
    preds = {
        **{k: pred[k] for k in keys if k[0] == "real"},
        **{("neg", s): neg[s] for s in SEEDS},
    }
    rows, diffs = [], []
    for g, name in enumerate(GROUP_NAMES):
        el = real["eligible"][:, g]
        y = real["label"][:, g].astype(float)
        sel = np.flatnonzero(el)
        brier = {
            k: treatment_gru._brier_all(preds[k][:, g], y, el, w, index) for k in keys
        }
        brier_const = treatment_gru._brier_all(const[:, g], y, el, w, index)
        treatment_gru._G.update(
            {
                "preds": [preds[k][sel, g] for k in keys],
                "y": y[sel],
                "idx": index[sel],
                "w": w,
            }
        )
        with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
            auroc = np.array(
                list(
                    executor.map(treatment_gru._auroc, range(w.shape[0]), chunksize=20)
                )
            )
        b, a = {}, {}
        for source in ("real", "neg"):
            ks = [i for i, k in enumerate(keys) if k[0] == source]
            b[source] = np.mean([brier[keys[i]] for i in ks], axis=0)
            a[source] = np.nanmean(auroc[:, ks], axis=1)
            for metric, v in (("brier", b[source]), ("auroc", a[source])):
                rows.append(
                    {
                        "group": name,
                        "model": f"gru_{source}",
                        "metric": metric,
                        **treatment_gru._interval(v),
                    }
                )
        rows.append(
            {
                "group": name,
                "model": "constant",
                "metric": "brier",
                **treatment_gru._interval(brier_const),
            }
        )
        for label, metric, v in (
            ("gru_neg - constant", "brier", b["neg"] - brier_const),
            ("gru_neg - gru_real", "brier", b["neg"] - b["real"]),
            ("gru_neg - gru_real", "auroc", a["neg"] - a["real"]),
        ):
            diffs.append(
                {
                    "group": name,
                    "difference": label,
                    "metric": metric,
                    **treatment_gru._interval(v),
                }
            )
        print(f"negative control summary: {name}", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "metrics.csv"), index=False)
    pd.DataFrame(diffs).to_csv(os.path.join(OUT, "differences.csv"), index=False)


def run():
    """Computes the intermediate results."""
    run_negative_train()
    run_negative_summary()
