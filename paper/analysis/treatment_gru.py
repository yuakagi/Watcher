"""Downstream prediction of 15 treatment groups by a GRU trained on real or generated timelines"""

import os
import re
import glob
import zlib
import pickle
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from datetime import timedelta
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from watcher.general_params import watcher_config as config
from .major_codes import major_codes
from ..paths import MC, MAX_WORKERS, out_dir

BUILD_DIR = out_dir("treatment_gru/build")
TRAIN_DIR = out_dir("treatment_gru/train")
FEATURES = os.path.join(TRAIN_DIR, "features.pkl")
SUMMARY = out_dir("treatment_gru/summary")
DEVICES = ("cuda:1", "cuda:2")
BASE_SEED = 20261021
TIME_OF_EVAL_HOURS = 12
HORIZON_HOURS = 168
PROMPT_STRIDE = 7
T_DMG, T_DSC, T_PSC, T_INJ, T_LAB, T_EOT = 0, 2, 4, 5, 6, 7
GROUPS = {
    "antibacterial": (["J01"], []),
    "electrolyte_solution": (["B05BB01"], []),
    "systemic_corticosteroid": (["H02AB"], []),
    "loop_diuretic": (["C03CA"], []),
    "insulin": (["A10A"], []),
    "anticoagulant": (["B01AA", "B01AB", "B01AE", "B01AF", "B01AX05"], ["B01AB02"]),
    "ffp": (["B05AA02"], []),
    "prbc": (["B05AX01"], []),
    "pltc": (["B05AX02"], []),
    "nsaid": (["M01A"], []),
    "opioid": (["N02A", "N01AH01", "N01AH06"], []),
    "antiemetic": (["A04A", "A03FA01", "A03FA03"], []),
    "acid_suppressant": (["A02BA", "A02BC"], []),
    "antipsychotic": (["N05A"], ["N05AN"]),
    "vasopressor": (["C01CA03", "C01CA04", "C01CA24", "C01CA06", "H01BA01"], []),
}
GROUP_NAMES = list(GROUPS)
N_GROUPS = len(GROUPS)
NUMBER = re.compile(r"^\s*[<>=]*\s*(-?[0-9]*\.?[0-9]+)")
STEP_HOURS = 6
N_STEPS = 4
INPUT_HOURS = STEP_HOURS * N_STEPS
LABEL_HOURS = 24
TIMES = np.arange(24, 145, 6, dtype=np.float32)
MIN_HOURS_FROM_ADMISSION = 24
N_CODES = 1750
N_LABS = 123
TOP_TEXTS = 3
N_FOLDS = 5
TUNE_SHARE = 0.10
SPLIT_SEED = 20261021
SEEDS = (0, 1, 2)
SOURCES = ("real", "gen")
BATCH = 1024
MAX_EPOCHS = 30
PATIENCE = 3
LR = 1e-3
HIDDEN = 256
DROPOUT = 0.2
N_BOOT = 2000
BOOT_SEED = 20261022
_VOCABULARY = {}
_G = {}


def _load_vocabulary():
    """Indexes the major codes and the major laboratory codes."""
    codes, labs = [], []
    for category in ("diagnosis", "medication", "laboratory"):
        for code in major_codes(category):
            codes.append(code)
            if category == "laboratory":
                labs.append(code)
    _VOCABULARY["codes"] = {c: i for i, c in enumerate(codes)}
    _VOCABULARY["labs"] = {c: i for i, c in enumerate(labs)}


def _group_of(codes: pd.Series) -> np.ndarray:
    """Gets the group index of each medication code (-1 for none)."""
    out = np.full(len(codes), -1, dtype=np.int16)
    for g, (include, exclude) in enumerate(GROUPS.values()):
        m = codes.str.startswith(tuple(include)).to_numpy()
        if exclude:
            m &= ~codes.str.startswith(tuple(exclude)).to_numpy()
        out[m] = g
    return out


def _events(frame: pd.DataFrame, t0) -> dict:
    """Reduces one version's rows after the prompt to event lists, hours from the prompt."""
    hours = ((frame[config.COL_AGE] - t0) / timedelta(hours=1)).to_numpy(
        dtype=np.float32
    )
    codes = frame[config.COL_CODE].astype(str)
    types = frame[config.COL_TYPE].to_numpy()
    out = {}
    idx = codes.map(_VOCABULARY["codes"]).fillna(-1).astype(int).to_numpy()
    keep = idx >= 0
    out["codes"] = (hours[keep], idx[keep].astype(np.int16))
    med = np.isin(types, [T_PSC, T_INJ])
    g = _group_of(codes[med])
    out["groups"] = (hours[med][g >= 0], g[g >= 0])
    lab = types == T_LAB
    lidx = codes[lab].map(_VOCABULARY["labs"]).fillna(-1).astype(int).to_numpy()
    results = frame.loc[lab, config.COL_RESULT].fillna("").astype(str).to_numpy()
    sel = lidx >= 0
    number = np.array(
        [float(m.group(1)) if (m := NUMBER.match(r)) else np.nan for r in results[sel]],
        dtype=np.float32,
    )
    text = np.array(
        [r.strip() if np.isnan(n) else "" for r, n in zip(results[sel], number)],
        dtype=object,
    )
    out["labs"] = (hours[lab][sel], lidx[sel].astype(np.int16), number, text)
    dsc = hours[types == T_DSC]
    out["stop"] = float(dsc.min()) if dsc.size else np.inf
    eot = hours[types == T_EOT]
    out["end"] = (
        float(min(HORIZON_HOURS, eot.min())) if eot.size else float(HORIZON_HOURS)
    )
    return out


def _one_prompt(timeline, day_path, t0, key):
    """Gets the event lists of the real future and of one drawn trajectory."""
    end = t0 + timedelta(hours=HORIZON_HOURS)
    ages = timeline[config.COL_AGE]
    real = _events(timeline.loc[(ages > t0) & (ages <= end)], t0)
    sim = pd.read_pickle(day_path)
    ids = np.array(sorted(pd.unique(sim[config.COL_PID])))
    if not ids.size:
        return None
    pick = ids[np.random.default_rng(zlib.crc32(key.encode())).integers(ids.size)]
    one = sim.loc[
        (sim[config.COL_PID] == pick) & (sim[config.COL_TYPE] != T_DMG)
    ].copy()
    one = one.loc[(one[config.COL_AGE] >= t0) & (one[config.COL_AGE] <= end)]
    one.loc[one[config.COL_AGE] == t0, config.COL_AGE] = t0 + timedelta(seconds=1)
    return {"real": real, "gen": _events(one, t0)}


def _build_shard(shard: str) -> int:
    """Builds the event lists of every prompt 7 days apart in one shard."""
    rows = []
    shard_dir = os.path.join(MC, shard)
    for patient in sorted(os.listdir(shard_dir)):
        patient_dir = os.path.join(shard_dir, patient)
        path = os.path.join(patient_dir, "full_timeline.pkl")
        if not os.path.exists(path):
            continue
        timeline = pd.read_pickle(path).sort_values(config.COL_AGE, kind="stable")
        sex = timeline.loc[timeline[config.COL_TYPE] == T_DMG, config.COL_CODE].astype(
            str
        )
        sex = sex.iloc[0] if len(sex) else "[U]"
        timeline = timeline.loc[timeline[config.COL_TYPE] != T_DMG]
        for admission in sorted(
            d for d in os.listdir(patient_dir) if d.startswith("admission")
        ):
            admission_dir = os.path.join(patient_dir, admission)
            info_path = os.path.join(admission_dir, "admission_info.pkl")
            if not os.path.exists(info_path):
                continue
            with open(info_path, "rb") as f:
                info = pickle.load(f)
            for day_file in sorted(
                f
                for f in os.listdir(admission_dir)
                if f.startswith("day") and f.endswith(".pkl")
            ):
                day_index = int(day_file[3:-4])
                if day_index % PROMPT_STRIDE:
                    continue
                t0 = info[0].floor("D") + timedelta(
                    days=day_index, hours=TIME_OF_EVAL_HOURS
                )
                key = f"{BASE_SEED}:{patient}:{admission}:{day_index}"
                res = _one_prompt(
                    timeline, os.path.join(admission_dir, day_file), t0, key
                )
                if res is None:
                    continue
                res.update(
                    {
                        "patient_number": patient,
                        "age_years": float(t0 / timedelta(days=365.25)),
                        "sex": sex,
                        "admission_h": float((info[0] - t0) / timedelta(hours=1)),
                    }
                )
                rows.append(res)
    with open(os.path.join(BUILD_DIR, f"shard_{shard}.pkl"), "wb") as f:
        pickle.dump(rows, f, protocol=4)
    return len(rows)


def run_gru_build():
    """Builds the event lists of the real future and one trajectory per prompt."""
    _load_vocabulary()
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        n_rows = sum(executor.map(_build_shard, sorted(os.listdir(MC))))
    print(f"GRU build: {n_rows:,} prompts")


def _times_of(row: dict, arm: str) -> np.ndarray:
    """Gets the prediction times of one arm."""
    ev = row[arm]
    stop, end = ev["stop"], ev["end"]
    keep = []
    for t in TIMES:
        if t - row["admission_h"] < MIN_HOURS_FROM_ADMISSION:
            continue
        if t >= stop:
            continue
        if stop >= t + LABEL_HOURS and end < t + LABEL_HOURS:
            continue
        keep.append(t)
    return np.array(keep, dtype=np.float32)


def _labels_of(row: dict, arm: str, times: np.ndarray):
    """Gets, per time and group, eligibility and the label."""
    gt, gi = row[arm]["groups"]
    stop = row[arm]["stop"]
    eligible = np.ones((times.size, N_GROUPS), dtype=bool)
    label = np.zeros((times.size, N_GROUPS), dtype=bool)
    for k, t in enumerate(times):
        before = (gt >= t - INPUT_HOURS) & (gt < t)
        after = (gt >= t) & (gt < min(t + LABEL_HOURS, stop))
        eligible[k, np.unique(gi[before])] = False
        label[k, np.unique(gi[after])] = True
    return eligible, label & eligible


def _raw_inputs(rows: list, arm: str, text_ids: dict) -> dict:
    """Builds the raw inputs, labels and patients of one arm."""
    out = {
        k: []
        for k in (
            "value",
            "text",
            "lab_hours",
            "static",
            "eligible",
            "label",
            "patient",
        )
    }
    code_ptr, code_idx = [0], []
    for row in rows:
        times = _times_of(row, arm)
        if not times.size:
            continue
        eligible, label = _labels_of(row, arm, times)
        ev = row[arm]
        ct, ci = ev["codes"]
        lt, li, lv, ltext = ev["labs"]
        order = np.lexsort((lt, li))
        lt, li, lv, ltext = lt[order], li[order], lv[order], ltext[order]
        tid = np.array(
            [text_ids.setdefault(s, len(text_ids)) if s else -1 for s in ltext],
            dtype=np.int32,
        )
        for k, t in enumerate(times):
            start = t - INPUT_HOURS
            ends = start + STEP_HOURS * np.arange(1, N_STEPS + 1)
            value = np.full((N_STEPS, N_LABS), np.nan, dtype=np.float32)
            text = np.full((N_STEPS, N_LABS), -1, dtype=np.int32)
            hours = np.zeros((N_STEPS, N_LABS), dtype=np.float32)
            inwin = (lt >= start) & (lt < t)
            for lab in np.unique(li[inwin]):
                sel = inwin & (li == lab)
                times_l, vals_l, text_l = lt[sel], lv[sel], tid[sel]
                pos = np.searchsorted(times_l, ends, side="left") - 1
                ok = pos >= 0
                value[ok, lab] = vals_l[pos[ok]]
                text[ok, lab] = text_l[pos[ok]]
                hours[ok, lab] = ends[ok] - times_l[pos[ok]]
            for s in range(N_STEPS):
                lo, hi = start + STEP_HOURS * s, ends[s]
                present = np.unique(ci[(ct >= lo) & (ct < hi)])
                code_idx.append(present.astype(np.int32))
                code_ptr.append(code_ptr[-1] + present.size)
            sex = row["sex"]
            out["value"].append(value)
            out["text"].append(text)
            out["lab_hours"].append(hours)
            out["static"].append(
                np.array(
                    [
                        row["age_years"] + t / 24 / 365.25,
                        sex == "[M]",
                        sex == "[F]",
                        sex not in ("[M]", "[F]"),
                    ],
                    dtype=np.float32,
                )
            )
            out["eligible"].append(eligible[k])
            out["label"].append(label[k])
            out["patient"].append(row["patient_number"])
    res = {k: np.stack(v) if k != "patient" else np.array(v) for k, v in out.items()}
    res["code_ptr"] = np.array(code_ptr, dtype=np.int64)
    res["code_idx"] = np.concatenate(code_idx) if code_idx else np.zeros(0, np.int32)
    return res


def _chunk_inputs(args) -> dict:
    """Builds the raw inputs of both arms for one chunk of prompts."""
    rows, text_ids = args
    return {arm: _raw_inputs(rows, arm, text_ids) for arm in SOURCES}


def _merge(parts: list, arm: str) -> dict:
    """Concatenates the chunks of one arm."""
    keys = [k for k in parts[0][arm] if k not in ("code_ptr", "code_idx")]
    out = {k: np.concatenate([p[arm][k] for p in parts]) for k in keys}
    ptrs, idx, offset = [np.zeros(1, np.int64)], [], 0
    for p in parts:
        ptrs.append(p[arm]["code_ptr"][1:] + offset)
        offset += p[arm]["code_ptr"][-1]
        idx.append(p[arm]["code_idx"])
    out["code_ptr"] = np.concatenate(ptrs)
    out["code_idx"] = np.concatenate(idx)
    return out


def run_gru_features():
    """Builds the raw inputs, eligibility and labels of every example."""
    rows = []
    for path in sorted(glob.glob(os.path.join(BUILD_DIR, "shard_*.pkl"))):
        with open(path, "rb") as f:
            rows += pickle.load(f)
    texts = set()
    for r in rows:
        for arm in SOURCES:
            texts.update(s for s in r[arm]["labs"][3] if s)
    text_ids = {s: i for i, s in enumerate(sorted(texts))}
    chunks = [rows[i : i + 400] for i in range(0, len(rows), 400)]
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        parts = list(executor.map(_chunk_inputs, [(c, text_ids) for c in chunks]))
    data = {arm: _merge(parts, arm) for arm in SOURCES}
    with open(FEATURES, "wb") as f:
        pickle.dump(data, f, protocol=4)
    for arm in SOURCES:
        print(
            f"GRU features {arm}: {len(data[arm]['patient']):,} examples, "
            f"{len(np.unique(data[arm]['patient'])):,} patients"
        )


class _Transform:
    """Percentiles and commonest texts of each test, from the real training patients."""

    def __init__(self, real: dict, train_mask: np.ndarray):
        v = real["value"][train_mask][:, -1, :]
        t = real["text"][train_mask][:, -1, :]
        self.sorted = [
            np.sort(v[:, lab][np.isfinite(v[:, lab])]) for lab in range(N_LABS)
        ]
        self.top = []
        for lab in range(N_LABS):
            ids, counts = np.unique(t[:, lab][t[:, lab] >= 0], return_counts=True)
            self.top.append(ids[np.argsort(-counts)][:TOP_TEXTS])
        static = real["static"][train_mask]
        self.static_mean, self.static_sd = static.mean(0), static.std(0) + 1e-6

    def dense(self, data: dict, idx: np.ndarray) -> np.ndarray:
        """Gets the per-step laboratory inputs: (n, steps, features)."""
        value, text = data["value"][idx], data["text"][idx]
        n, steps, _ = value.shape
        pct = np.zeros_like(value)
        for lab in range(N_LABS):
            ref = self.sorted[lab]
            col = value[:, :, lab]
            ok = np.isfinite(col)
            if ref.size and ok.any():
                pct[:, :, lab][ok] = (
                    np.searchsorted(ref, col[ok], side="right") / ref.size
                )
        missing = (~np.isfinite(value) & (text < 0)).astype(np.float32)
        onehot = np.zeros((n, steps, N_LABS, TOP_TEXTS + 1), dtype=np.float32)
        for lab in range(N_LABS):
            col = text[:, :, lab]
            has = col >= 0
            if not has.any():
                continue
            rank = np.full(col.shape, TOP_TEXTS)
            for r, tid in enumerate(self.top[lab]):
                rank[col == tid] = r
            onehot[..., lab, :][has, rank[has]] = 1.0
        hours = data["lab_hours"][idx] / 24.0
        parts = [pct, missing, hours * (1 - missing), onehot.reshape(n, steps, -1)]
        return np.concatenate(parts, axis=2).astype(np.float32)

    def static(self, data: dict, idx: np.ndarray) -> np.ndarray:
        """Gets the standardised age and sex."""
        return ((data["static"][idx] - self.static_mean) / self.static_sd).astype(
            np.float32
        )


def _folds_of(patients: np.ndarray):
    """Assigns patients to folds and draws the tuning patients of each fold."""
    unique = np.unique(patients)
    rng = np.random.default_rng(SPLIT_SEED)
    order = rng.permutation(unique)
    fold = {p: i % N_FOLDS for i, p in enumerate(order)}
    tune = set()
    for k in range(N_FOLDS):
        train = [p for p in order if fold[p] != k]
        tune_k = rng.choice(train, int(round(TUNE_SHARE * len(train))), replace=False)
        tune.update((k, p) for p in tune_k)
    return fold, tune


def _make_model(n_dense: int, n_static: int):
    """Makes the GRU."""
    import torch
    from torch import nn

    class GRUModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.codes = nn.EmbeddingBag(N_CODES, HIDDEN, mode="sum")
            self.dense = nn.Linear(n_dense, HIDDEN)
            self.gru = nn.GRU(HIDDEN, HIDDEN, batch_first=True)
            self.head = nn.Sequential(
                nn.Linear(HIDDEN + n_static, HIDDEN),
                nn.ReLU(),
                nn.Dropout(DROPOUT),
                nn.Linear(HIDDEN, N_GROUPS),
            )
            self.drop = nn.Dropout(DROPOUT)

        def forward(self, idx, offsets, dense, static):
            n = dense.shape[0]
            step = self.codes(idx, offsets).view(n, N_STEPS, HIDDEN) + self.dense(dense)
            out, _ = self.gru(self.drop(torch.relu(step)))
            return self.head(torch.cat([out[:, -1], static], dim=1))

    return GRUModel()


def _code_bags(data: dict, idx: np.ndarray):
    """Gets the EmbeddingBag inputs, one bag per step."""
    ptr, ci = data["code_ptr"], data["code_idx"]
    bags = (idx[:, None] * N_STEPS + np.arange(N_STEPS)).ravel()
    starts, ends = ptr[bags], ptr[bags + 1]
    lengths = ends - starts
    offsets = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    flat = np.repeat(starts - offsets, lengths) + np.arange(lengths.sum())
    return ci[flat].astype(np.int64), offsets.astype(np.int64)


def _masked_loss(logits, label, eligible):
    """Gets the mean BCE over eligible examples, averaged over the groups present."""
    import torch

    bce = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, label, reduction="none"
    )
    n = eligible.sum(0)
    per_group = (bce * eligible).sum(0) / n.clamp(min=1)
    has = n > 0
    return per_group[has].mean()


def _run_task(task):
    """Trains one fold, source and seed, and predicts the real held-out examples."""
    import torch

    fold, source, seed, device = task
    with open(FEATURES, "rb") as f:
        data = pickle.load(f)
    real, train_data = data["real"], data[source]
    fold_of, tune = _folds_of(
        np.concatenate([data["real"]["patient"], data["gen"]["patient"]])
    )

    def in_fold(pats):
        return np.array([fold_of[p] == fold for p in pats])

    def in_tune(pats):
        return np.array([(fold, p) in tune for p in pats])

    test_r = np.flatnonzero(in_fold(real["patient"]))
    tune_r = np.flatnonzero(in_tune(real["patient"]))
    train_s = np.flatnonzero(
        ~in_fold(train_data["patient"]) & ~in_tune(train_data["patient"])
    )
    fit_r = ~in_fold(real["patient"]) & ~in_tune(real["patient"])
    transform = _Transform(real, fit_r)
    cache = {}

    def dense_of(d_name, d, idx_all):
        parts = []
        for b in range(0, idx_all.size, 8192):
            parts.append(transform.dense(d, idx_all[b : b + 8192]).astype(np.float16))
        cache[d_name] = (
            dict(zip(idx_all.tolist(), range(idx_all.size))),
            np.concatenate(parts),
        )

    def tensors(d, idx, d_name=None):
        if d_name in cache:
            pos, arr = cache[d_name]
            dense = arr[[pos[i] for i in idx]].astype(np.float32)
        else:
            dense = transform.dense(d, idx)
        ci, off = _code_bags(d, idx)
        return (
            torch.from_numpy(ci).to(device),
            torch.from_numpy(off).to(device),
            torch.from_numpy(dense).to(device),
            torch.from_numpy(transform.static(d, idx)).to(device),
        )

    def predict(model, d, idx, d_name=None):
        model.eval()
        out = []
        with torch.no_grad():
            for b in range(0, idx.size, 4096):
                logits = model(*tensors(d, idx[b : b + 4096], d_name))
                out.append(torch.sigmoid(logits).cpu().numpy())
        return np.concatenate(out)

    torch.manual_seed(SPLIT_SEED + 1000 * fold + 10 * seed)
    rng = np.random.default_rng(SPLIT_SEED + 1000 * fold + 10 * seed)
    dense_of("train", train_data, train_s)
    dense_of("tune", real, tune_r)
    probe = tensors(train_data, train_s[:2], "train")
    model = _make_model(probe[2].shape[-1], probe[3].shape[-1]).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-5)
    tune_label = torch.from_numpy(real["label"][tune_r].astype(np.float32)).to(device)
    tune_elig = torch.from_numpy(real["eligible"][tune_r].astype(np.float32)).to(device)
    best, best_state, bad, epochs = np.inf, None, 0, 0
    for epoch in range(MAX_EPOCHS):
        model.train()
        order = rng.permutation(train_s)
        for b in range(0, order.size, BATCH):
            idx = order[b : b + BATCH]
            logits = model(*tensors(train_data, idx, "train"))
            label = torch.from_numpy(train_data["label"][idx].astype(np.float32)).to(
                device
            )
            elig = torch.from_numpy(train_data["eligible"][idx].astype(np.float32)).to(
                device
            )
            loss = _masked_loss(logits, label, elig)
            optim.zero_grad()
            loss.backward()
            optim.step()
        p = torch.from_numpy(predict(model, real, tune_r, "tune")).to(device)
        p = p.clamp(1e-6, 1 - 1e-6)
        val = _masked_loss(torch.logit(p), tune_label, tune_elig).item()
        epochs = epoch + 1
        if val < best - 1e-5:
            best, bad = val, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best_state)
    pred = predict(model, real, test_r)
    np.savez_compressed(
        os.path.join(TRAIN_DIR, f"pred_f{fold}_{source}_gru_s{seed}.npz"),
        index=test_r,
        prob=pred.astype(np.float32),
        best=best,
        epochs=epochs,
    )
    print(f"GRU f{fold} {source} s{seed}: {epochs} epochs, tuning loss {best:.5f}")


def _worker(args):
    """Runs a list of training tasks on one device."""
    tasks, device = args
    for task in tasks:
        _run_task((*task, device))


def run_gru_train():
    """Trains the GRU on real and on generated timelines, five folds and three seeds."""
    tasks = [(f, s, seed) for f in range(N_FOLDS) for seed in SEEDS for s in SOURCES]
    per_device = [tasks[i :: len(DEVICES)] for i in range(len(DEVICES))]
    with mp.get_context("spawn").Pool(len(DEVICES)) as pool:
        pool.map(_worker, list(zip(per_device, DEVICES)))


def _load_predictions():
    """Loads the held-out predictions and the constant reference of every fold."""
    with open(FEATURES, "rb") as f:
        data = pickle.load(f)
    real = data["real"]
    n = len(real["patient"])
    fold_of, tune = _folds_of(
        np.concatenate([data["real"]["patient"], data["gen"]["patient"]])
    )
    folds = np.array([fold_of[p] for p in real["patient"]])
    pred = {}
    for source in SOURCES:
        for seed in SEEDS:
            arr = np.full((n, N_GROUPS), np.nan, dtype=np.float32)
            for path in glob.glob(
                os.path.join(TRAIN_DIR, f"pred_f*_{source}_gru_s{seed}.npz")
            ):
                z = np.load(path)
                arr[z["index"]] = z["prob"]
            pred[(source, seed)] = arr
    const = np.full((n, N_GROUPS), np.nan, dtype=np.float32)
    for k in range(N_FOLDS):
        fit = (folds != k) & np.array([(k, p) not in tune for p in real["patient"]])
        el, lab = real["eligible"][fit], real["label"][fit]
        const[folds == k] = (lab.sum(0) / np.maximum(el.sum(0), 1))[None, :]
    return real, pred, const


def _boot_weights(patients: np.ndarray):
    """Draws multinomial patient weights; row 0 is the point estimate."""
    names, index = np.unique(patients, return_inverse=True)
    rng = np.random.default_rng(BOOT_SEED)
    w = np.vstack(
        [np.ones(len(names))]
        + [
            rng.multinomial(len(names), np.full(len(names), 1 / len(names)))
            for _ in range(N_BOOT)
        ]
    )
    return w, index


def _brier_all(pred, y, el, w, index) -> np.ndarray:
    """Gets the Brier score of every replicate."""
    se = np.where(el, (pred - y) ** 2, 0.0)
    sums = np.bincount(index, weights=se, minlength=w.shape[1])
    counts = np.bincount(index, weights=el.astype(float), minlength=w.shape[1])
    return (w @ sums) / np.maximum(w @ counts, 1e-12)


def _auroc(b: int) -> list:
    """Gets the AUROC of one group for one replicate and every source and seed."""
    preds, y = _G["preds"], _G["y"]
    ew = _G["w"][b][_G["idx"]]
    keep = ew > 0
    out = []
    for p in preds:
        yy, pp, ww = y[keep], p[keep], ew[keep]
        out.append(
            np.nan if yy.min() == yy.max() else roc_auc_score(yy, pp, sample_weight=ww)
        )
    return out


def _interval(v: np.ndarray) -> dict:
    """Gets the estimate and the 95% percentile interval."""
    reps = v[1:][np.isfinite(v[1:])]
    return {
        "estimate": v[0],
        "low": np.percentile(reps, 2.5) if reps.size else np.nan,
        "high": np.percentile(reps, 97.5) if reps.size else np.nan,
    }


def run_gru_summary():
    """Summarises the Brier score and AUROC of the GRU and the constant reference."""
    real, pred, const = _load_predictions()
    w, index = _boot_weights(real["patient"])
    keys = [(s, seed) for s in SOURCES for seed in SEEDS]
    rows, diffs, counts = [], [], []
    for g, name in enumerate(GROUP_NAMES):
        el = real["eligible"][:, g]
        y = real["label"][:, g].astype(float)
        sel = np.flatnonzero(el)
        counts.append(
            {
                "group": name,
                "eligible_times": int(el.sum()),
                "positive_times": int(y[el].sum()),
                "patients": int(np.unique(real["patient"][sel]).size),
                "positive_patients": int(
                    np.unique(real["patient"][sel][y[sel] > 0]).size
                ),
                "rate": float(y[el].mean()),
            }
        )
        brier = {key: _brier_all(pred[key][:, g], y, el, w, index) for key in keys}
        brier_const = _brier_all(const[:, g], y, el, w, index)
        _G.update(
            {
                "preds": [pred[key][sel, g] for key in keys],
                "y": y[sel],
                "idx": index[sel],
                "w": w,
            }
        )
        with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
            auroc = np.array(
                list(executor.map(_auroc, range(w.shape[0]), chunksize=20))
            )
        b, a = {}, {}
        for source in SOURCES:
            ks = [i for i, key in enumerate(keys) if key[0] == source]
            b[source] = np.mean([brier[keys[i]] for i in ks], axis=0)
            a[source] = np.nanmean(auroc[:, ks], axis=1)
            for metric, v in (("brier", b[source]), ("auroc", a[source])):
                rows.append(
                    {
                        "group": name,
                        "model": f"gru_{source}",
                        "metric": metric,
                        **_interval(v),
                    }
                )
        rows.append(
            {
                "group": name,
                "model": "constant",
                "metric": "brier",
                **_interval(brier_const),
            }
        )
        for label, metric, v in (
            ("gru_gen - gru_real", "brier", b["gen"] - b["real"]),
            ("gru_real - constant", "brier", b["real"] - brier_const),
            ("gru_gen - constant", "brier", b["gen"] - brier_const),
            ("gru_gen - gru_real", "auroc", a["gen"] - a["real"]),
        ):
            diffs.append(
                {"group": name, "difference": label, "metric": metric, **_interval(v)}
            )
        print(f"GRU summary: {name}")
    for fname, table in (("metrics", rows), ("differences", diffs), ("counts", counts)):
        pd.DataFrame(table).to_csv(os.path.join(SUMMARY, f"{fname}.csv"), index=False)


def run():
    """Computes the intermediate results."""
    run_gru_build()
    run_gru_features()
    run_gru_train()
    run_gru_summary()
