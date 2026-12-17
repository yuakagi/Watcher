"""Integrated Gradients of the GRUs trained on real or generated timelines"""

import os
import pickle
import multiprocessing as mp
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from . import treatment_gru
from .treatment_gru import (
    N_CODES,
    N_FOLDS,
    N_GROUPS,
    N_LABS,
    N_STEPS,
    GROUP_NAMES,
    TOP_TEXTS,
    SPLIT_SEED,
    MAX_EPOCHS,
    PATIENCE,
    BATCH,
    LR,
)
from ..paths import out_dir

OUT = out_dir("treatment_gru/attributions")
MODELS = os.path.join(OUT, "models")
DEVICES = ("cuda:0", "cuda:1")
SOURCES = ("real", "gen")
SEEDS = (0, 1)
N_SAMPLE_PER_FOLD = 1000
SAMPLE_SEED = 20261201
IG_STEPS = 64
IG_BATCH = 32
LAB_PARTS = ("value", "presence", "elapsed", "text")
os.makedirs(MODELS, exist_ok=True)


def load_features() -> dict:
    """Loads the raw inputs of both arms and the fold assignment."""
    with open(treatment_gru.FEATURES, "rb") as f:
        data = pickle.load(f)
    fold_of, tune = treatment_gru._folds_of(
        np.concatenate([data["real"]["patient"], data["gen"]["patient"]])
    )
    return {"data": data, "fold_of": fold_of, "tune": tune}


def split(state: dict, fold: int, source: str) -> dict:
    """Gets the held-out, tuning and training indices of one fold."""
    data, fold_of, tune = state["data"], state["fold_of"], state["tune"]
    real, train_data = data["real"], data[source]

    def in_fold(pats):
        return np.array([fold_of[p] == fold for p in pats])

    def in_tune(pats):
        return np.array([(fold, p) in tune for p in pats])

    return {
        "test_r": np.flatnonzero(in_fold(real["patient"])),
        "tune_r": np.flatnonzero(in_tune(real["patient"])),
        "train_s": np.flatnonzero(
            ~in_fold(train_data["patient"]) & ~in_tune(train_data["patient"])
        ),
        "fit_r": ~in_fold(real["patient"]) & ~in_tune(real["patient"]),
    }


def train(
    state: dict,
    fold: int,
    source: str,
    seed: int,
    device: str,
    train_data=None,
    train_ids=None,
):
    """Trains one GRU exactly as the main analysis does and returns it with its transform."""
    import torch

    real = state["data"]["real"]
    idx = split(state, fold, source)
    if train_data is None:
        train_data = state["data"][source]
    test_r, tune_r, train_s = idx["test_r"], idx["tune_r"], idx["train_s"]
    if train_ids is not None:
        train_s = train_ids
    transform = treatment_gru._Transform(real, idx["fit_r"])
    cache = {}

    def dense_of(d_name, d, idx_all):
        parts = []
        for b in range(0, idx_all.size, 8192):
            parts.append(transform.dense(d, idx_all[b : b + 8192]).astype(np.float16))
        cache[d_name] = (
            dict(zip(idx_all.tolist(), range(idx_all.size))),
            np.concatenate(parts),
        )

    def tensors(d, ids, d_name=None):
        if d_name in cache:
            pos, arr = cache[d_name]
            dense = arr[[pos[i] for i in ids]].astype(np.float32)
        else:
            dense = transform.dense(d, ids)
        ci, off = treatment_gru._code_bags(d, ids)
        return (
            torch.from_numpy(ci).to(device),
            torch.from_numpy(off).to(device),
            torch.from_numpy(dense).to(device),
            torch.from_numpy(transform.static(d, ids)).to(device),
        )

    def predict(model, d, ids, d_name=None):
        model.eval()
        out = []
        with torch.no_grad():
            for b in range(0, ids.size, 4096):
                logits = model(*tensors(d, ids[b : b + 4096], d_name))
                out.append(torch.sigmoid(logits).cpu().numpy())
        return np.concatenate(out)

    torch.manual_seed(SPLIT_SEED + 1000 * fold + 10 * seed)
    rng = np.random.default_rng(SPLIT_SEED + 1000 * fold + 10 * seed)
    dense_of("train", train_data, train_s)
    dense_of("tune", real, tune_r)
    probe = tensors(train_data, train_s[:2], "train")
    model = treatment_gru._make_model(probe[2].shape[-1], probe[3].shape[-1]).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-5)
    tune_label = torch.from_numpy(real["label"][tune_r].astype(np.float32)).to(device)
    tune_elig = torch.from_numpy(real["eligible"][tune_r].astype(np.float32)).to(device)
    best, best_state, bad, epochs = np.inf, None, 0, 0
    for epoch in range(MAX_EPOCHS):
        model.train()
        order = rng.permutation(train_s)
        for b in range(0, order.size, BATCH):
            ids = order[b : b + BATCH]
            logits = model(*tensors(train_data, ids, "train"))
            label = torch.from_numpy(train_data["label"][ids].astype(np.float32)).to(
                device
            )
            elig = torch.from_numpy(train_data["eligible"][ids].astype(np.float32)).to(
                device
            )
            loss = treatment_gru._masked_loss(logits, label, elig)
            optim.zero_grad()
            loss.backward()
            optim.step()
        p = torch.from_numpy(predict(model, real, tune_r, "tune")).to(device)
        p = p.clamp(1e-6, 1 - 1e-6)
        val = treatment_gru._masked_loss(torch.logit(p), tune_label, tune_elig).item()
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
    return {
        "model": model,
        "transform": transform,
        "test_r": test_r,
        "pred": pred.astype(np.float32),
        "best": best,
        "epochs": epochs,
    }


def _model_path(fold: int, source: str, seed: int) -> str:
    """Names the saved weights of one GRU."""
    return os.path.join(MODELS, f"f{fold}_{source}_s{seed}.pt")


def _train_and_save(task):
    """Trains one GRU, saves its weights and compares its predictions with the main analysis."""
    import torch

    fold, source, seed, device, state = task
    res = train(state, fold, source, seed, device)
    torch.save(res["model"].state_dict(), _model_path(fold, source, seed))
    with open(
        _model_path(fold, source, seed).replace(".pt", "_transform.pkl"), "wb"
    ) as f:
        pickle.dump(res["transform"], f, protocol=4)
    old = np.load(
        os.path.join(treatment_gru.TRAIN_DIR, f"pred_f{fold}_{source}_gru_s{seed}.npz")
    )
    same_index = bool(np.array_equal(old["index"], res["test_r"]))
    diff = float(np.abs(old["prob"] - res["pred"]).max()) if same_index else np.nan
    print(
        f"GRU f{fold} {source} s{seed}: {res['epochs']} epochs, "
        f"max |pred - main| {diff:.3g}, identical {same_index and diff == 0}",
        flush=True,
    )
    return {
        "fold": fold,
        "source": source,
        "seed": seed,
        "epochs": res["epochs"],
        "epochs_main": int(old["epochs"]),
        "max_abs_diff": diff,
        "identical": bool(same_index and diff == 0),
    }


def _worker(args):
    """Runs a list of training tasks on one device."""
    tasks, device = args
    state = load_features()
    return [_train_and_save((*t, device, state)) for t in tasks]


def run_attribution_train():
    """Retrains the GRUs of two seeds on real and generated timelines and saves them."""
    tasks = [
        (f, s, seed)
        for f in range(N_FOLDS)
        for seed in SEEDS
        for s in SOURCES
        if not os.path.exists(_model_path(f, s, seed))
    ]
    per_device = [tasks[i :: len(DEVICES)] for i in range(len(DEVICES))]
    with mp.get_context("spawn").Pool(len(DEVICES)) as pool:
        rows = sum(pool.map(_worker, list(zip(per_device, DEVICES))), [])
    path = os.path.join(OUT, "training_log.csv")
    old = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    pd.concat([old, pd.DataFrame(rows)]).to_csv(path, index=False)


def _ig_model(model):
    """Rewrites the GRU so that the code bags are a multi-hot input."""
    import torch

    def forward(codes, dense, static):
        step = codes @ model.codes.weight + model.dense(dense)
        out, _ = model.gru(model.drop(torch.relu(step)))
        return model.head(torch.cat([out[:, -1], static], dim=1))

    return forward


def _inputs(data: dict, transform, ids: np.ndarray, device: str):
    """Gets the multi-hot codes, dense and static inputs and their baseline."""
    import torch

    n = ids.size
    codes = np.zeros((n, N_STEPS, N_CODES), dtype=np.float32)
    ptr, ci = data["code_ptr"], data["code_idx"]
    for k, i in enumerate(ids):
        for s in range(N_STEPS):
            b = i * N_STEPS + s
            codes[k, s, ci[ptr[b] : ptr[b + 1]]] = 1.0
    dense = transform.dense(data, ids)
    static = transform.static(data, ids)
    base_dense = np.zeros_like(dense)
    base_dense[:, :, N_LABS : 2 * N_LABS] = 1.0
    to = lambda a: torch.from_numpy(a).to(device)
    return (
        (to(codes), to(dense), to(static)),
        (to(np.zeros_like(codes)), to(base_dense), to(np.zeros_like(static))),
    )


def _integrated_gradients(forward, x, x0, group: int):
    """Gets the attributions of one output logit by the midpoint rule."""
    import torch

    total = [torch.zeros_like(a) for a in x]
    for k in range(IG_STEPS):
        alpha = (k + 0.5) / IG_STEPS
        pts = [(b + alpha * (a - b)).requires_grad_(True) for a, b in zip(x, x0)]
        out = forward(*pts)[:, group].sum()
        grads = torch.autograd.grad(out, pts)
        for t, g in zip(total, grads):
            t += g
    return [(a - b) * t / IG_STEPS for a, b, t in zip(x, x0, total)]


def _features(attr) -> np.ndarray:
    """Sums the attributions over steps into codes, lab parts, age and sex."""
    codes, dense, static = [a.detach().cpu().numpy() for a in attr]
    n = codes.shape[0]
    codes = codes.sum(1)
    dense = dense.sum(1)
    value = dense[:, :N_LABS]
    presence = dense[:, N_LABS : 2 * N_LABS]
    elapsed = dense[:, 2 * N_LABS : 3 * N_LABS]
    text = dense[:, 3 * N_LABS :].reshape(n, N_LABS, TOP_TEXTS + 1).sum(2)
    return np.concatenate(
        [
            codes,
            value,
            presence,
            elapsed,
            text,
            static[:, :1],
            static[:, 1:].sum(1, keepdims=True),
        ],
        axis=1,
    ).astype(np.float32)


def feature_table() -> pd.DataFrame:
    """Names the attributed features."""
    treatment_gru._load_vocabulary()
    codes = sorted(
        treatment_gru._VOCABULARY["codes"], key=treatment_gru._VOCABULARY["codes"].get
    )
    labs = sorted(
        treatment_gru._VOCABULARY["labs"], key=treatment_gru._VOCABULARY["labs"].get
    )
    from .major_codes import major_codes

    kind = {}
    for category in ("diagnosis", "medication", "laboratory"):
        for c in major_codes(category):
            kind.setdefault(c, category)
    rows = [(c, f"code_{kind[c]}") for c in codes]
    for part in LAB_PARTS:
        rows += [(lab, f"lab_{part}") for lab in labs]
    rows += [("age", "age"), ("sex", "sex")]
    return pd.DataFrame(rows, columns=["feature", "kind"])


def _sample(test_r: np.ndarray, fold: int) -> np.ndarray:
    """Draws the held-out examples to attribute."""
    rng = np.random.default_rng(SAMPLE_SEED + fold)
    return np.sort(
        rng.choice(test_r, min(N_SAMPLE_PER_FOLD, test_r.size), replace=False)
    )


def _ig_fold(args):
    """Attributes the sampled held-out examples of one fold with every saved GRU."""
    import torch

    fold, device, state = args
    torch.backends.cudnn.enabled = False
    real = state["data"]["real"]
    test_r = split(state, fold, "real")["test_r"]
    ids = _sample(test_r, fold)
    out = {"index": ids}
    for source in SOURCES:
        for seed in SEEDS:
            with open(
                _model_path(fold, source, seed).replace(".pt", "_transform.pkl"), "rb"
            ) as f:
                transform = pickle.load(f)
            probe = transform.dense(real, ids[:1])
            model = treatment_gru._make_model(
                probe.shape[-1], real["static"].shape[1]
            ).to(device)
            model.load_state_dict(
                torch.load(_model_path(fold, source, seed), map_location=device)
            )
            model.eval()
            forward = _ig_model(model)
            attrs, gaps = [], []
            for b in range(0, ids.size, IG_BATCH):
                x, x0 = _inputs(real, transform, ids[b : b + IG_BATCH], device)
                with torch.no_grad():
                    gap = (forward(*x) - forward(*x0)).cpu().numpy()
                per_group = []
                for g in range(N_GROUPS):
                    per_group.append(
                        _features(_integrated_gradients(forward, x, x0, g))
                    )
                attrs.append(np.stack(per_group, axis=1))
                gaps.append(gap)
            out[(source, seed)] = np.concatenate(attrs).astype(np.float16)
            out[("gap", source, seed)] = np.concatenate(gaps)
            out[("sum", source, seed)] = np.concatenate(attrs).sum(2)
            print(f"IG f{fold} {source} s{seed}", flush=True)
    with open(os.path.join(OUT, f"ig_f{fold}.pkl"), "wb") as f:
        pickle.dump(out, f, protocol=4)
    return fold


def _ig_worker(args):
    """Attributes a list of folds on one device."""
    folds, device = args
    state = load_features()
    return [_ig_fold((f, device, state)) for f in folds]


def run_integrated_gradients():
    """Computes Integrated Gradients for the sampled held-out examples of every fold."""
    folds = [
        f
        for f in range(N_FOLDS)
        if not os.path.exists(os.path.join(OUT, f"ig_f{f}.pkl"))
    ]
    per_device = [folds[i :: len(DEVICES)] for i in range(len(DEVICES))]
    with mp.get_context("spawn").Pool(len(DEVICES)) as pool:
        pool.map(_ig_worker, list(zip(per_device, DEVICES)))


def _load_ig() -> dict:
    """Pools the attributions of every fold."""
    parts = [
        pickle.load(open(os.path.join(OUT, f"ig_f{f}.pkl"), "rb"))
        for f in range(N_FOLDS)
    ]
    out = {"index": np.concatenate([p["index"] for p in parts])}
    for key in parts[0]:
        if key != "index":
            out[key] = np.concatenate([p[key] for p in parts]).astype(np.float32)
    return out


def _cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Gets the row-wise cosine similarity."""
    na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    ok = (na > 0) & (nb > 0)
    out = np.full(a.shape[0], np.nan)
    out[ok] = (a[ok] * b[ok]).sum(1) / (na[ok] * nb[ok])
    return out


def run_attribution_summary():
    """Compares the attributions of real- and generated-trained GRUs with the seed-only reference."""
    ig = _load_ig()
    state = load_features()
    eligible = state["data"]["real"]["eligible"][ig["index"]]
    features = feature_table()
    pairs = {
        "real_s0 vs gen_s0": (("real", 0), ("gen", 0)),
        "real_s1 vs gen_s1": (("real", 1), ("gen", 1)),
        "real_s0 vs real_s1": (("real", 0), ("real", 1)),
        "gen_s0 vs gen_s1": (("gen", 0), ("gen", 1)),
    }
    rows, kinds = [], []
    for g, name in enumerate(GROUP_NAMES):
        el = eligible[:, g]
        mean_abs = {
            key: np.abs(ig[key][el, g]).mean(0)
            for key in [(s, seed) for s in SOURCES for seed in SEEDS]
        }
        for key, m in mean_abs.items():
            share = pd.Series(m).groupby(features["kind"].to_numpy()).sum() / m.sum()
            kinds.append(
                {"group": name, "model": f"{key[0]}_s{key[1]}", **share.to_dict()}
            )
        for label, (a, b) in pairs.items():
            used = (mean_abs[a] > 0) | (mean_abs[b] > 0)
            rho = spearmanr(mean_abs[a][used], mean_abs[b][used]).correlation
            top_a = set(np.argsort(-mean_abs[a])[:20])
            top_b = set(np.argsort(-mean_abs[b])[:20])
            cos = _cosine(ig[a][el, g], ig[b][el, g])
            rows.append(
                {
                    "group": name,
                    "pair": label,
                    "n_examples": int(el.sum()),
                    "n_features": int(used.sum()),
                    "spearman_mean_abs": rho,
                    "top20_overlap": len(top_a & top_b),
                    "cosine_median": float(np.nanmedian(cos)),
                    "cosine_q1": float(np.nanpercentile(cos, 25)),
                    "cosine_q3": float(np.nanpercentile(cos, 75)),
                }
            )
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(OUT, "ig_agreement.csv"), index=False)
    table.groupby("pair")[
        ["spearman_mean_abs", "top20_overlap", "cosine_median"]
    ].median().to_csv(os.path.join(OUT, "ig_agreement_median_over_groups.csv"))
    pd.DataFrame(kinds).to_csv(os.path.join(OUT, "ig_share_by_kind.csv"), index=False)
    print(
        table.groupby("pair")[
            ["spearman_mean_abs", "top20_overlap", "cosine_median"]
        ].median()
    )


def run():
    """Computes the intermediate results."""
    run_attribution_train()
    run_integrated_gradients()
    run_attribution_summary()
