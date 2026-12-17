"""Supplementary Fig. 12: real-data intervals and generated-minus-real differences"""

import os
import pickle
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.gridspec import GridSpec
from scipy import sparse
from watcher.utils import set_figure_params, cm_to_inch
from ..paths import out_dir
from ..style import save_figure
from ..analysis.timeline_length import shard_paths as length_shard_paths
from ..analysis import fidelity_sets

HORIZON = 6
PERCENTILES = (3.125, 6.25, 12.5, 25, 50, 75, 87.5, 93.75, 96.875)
PERCENTILE_LABELS = tuple(f"{p:g}" for p in PERCENTILES)
REAL = "#044F91"
REAL_CI = "#C8CDDA"
EXCLUDES = "#D55E00"
INCLUDES = "#8C96A3"
KS_COLOUR = "0.25"
TITLE, LABEL, TICK = 7, 6, 5


def _interval(draws):
    lo, hi = np.nanpercentile(draws[1:], [2.5, 97.5], axis=0)
    return draws[0], lo, hi


def _item_frame(names, real, diff, kind):
    r0, rlo, rhi = _interval(real)
    d0, dlo, dhi = _interval(diff)
    return pd.DataFrame(
        {
            "item": names,
            "real": r0,
            "real_low": rlo,
            "real_high": rhi,
            "diff": d0,
            "diff_low": dlo,
            "diff_high": dhi,
            "kind": kind,
        }
    )


def _codes(master, W, out):
    patients, codes, blocks, totals, n_rows = fidelity_sets.load_codes_by_horizon()
    masks = fidelity_sets.figure_masks(codes)
    w = fidelity_sets.align(master, patients, W)
    per_draw = [
        fidelity_sets.code_rates(blocks, totals, n_rows, HORIZON, w[b])["volume"]
        for b in range(len(w))
    ]
    for c, category in enumerate(fidelity_sets.CATEGORIES):
        mask = masks[category]
        real = np.stack([r[mask] / den[c, 0] for r, s, den in per_draw])
        sim = np.stack([s[mask] / den[c, 1] for r, s, den in per_draw])
        out.append(
            _item_frame(
                codes[mask],
                real * 100,
                (sim - real) / real[0] * 100,
                f"codes_{category}",
            )
        )


def _labs(master, W, out):
    cooc_codes = fidelity_sets.cooc_codes()
    corr_codes = fidelity_sets.value_codes()
    plotted = fidelity_sets.plotted_codes()
    patients, payloads = fidelity_sets.load_labs_by_horizon()
    w = fidelity_sets.align(master, patients, W).astype(np.float32)
    cooc_table, n_cooc = fidelity_sets.pair_lookup(len(cooc_codes))
    corr_table, n_corr = fidelity_sets.pair_lookup(len(corr_codes))
    n_rows = np.stack([p["n_rows"] for p in payloads]).astype(np.float64)
    real = fidelity_sets.pack_cooccurrence(
        payloads, "real", HORIZON, n_cooc, cooc_table
    )
    sim = fidelity_sets.pack_cooccurrence(payloads, "sim", HORIZON, n_cooc, cooc_table)
    den = w @ n_rows[:, HORIZON, :].astype(np.float32)
    r_rate = ((w @ real) / den[:, [0]]).astype(np.float64)
    s_rate = ((w @ sim) / den[:, [1]]).astype(np.float64)
    names = [
        f"{cooc_codes[a]}|{cooc_codes[b]}"
        for a, b in zip(*np.triu_indices(len(cooc_codes), k=1))
    ]
    with np.errstate(invalid="ignore", divide="ignore"):
        rel = (s_rate - r_rate) / r_rate[0] * 100
    out.append(_item_frame(names, r_rate * 100, rel, "cooccurrence"))
    del real, sim
    real = fidelity_sets.pack_correlation(payloads, "real", HORIZON, n_corr, corr_table)
    sim = fidelity_sets.pack_correlation(payloads, "sim", HORIZON, n_corr, corr_table)
    r_real, _ = fidelity_sets.correlations(w @ real, n_corr)
    r_sim, _ = fidelity_sets.correlations(w @ sim, n_corr)
    figure_pairs = fidelity_sets.figure_pair_names()
    ri, cj = np.triu_indices(len(corr_codes), k=1)
    pair_names = np.array([f"{corr_codes[a]}|{corr_codes[b]}" for a, b in zip(ri, cj)])
    keep = np.array([name in figure_pairs for name in pair_names])
    out.append(
        _item_frame(
            pair_names[keep],
            r_real[:, keep].astype(np.float64),
            (r_sim - r_real)[:, keep].astype(np.float64),
            "correlation",
        )
    )
    del real, sim
    value_index, groups = {}, {}
    for payload in payloads:
        for side in ("real", "sim"):
            block = payload[side]
            for code, value in zip(block["dist_codes"], block["dist_values"]):
                key = (int(code), float(value))
                if key not in value_index:
                    value_index[key] = len(value_index)
                    groups.setdefault(int(code), []).append(value_index[key])
    values_of = np.array([k[1] for k in value_index])
    real = sparse.csr_matrix(
        fidelity_sets.pack_distribution(payloads, "real", HORIZON, value_index)
    )
    sim = sparse.csr_matrix(
        fidelity_sets.pack_distribution(payloads, "sim", HORIZON, value_index)
    )
    rows = []
    for code in sorted(groups):
        if corr_codes[code] not in plotted:
            continue
        positions = np.asarray(groups[code])
        positions = positions[np.argsort(values_of[positions])]
        left = np.asarray(
            (sparse.csr_matrix(w) @ real[:, positions]).todense(), dtype=np.float64
        )
        right = np.asarray(
            (sparse.csr_matrix(w) @ sim[:, positions]).todense(), dtype=np.float64
        )
        with np.errstate(invalid="ignore", divide="ignore"):
            ks = np.max(
                np.abs(
                    np.cumsum(left, 1) / left.sum(1, keepdims=True)
                    - np.cumsum(right, 1) / right.sum(1, keepdims=True)
                ),
                axis=1,
            )
        k0, lo, hi = _interval(ks[:, None])
        rows.append(
            {
                "item": corr_codes[code],
                "real": np.nan,
                "real_low": np.nan,
                "real_high": np.nan,
                "diff": float(k0[0]),
                "diff_low": float(lo[0]),
                "diff_high": float(hi[0]),
                "kind": "ks",
            }
        )
    out.append(pd.DataFrame(rows))


def _weighted_quantiles(hist, values, percentiles):
    cum = np.cumsum(hist, axis=1)
    cum /= cum[:, [-1]]
    return np.stack(
        [values[np.argmax(cum >= p / 100 - 1e-12, axis=1)] for p in percentiles],
        axis=1,
    )


def _lengths(master, W, out):
    ids, real_counts = [], []
    sim = {"simulated_lengths": [], "simulated_entries": []}
    for path in length_shard_paths():
        with open(path, "rb") as f:
            shard = pickle.load(f)
        ids.append(np.asarray(shard["patient_number"]))
        real_counts.append(shard["real_counts"])
        for key in sim:
            sim[key] += list(shard[key])
    ids = np.concatenate(ids)
    real_counts = np.concatenate(real_counts)
    patients, prompt_patient = np.unique(ids, return_inverse=True)
    w = sparse.csr_matrix(fidelity_sets.align(master, patients, W))
    for column, key, kind in (
        (0, "simulated_lengths", "length"),
        (1, "simulated_entries", "entries"),
    ):
        real_v = real_counts[:, HORIZON, column].astype(np.int64)
        sim_rows = [np.asarray(a)[HORIZON].astype(np.int64) for a in sim[key]]
        top = int(max(real_v.max(), max(r.max() for r in sim_rows if r.size))) + 1
        shape = (len(patients), top)
        hr = sparse.coo_matrix(
            (np.ones(real_v.size), (prompt_patient, real_v)), shape=shape
        ).tocsr()
        sp = np.concatenate(
            [np.full(r.size, prompt_patient[i]) for i, r in enumerate(sim_rows)]
        )
        sv = np.concatenate(sim_rows)
        sw = np.concatenate([np.full(r.size, 1.0 / r.size) for r in sim_rows])
        hs = sparse.coo_matrix((sw, (sp, sv)), shape=shape).tocsr()
        values = np.arange(top)
        qr = _weighted_quantiles(np.asarray((w @ hr).todense()), values, PERCENTILES)
        qs = _weighted_quantiles(np.asarray((w @ hs).todense()), values, PERCENTILES)
        qr, qs = qr.astype(float), qs.astype(float)
        out.append(_item_frame([f"p{p:g}" for p in PERCENTILES], qr, qs - qr, kind))


def run_items():
    """Gets real intervals and generated-minus-real differences of every item."""
    master, weights = fidelity_sets.patient_weights()
    W = np.vstack([np.ones((1, weights.shape[1])), weights])
    out = []
    _codes(master, W, out)
    _lengths(master, W, out)
    _labs(master, W, out)
    table = pd.concat(out, ignore_index=True)
    table["excludes_zero"] = (table["diff_low"] > 0) | (table["diff_high"] < 0)
    table.to_pickle(os.path.join(out_dir("sampling_uncertainty"), "items.pkl"))
    print(f"Supplementary Fig. 12 items: {len(table):,}")


def _legend_counts(ax, frame, where="upper right"):
    n_ex = int(frame["excludes_zero"].sum())
    n_in = int((~frame["excludes_zero"]).sum())
    handles = [
        plt.Line2D([], [], marker="o", ls="", ms=2.5, color=EXCLUDES),
        plt.Line2D([], [], marker="o", ls="", ms=2.5, color=INCLUDES),
    ]
    ax.legend(
        handles,
        [f"95% CI excludes 0 ({n_ex:,})", f"95% CI includes 0 ({n_in:,})"],
        loc=where,
        fontsize=TICK,
        frameon=False,
        handletextpad=0.2,
        borderaxespad=0.2,
        labelspacing=0.2,
    )


def _ranked(top, bottom, frame, log, ylabel_top, ylabel_bottom, xlabel, clip=False):
    frame = frame.sort_values("real", kind="stable").reset_index(drop=True)
    x = np.arange(len(frame))
    n = len(frame)
    size = 2.0 if n < 400 else (0.8 if n < 3000 else 0.3)
    alpha = 0.6 if n < 400 else (0.35 if n < 3000 else 0.2)
    lw = 0.5 if n < 400 else 0.3
    low = frame["real_low"].to_numpy()
    if log:
        floor = np.nanmin(frame["real"][frame["real"] > 0]) / 3
        top.set_yscale("log")
        low = np.where(low > 0, low, floor)
    top.vlines(x, low, frame["real_high"], color=REAL_CI, lw=lw, zorder=1)
    top.scatter(x, frame["real"], s=size, color=REAL, lw=0, zorder=2)
    if log:
        top.set_ylim(floor, np.nanmax(frame["real_high"]) * 1.5)
        top.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    colour = np.where(frame["excludes_zero"], EXCLUDES, INCLUDES)
    bottom.vlines(
        x,
        frame["diff_low"],
        frame["diff_high"],
        color=colour,
        lw=lw,
        alpha=alpha,
        zorder=1,
    )
    d = frame["diff"].to_numpy()
    if clip:
        lo = min(np.nanpercentile(frame["diff_low"], 1), -5)
        hi = max(np.nanpercentile(frame["diff_high"], 99), 5)
        pad = 0.04 * (hi - lo)
        lo, hi = lo - pad, hi + pad
        bottom.set_ylim(lo, hi)
        inside = (d >= lo) & (d <= hi)
        bottom.scatter(x[inside], d[inside], s=size, c=colour[inside], lw=0, zorder=2)
        for mask, edge, marker in ((d > hi, hi, "^"), (d < lo, lo, "v")):
            bottom.scatter(
                x[mask],
                np.full(mask.sum(), edge),
                s=size * 3,
                c=colour[mask],
                marker=marker,
                lw=0,
                zorder=2,
                clip_on=False,
            )
    else:
        bottom.scatter(x, d, s=size, c=colour, lw=0, zorder=2)
    bottom.axhline(0, color="0.3", lw=0.5, ls=(0, (3, 2)), zorder=3)
    top.set_ylabel(ylabel_top, fontsize=LABEL)
    bottom.set_ylabel(ylabel_bottom, fontsize=LABEL)
    bottom.set_xlabel(xlabel, fontsize=LABEL)
    for ax in (top, bottom):
        ax.set_xlim(-0.02 * n, 1.02 * n)
    top.tick_params(labelbottom=False)
    _legend_counts(bottom, frame)


def _quantiles(top, bottom, frame, ylabel_top, ylabel_bottom, log):
    x = np.arange(len(frame))
    top.vlines(x, frame["real_low"], frame["real_high"], color=REAL_CI, lw=0.6)
    top.scatter(x, frame["real"], s=6, color=REAL, lw=0, zorder=2)
    if log:
        top.set_yscale("log")
        top.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    for xi, (_, row) in zip(x, frame.iterrows()):
        c = EXCLUDES if row["excludes_zero"] else INCLUDES
        bottom.vlines(xi, row["diff_low"], row["diff_high"], color=c, lw=0.6)
        bottom.scatter(xi, row["diff"], s=6, color=c, lw=0, zorder=2)
    bottom.axhline(0, color="0.3", lw=0.5, ls=(0, (3, 2)))
    bottom.set_xticks(x)
    bottom.set_xticklabels(PERCENTILE_LABELS)
    bottom.set_xlabel("Percentile", fontsize=LABEL)
    top.set_ylabel(ylabel_top, fontsize=LABEL)
    bottom.set_ylabel(ylabel_bottom, fontsize=LABEL)
    for ax in (top, bottom):
        ax.set_xlim(-0.6, len(frame) - 0.4)
    top.tick_params(labelbottom=False)
    _legend_counts(bottom, frame, "upper left")


def _pair(fig, spec):
    top = fig.add_subplot(spec[0])
    bottom = fig.add_subplot(spec[1], sharex=top)
    return top, bottom


def draw_supplementary_figure12():
    """Draws Supplementary Fig. 12."""
    set_figure_params()
    items = pd.read_pickle(os.path.join(out_dir("sampling_uncertainty"), "items.pkl"))
    fig = plt.figure(figsize=(cm_to_inch(18.0), cm_to_inch(16.8)))
    outer = GridSpec(
        3, 1, figure=fig, hspace=0.42, left=0.075, right=0.99, top=0.96, bottom=0.06
    )
    row_a = outer[0].subgridspec(2, 3, hspace=0.08, wspace=0.42)
    row_b = outer[1].subgridspec(2, 3, hspace=0.08, wspace=0.42)
    row_c = outer[2].subgridspec(2, 2, hspace=0.08, wspace=0.25)
    pairs = []
    for col, (kind, title) in enumerate(
        (
            ("codes_diagnosis", "Diagnoses"),
            ("codes_medication", "Medication orders"),
            ("codes_laboratory", "Laboratory tests"),
        )
    ):
        top, bottom = _pair(fig, (row_a[0, col], row_a[1, col]))
        pairs.append([top, bottom])
        frame = items[(items["kind"] == kind) & (items["real"] > 0)]
        _ranked(
            top,
            bottom,
            frame,
            True,
            "Real frequency (%)",
            "Relative difference (%)",
            "Code rank (ordered by real frequency)",
            clip=True,
        )
        top.set_title(title, fontsize=TITLE)
    cooc = items[items["kind"] == "cooccurrence"]
    cooc = cooc[cooc["real"] > 0]
    top, bottom = _pair(fig, (row_b[0, 0], row_b[1, 0]))
    pairs.append([top, bottom])
    _ranked(
        top,
        bottom,
        cooc,
        True,
        "Real frequency (%)",
        "Relative difference (%)",
        "Pair rank (ordered by real frequency)",
        clip=True,
    )
    top.set_title("Laboratory co-occurrence", fontsize=TITLE)
    top, bottom = _pair(fig, (row_b[0, 1], row_b[1, 1]))
    pairs.append([top, bottom])
    _ranked(
        top,
        bottom,
        items[items["kind"] == "correlation"],
        False,
        "Real correlation (r)",
        "Generated − real (r)",
        "Pair rank (ordered by real correlation)",
    )
    top.set_title("Intertest correlation", fontsize=TITLE)
    ks = items[items["kind"] == "ks"].sort_values("diff", kind="stable")
    ks = ks.reset_index(drop=True)
    ax = fig.add_subplot(row_b[:, 2])
    x = np.arange(1, len(ks) + 1)
    ax.vlines(x, ks["diff_low"], ks["diff_high"], color=KS_COLOUR, lw=0.5)
    ax.scatter(x, ks["diff"], s=4, color=KS_COLOUR, lw=0, zorder=2)
    ax.set_ylim(bottom=0)
    ax.set_xlim(0, len(ks) + 1)
    ax.set_xlabel("Laboratory test rank (ordered by KS)", fontsize=LABEL)
    ax.set_ylabel("KS statistic, generated vs real", fontsize=LABEL)
    ax.set_title("Laboratory-value distributions", fontsize=TITLE)
    for col, (kind, title, label_top, label_bottom, log) in enumerate(
        (
            ("length", "Timeline length", "Real length", "Generated − real", True),
            (
                "entries",
                "Temporal entry counts",
                "Real entry count",
                "Generated − real",
                False,
            ),
        )
    ):
        top, bottom = _pair(fig, (row_c[0, col], row_c[1, col]))
        pairs.append([top, bottom])
        frame = items[items["kind"] == kind].reset_index(drop=True)
        _quantiles(
            top,
            bottom,
            frame,
            label_top,
            label_bottom,
            log and (frame["real_low"] > 0).all(),
        )
        top.set_title(title, fontsize=TITLE)
    for pair in pairs:
        fig.align_ylabels(pair)
    for ax in fig.axes:
        ax.tick_params(labelsize=TICK)
        ax.spines[["top", "right"]].set_visible(False)
    for letter, spec in (("a", outer[0]), ("b", outer[1]), ("c", outer[2])):
        y = spec.get_position(fig).y1
        fig.text(
            0.005,
            y + 0.012,
            letter,
            fontsize=8,
            fontweight="bold",
            va="bottom",
            ha="left",
        )
    save_figure(fig, "SupplementaryFigure12", bbox_inches="tight")
    plt.close(fig)


def run():
    """Computes the intermediate results."""
    run_items()


def main():
    """Draws the figure or writes the table."""
    draw_supplementary_figure12()
