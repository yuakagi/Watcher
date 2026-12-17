"""Supplementary Fig. 25: memorization, diversity and membership inference"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from watcher.utils import set_figure_params, cm_to_inch
from watcher.utils.paletes import CUSTOM_PALETTES
from ..analysis import memorization as mem
from ..style import panel_title
from ..paths import FIGURES, out_dir

PREFIX_RUN = "memorization/prefix_attack"
KS = (1, 2, 4, 8, 16, 32, 64, 128, 256)
BINS = (("1–5", 1, 5), ("6–20", 6, 20), ("≥21", 21, None))
EXPECTED = {
    "1–5": ((74, 133), (57, 144)),
    "6–20": ((54, 223), (40, 211)),
    "≥21": ((12, 1431), (12, 1435)),
}
N_RESAMPLING = 2000
SEED = 20261202
TRAINING = CUSTOM_PALETTES["ac_red"][3]
VALIDATION = CUSTOM_PALETTES["bg_gray"][4]


def _inset_diversity(ax):
    """Draws the distance between generated windows of one prompt and to the real one."""
    s = pd.read_csv(
        os.path.join(out_dir("memorization/diversity"), "summary.csv"),
        index_col="measure",
    )
    ax.set_ylim(0, 45)
    inset = ax.inset_axes([0.6, 0.62, 0.38, 0.33])
    rows = (
        ("within_generated", "Generated\nvs generated", mem.GENERATED),
        ("generated_to_real", "Generated\nvs real", mem.REAL),
    )
    for x, (measure, _, colour) in enumerate(rows):
        est, low, high = s.loc[measure, ["mean", "low", "high"]]
        inset.errorbar(
            x,
            est,
            yerr=[[est - low], [high - est]],
            fmt="o",
            ms=2.4,
            color=colour,
            elinewidth=0.7,
            capsize=0,
        )
    inset.set_xticks([0, 1])
    inset.set_xticklabels([label for _, label, _ in rows], fontsize=5)
    inset.set_xlim(-0.6, 1.6)
    inset.set_ylim(0.46, 0.55)
    inset.set_yticks([0.47, 0.50, 0.53])
    inset.tick_params(labelsize=5, length=2)
    inset.set_ylabel("Mean Jaccard\ndistance", fontsize=5)
    inset.set_title("Same prompt", fontsize=5, pad=2)
    for side in ("top", "right"):
        inset.spines[side].set_visible(False)


def _panel_k(ax):
    """Draws the AUROC of the prefix-prompting attack by the number of trajectories."""
    with open(os.path.join(out_dir(PREFIX_RUN), "results.json")) as f:
        r = json.load(f)
    keys = [f"min_event_distance_k{k}" for k in KS[:-1]] + ["min_event_distance"]
    est = np.array([r[k]["auroc_eval_original"] for k in keys])
    low = np.array([r[k]["auroc_eval_original_ci"][0] for k in keys])
    high = np.array([r[k]["auroc_eval_original_ci"][1] for k in keys])
    ax.axhline(0.5, color="0.6", lw=0.6, ls=(0, (3, 2)), zorder=1)
    ax.errorbar(
        KS,
        est,
        yerr=[est - low, high - est],
        fmt="o-",
        ms=2.6,
        lw=0.7,
        color=mem.MAIN,
        elinewidth=0.7,
        capsize=0,
        zorder=3,
    )
    ax.set_xscale("log", base=2)
    ax.set_xticks(KS)
    ax.set_xticklabels([str(k) for k in KS])
    ax.set_xlim(0.7, 360)
    ax.set_ylim(0.45, 0.6)
    ax.set_xlabel("Generated trajectories per patient")
    ax.set_ylabel("AUROC, training vs validation patients")
    panel_title(ax, "e", "Prefix-prompting attack")
    print("e:", dict(zip(KS, est.round(3))))


def _boot_share(hit: np.ndarray, rng) -> tuple:
    """Gets a share and its patient-level bootstrap 95% CI."""
    draws = [
        hit[rng.integers(0, hit.size, hit.size)].mean() for _ in range(N_RESAMPLING)
    ]
    return hit.mean(), *np.percentile(draws, [2.5, 97.5])


def _panel_exact(ax):
    """Draws the share of patients whose continuation was matched as an event set, by window length."""
    scores = pd.read_pickle(os.path.join(out_dir(PREFIX_RUN), "scores.pkl"))
    ev = scores[scores["split"] == "eval"]
    rng = np.random.default_rng(SEED)
    x = np.arange(len(BINS))
    for offset, label, colour, name in (
        (-0.12, 1, TRAINING, "Training patients"),
        (0.12, 0, VALIDATION, "Validation patients"),
    ):
        rows = []
        for bin_name, lo, hi in BINS:
            n = ev["n_real_events"]
            g = ev[(ev["label"] == label) & (n >= lo) & ((n <= hi) if hi else True)]
            hit = (g["min_event_distance"] == 0).to_numpy()
            expected = EXPECTED[bin_name][0 if label == 1 else 1]
            assert (int(hit.sum()), hit.size) == expected, (bin_name, label)
            rows.append(_boot_share(hit, rng))
        est, low, high = (100 * np.array(v) for v in zip(*rows))
        ax.errorbar(
            x + offset,
            est,
            yerr=[est - low, high - est],
            fmt="o",
            ms=2.6,
            color=colour,
            elinewidth=0.7,
            capsize=0,
            label=name,
            zorder=3,
        )
        print("f:", name, est.round(1), low.round(1), high.round(1))
    ax.set_xticks(x)
    ax.set_xticklabels([b for b, _, _ in BINS])
    ax.set_xlim(-0.5, len(BINS) - 0.5)
    ax.set_ylim(0, 70)
    ax.set_xlabel("Events in the real 7-day continuation")
    ax.set_ylabel("Patients with an event-set match (%)")
    ax.legend(frameon=False, fontsize=5, loc="upper right", handletextpad=0.2)
    panel_title(ax, "f", "Event-set match with the patient’s own continuation")


def _save(fig, stem: str):
    """Saves a figure as a 700-dpi PNG and a PDF."""
    for fmt, kwargs in (("pdf", {"transparent": False}), ("png", {"dpi": 700})):
        fig.savefig(
            os.path.join(FIGURES, f"{stem}.{fmt}"),
            format=fmt,
            facecolor="white",
            bbox_inches="tight",
            pad_inches=0.02,
            **kwargs,
        )
    print(f"{stem} -> {FIGURES}")


def draw_supplementary_figure25():
    """Draws memorization, diversity and membership inference."""
    set_figure_params()
    fig, axes = plt.subplots(
        3,
        2,
        figsize=(cm_to_inch(18), cm_to_inch(17)),
        gridspec_kw={"height_ratios": [1, 1.15, 0.9]},
    )
    mem._panel_nearest(axes[0, 0])
    _inset_diversity(axes[0, 0])
    mem._panel_runs(axes[0, 1])
    mem._panel_roc(
        axes[1, 0],
        "distance",
        "c",
        "Membership inference: distance to generated windows",
    )
    mem._panel_roc(axes[1, 1], "loss", "d", "Membership inference: model loss")
    for ax in axes[1]:
        ax.set_aspect("auto")
    _panel_k(axes[2, 0])
    _panel_exact(axes[2, 1])
    for ax in axes.flat:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.tight_layout(w_pad=3.0, h_pad=2.0)
    _save(fig, "SupplementaryFigure25")
    plt.close(fig)


def main():
    """Draws the figure or writes the table."""
    draw_supplementary_figure25()
