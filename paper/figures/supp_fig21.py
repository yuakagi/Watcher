"""Supplementary Fig. 21: discrimination and calibration inside strata"""

import os
import zlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from watcher.utils import set_figure_params, cm_to_inch, roc, pr
from watcher.utils.paletes import CUSTOM_PALETTES
from watcher.utils.stats_utils import cluster_bootstrap_indexes
from ..paths import MAX_WORKERS, out_dir
from ..style import panel_title, save_figure
from ..analysis.prompt_predictions import load_predictions, load_axes

N_RESAMPLING = 500
BASE_SEED = 20260920
PERCENTILE = 95
HORIZON = 7
STRATIFIERS = ["overall", "prompt_day_band", "complexity_quartile", "specialty"]
TASK_LABELS = {
    "discharge": "Discharge",
    "death": "Death",
    "RBC_transfusion": "PRBC",
    "PLT_transfusion": "PLTC",
    "anti-MRSA": "anti-MRSA",
    "serum_sodium_<_135_mmol/L": "Na <135",
    "serum_potassium_<_3.5_mmol/L": "K <3.5",
    "neutropenia_<_500_/μL": "ANC <500",
}
STRATA_PATH = os.path.join(out_dir("strata"), "stratified_7d.csv")
JITTER = 0.085
TASKS = list(TASK_LABELS.values())
TASK_COLOURS = list(CUSTOM_PALETTES["rotation_1"]) + [
    CUSTOM_PALETTES["ext_skin_tone"][3]
]
AXES = [
    ("overall", "Pooled", {"all prompts": "all"}),
    (
        "prompt_day_band",
        "Days since admission",
        {"0": "0–1", "1": "2–11", "2": "12–29"},
    ),
    (
        "complexity_quartile",
        "Record complexity",
        {"0": "Q1", "1": "Q2", "2": "Q3", "3": "Q4"},
    ),
    ("specialty", "Specialty", None),
]
SPECIALTY_SHORT = {
    "medical": "Med",
    "surgical": "Surg",
    "paediatrics": "Paed",
    "obstetrics & gynaecology": "ObGyn",
    "emergency": "ER",
    "other": "Other",
}
STATE = {}


def _hash_level(value) -> int:
    return zlib.crc32(str(value).encode())


def _o_e_interval(y, t, patients, seed: int):
    expected = y.sum()
    raw = t.sum() / expected if expected > 0 else np.nan
    _, inverse = np.unique(patients, return_inverse=True)
    n_patients = inverse.max() + 1
    by_patient_t = np.bincount(inverse, weights=t, minlength=n_patients)
    by_patient_y = np.bincount(inverse, weights=y, minlength=n_patients)
    rng = np.random.default_rng(seed)
    picked = rng.integers(0, n_patients, size=(N_RESAMPLING, n_patients))
    numerators = by_patient_t[picked].sum(axis=1)
    denominators = by_patient_y[picked].sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        draws = np.where(denominators > 0, numerators / denominators, np.nan)
    if np.all(np.isnan(draws)):
        return raw, np.nan, np.nan
    low, high = np.nanpercentile(
        draws, [(100 - PERCENTILE) / 2, 100 - (100 - PERCENTILE) / 2]
    )
    return raw, float(low), float(high)


def _n_undefined(y, t, patients, seed: int) -> int:
    order = y.argsort()
    t, clusters = t[order], patients[order]
    undefined = 0
    for idx in cluster_bootstrap_indexes(
        y.shape[0], cluster_ids=clusters, n_resampling=N_RESAMPLING, seed=seed
    ):
        events = t[idx].sum()
        undefined += int(not (0 < events < len(idx)))
    return undefined


def _one_stratum(y, t, patients, seed: int) -> dict:
    n_events = int(t.sum())
    out = {
        "n_prompts": int(y.size),
        "n_events": n_events,
        "event_rate": float(t.mean()),
    }
    if n_events < 1 or y.size - n_events < 1:
        for name in ("auroc", "auprc", "o_e"):
            out[name] = out[f"{name}_low"] = out[f"{name}_high"] = np.nan
        out["n_undefined"] = N_RESAMPLING
        return out
    kwargs = {
        "n_thresholds": None,
        "percentile": PERCENTILE,
        "n_resampling": N_RESAMPLING,
        "max_workers": 1,
        "cluster_ids": patients,
        "seed": seed,
    }
    _, _, auroc, _ = roc(y, t, **kwargs)
    _, _, auprc = pr(y, t, **kwargs)
    o_e = _o_e_interval(y, t, patients, seed)
    for name, values in (("auroc", auroc), ("auprc", auprc), ("o_e", o_e)):
        out[name], out[f"{name}_low"], out[f"{name}_high"] = (float(v) for v in values)
    out["n_undefined"] = _n_undefined(y, t, patients, seed)
    return out


def _strata_cell(stratifier: str, task: str) -> list:
    state = STATE
    task_i = state["tasks"].index(task)
    horizon_i = list(state["horizons"]).index(HORIZON)
    keep = state["keep"][:, task_i]
    column = state["axes"][stratifier].to_numpy()
    rows = []
    for level in pd.unique(column[keep]):
        mask = keep & (column == level)
        seed = (
            BASE_SEED
            + 1_000_000 * (_hash_level(stratifier) % 97)
            + 10_000 * task_i
            + 100 * HORIZON
            + (_hash_level(str(level)) % 97)
        )
        record = _one_stratum(
            state["y"][mask, horizon_i, task_i],
            state["t"][mask, horizon_i, task_i].astype(float),
            state["patients"][mask],
            seed,
        )
        record.update(
            {
                "stratifier": stratifier,
                "level": str(level),
                "task": task,
                "task_label": TASK_LABELS[task],
                "horizon": HORIZON,
            }
        )
        rows.append(record)
    return rows


def run_stratified():
    """Writes AUROC, AUPRC and O/E with patient-level intervals in every stratum at seven days."""
    state = load_predictions()
    axes = load_axes(state["ids"])
    axes["overall"] = "all prompts"
    axes["prompt_day_band"] = np.select(
        [axes["day_of_admission"] <= 1, axes["day_of_admission"] <= 11],
        [0, 1],
        default=2,
    )
    state["axes"] = axes
    STATE.update(state)
    jobs = [(s, t) for s in STRATIFIERS for t in state["tasks"]]
    rows = []
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        for part in executor.map(_strata_cell, *zip(*jobs)):
            rows += part
    frame = pd.DataFrame(rows)
    frame.to_csv(STRATA_PATH, index=False)
    print(
        f"strata: {len(frame)} cells, {int((frame['n_undefined'] == 0).sum())} "
        "with every replicate defined"
    )


def run_stratum_counts():
    """Writes how many drawn strata have an AUROC of at least 0.84 and an O/E ratio of 0.8-1.25."""
    frame = pd.read_csv(STRATA_PATH, dtype={"level": str})
    drawn = frame.loc[frame["n_undefined"] == 0]
    strata = drawn.loc[drawn["stratifier"] != "overall"]
    counts = pd.Series(
        {
            "cells": len(frame),
            "drawn": len(drawn),
            "strata_drawn": len(strata),
            "strata_total": int((frame["stratifier"] != "overall").sum()),
            "auroc_at_least_0.84": int((strata["auroc"] >= 0.84).sum()),
            "o_e_0.8_to_1.25": int(strata["o_e"].between(0.8, 1.25).sum()),
        }
    )
    counts.to_csv(os.path.join(out_dir("strata"), "stratum_counts.csv"))
    print(counts.to_dict())


def _usable(frame, stratifier):
    return frame.loc[
        (frame["stratifier"] == stratifier)
        & (frame["horizon"] == HORIZON)
        & frame["auroc"].notna()
    ]


def _levels(sub, labels):
    if labels is not None:
        present = [k for k in labels if k in set(sub["level"])]
        return present, [labels[k] for k in present]
    order = sorted(set(sub["level"]), key=lambda v: SPECIALTY_SHORT.get(v, str(v)))
    return order, [SPECIALTY_SHORT.get(v, str(v)) for v in order]


def _prevalence_marks(ax, frame):
    position = 0
    for stratifier, _, labels in AXES:
        sub = _usable(frame, stratifier)
        levels, _ = _levels(sub, labels)
        for level in levels:
            block = sub.loc[sub["level"] == level]
            for index, task in enumerate(TASKS):
                row = block.loc[block["task_label"] == task]
                if row.empty:
                    continue
                x = position + (index - (len(TASKS) - 1) / 2) * JITTER
                ax.scatter(
                    x,
                    row["event_rate"].iloc[0],
                    marker="x",
                    s=4,
                    color="0.2",
                    linewidths=0.4,
                    zorder=4,
                )
            position += 1
        position += 0.9


def _spread_panel(ax, frame, column, title, ylabel, reference):
    position = 0
    ticks, tick_labels, spans = [], [], []
    for stratifier, axis_label, labels in AXES:
        sub = _usable(frame, stratifier)
        levels, short = _levels(sub, labels)
        first = position
        for level, label in zip(levels, short):
            block = sub.loc[sub["level"] == level]
            for index, task in enumerate(TASKS):
                row = block.loc[block["task_label"] == task]
                if row.empty:
                    continue
                x = position + (index - (len(TASKS) - 1) / 2) * JITTER
                est = row[column].iloc[0]
                low, high = row[f"{column}_low"].iloc[0], row[f"{column}_high"].iloc[0]
                ax.errorbar(
                    x,
                    est,
                    yerr=[[est - low], [high - est]],
                    fmt="none",
                    ecolor=TASK_COLOURS[index],
                    elinewidth=0.5,
                    capsize=0,
                    alpha=0.9,
                    zorder=2,
                )
                ax.scatter(
                    x,
                    est,
                    s=4.0,
                    color=TASK_COLOURS[index],
                    linewidths=0,
                    alpha=0.95,
                    zorder=3,
                )
            ticks.append(position)
            tick_labels.append(label)
            position += 1
        spans.append((first, position - 1, axis_label))
        position += 0.9
    for _, last, _ in spans[:-1]:
        ax.axvline(last + 0.95, color="0.85", lw=0.5, zorder=0)
    if np.isfinite(reference):
        ax.axhline(reference, color="0.4", lw=0.6, ls=(0, (3, 2)), zorder=1)
    ax.set_xlim(ticks[0] - 1.1, ticks[-1] + 0.7)
    ax.set_xticks(ticks)
    ax.set_xticklabels(tick_labels, fontsize=5)
    ax.tick_params(axis="x", pad=1, length=2)
    ax.set_ylabel(ylabel)
    letter, heading = title.split("   ", 1)
    panel_title(ax, letter, heading)
    ax.set_title(heading, fontsize=ax.title.get_fontsize(), pad=24)
    for first, last, axis_label in spans:
        ax.plot(
            [first - 0.3, last + 0.3],
            [1.05, 1.05],
            color="0.6",
            lw=0.6,
            transform=ax.get_xaxis_transform(),
            zorder=4,
            clip_on=False,
        )
        ax.text(
            (first + last) / 2,
            1.065,
            axis_label,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=5,
            color="0.2",
            linespacing=1.25,
            clip_on=False,
        )


def draw_supplementary_figure21():
    """Draws AUROC, AUPRC and O/E at seven days inside each stratum."""
    set_figure_params()
    frame = pd.read_csv(STRATA_PATH, dtype={"level": str})
    frame = frame.loc[frame["n_undefined"] == 0]
    fig = plt.figure(figsize=(cm_to_inch(18), cm_to_inch(12.0)))
    grid = fig.add_gridspec(
        3,
        1,
        hspace=0.80,
        left=0.065,
        right=0.99,
        top=0.92,
        bottom=0.09,
    )
    ax_a, ax_b, ax_c = (fig.add_subplot(grid[i, 0]) for i in range(3))
    _spread_panel(
        ax_a,
        frame,
        "auroc",
        "a   Discrimination by stratum, AUROC",
        "AUROC at seven days",
        reference=np.nan,
    )
    ax_a.set_ylim(0, 1.006)
    _spread_panel(
        ax_b,
        frame,
        "auprc",
        "b   Discrimination by stratum, AUPRC",
        "AUPRC at seven days",
        reference=np.nan,
    )
    _prevalence_marks(ax_b, frame)
    ax_b.set_ylim(0, 1.006)
    _spread_panel(
        ax_c,
        frame,
        "o_e",
        "c   Calibration by stratum",
        "O/E ratio at seven days",
        reference=1.0,
    )
    ax_c.set_ylim(0, 2.0)
    ax_c.set_yticks([0, 0.5, 1.0, 1.5, 2.0])
    for ax in (ax_a, ax_b, ax_c):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    handles = [
        plt.Line2D([], [], marker="o", ls="", ms=2.6, color=TASK_COLOURS[i], label=task)
        for i, task in enumerate(TASKS)
    ]
    handles.append(
        plt.Line2D(
            [],
            [],
            marker="x",
            ls="",
            ms=2.6,
            color="0.2",
            label="Event rate (AUPRC reference)",
        )
    )
    fig.legend(
        handles=handles,
        frameon=False,
        fontsize=5,
        ncol=9,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        handletextpad=0.3,
        columnspacing=1.4,
    )
    save_figure(fig, "SupplementaryFigure21", bbox_inches="tight")
    plt.close(fig)


def run():
    """Computes the intermediate results."""
    run_stratified()
    run_stratum_counts()


def main():
    """Draws the figure or writes the table."""
    draw_supplementary_figure21()
