"""Fig. 2a, b: data entries and vocabulary (panel c is a capture of the simulation visualizer)"""

import os
import json
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from watcher.utils import set_figure_params, cm_to_inch
from ..paths import NOTEBOOKS, BLUEPRINT, PANELS

ENTRY_LABELS = {
    "dx_code": "Diagnoses",
    "token": "Special tokens",
    "time_progression": "Time progressions",
    "med_code": "Medications",
    "numeric": "Numeric test results",
    "lab_code": "Laboratory tests",
}
VOCAB_LABELS = {
    "all_special_tokens": "Special tokens",
    "diagnosis_code": "Diagnoses",
    "medication_code": "Medications",
    "lab_test_code": "Laboratory tests",
    "numeric_lab_values": "Numeric test results",
    "timedelta": "Time progressions",
}
N_STRUCTURAL_TOKENS = 5  # <- [PAD], [MED], [DX], [LAB], [PRV] are not entries
ENTRY_COLORS = [
    "#eb6d00",  # <- Diagnoses
    "#a84e94",  # <- Special tokens
    "#9aa415",  # <- Time progressions
    "#eac750",  # <- Medications
    "#009aa3",  # <- Numeric test results
    "#c43d3d",  # <- Laboratory tests
]
VOCAB_COLORS = [
    "#eb6d00",  # <- Non-provisional diagnoses
    "#fbc07f",  # <- Provisional diagnoses
    "#c43d3d",  # <- Laboratory tests
    "#eac750",  # <- Medications
    "#9aa415",  # <- Time progressions
    "#009aa3",  # <- Numeric test results
    "#a84e94",  # <- Special tokens
]


def entry_counts() -> pd.DataFrame:
    """Counts the data entries of the training timelines by type."""
    with open(os.path.join(NOTEBOOKS, "random_stats.json"), "r") as f:
        info = json.load(f)
    df = pd.DataFrame.from_dict(info["train"]["entry_details"], orient="index")
    df = df.reset_index()
    df.columns = ["label", "count"]
    df = df.sort_values("count", ascending=True)
    df["label"] = df["label"].replace(ENTRY_LABELS)
    return df


def vocabulary_counts() -> pd.DataFrame:
    """Counts the vocabulary entries by type."""
    catalogs = os.path.join(BLUEPRINT, "catalogs")
    catalog = pd.read_csv(os.path.join(catalogs, "watcher_catalog.csv"))
    with open(os.path.join(catalogs, "catalog_info.json"), "r") as f:
        indexes = json.load(f)["all_indexes"]
    counts = {}
    for key, label in VOCAB_LABELS.items():
        entries = catalog.loc[indexes[key], "text"]
        if label == "Special tokens":
            counts[label] = len(entries) - N_STRUCTURAL_TOKENS
        elif label == "Diagnoses":
            n_prv = int(entries.str.endswith("(prov.)").sum())
            counts["Non-provisional diagnoses"] = len(entries) - n_prv
            counts["Provisional diagnoses"] = n_prv
        else:
            counts[label] = len(entries)
    df = pd.DataFrame.from_dict(counts, orient="index").reset_index()
    df.columns = ["label", "count"]
    df = df.sort_values("count", ascending=False)
    return df


def draw_figure2_panel_a():
    """Draws the number of data entries by type."""
    df = entry_counts()
    set_figure_params(dpi=1000)
    fig, ax = plt.subplots(figsize=(cm_to_inch(9), cm_to_inch(5)))
    bars = ax.barh(y=df["label"], width=df["count"], color=ENTRY_COLORS)
    ax.bar_label(bars, fmt="{:,.0f}".format, padding=3)
    ax.tick_params(
        axis="x", which="both", top=True, bottom=False, labeltop=True, labelbottom=False
    )
    ax.xaxis.tick_top()
    ax.xaxis.set_major_formatter(
        FuncFormatter(lambda x, _: "0" if x == 0 else f"{x/1e6:.0f}M")
    )
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    path = os.path.join(PANELS, "fig2_a.svg")
    fig.savefig(path, format="svg", transparent=True, bbox_inches="tight")
    plt.close(fig)
    print(f"Total data entries: {df['count'].sum():,}")
    print(f"-> {path}")


def draw_figure2_panel_b():
    """Draws the vocabulary composition."""
    df = vocabulary_counts()
    set_figure_params(dpi=1000)
    fig, ax = plt.subplots(figsize=(cm_to_inch(9), cm_to_inch(9)))
    wedges, texts, autotexts = ax.pie(
        df["count"],
        labels=df["label"],
        colors=VOCAB_COLORS,
        autopct="%1.1f%%",
        startangle=0,
        radius=0.5,
        counterclock=False,
        labeldistance=1.2,
        explode=[0, 0, 0, 0, 0, 0.05, 0.08],
        pctdistance=0.6,
    )
    # NOTE: The two smallest wedges are too thin for their labels; shift them by hand.
    for autotext, label in zip(autotexts, df["label"]):
        x, y = autotext.get_position()
        if label.startswith("Special token"):
            autotext.set_position((x + 0.2, y - 0.05))
        elif label.startswith("Numeric"):
            autotext.set_position((x + 0.05, y))
    renderer = fig.canvas.get_renderer()
    for text, value in zip(texts, df["count"].values):
        x, y = text.get_position()
        if text.get_text().startswith("Special token"):
            text.set_position((x + 0.03, y - 0.05))  # <- Lowered off the thin wedge
        else:
            text.set_y(y + 0.035)
        bbox = text.get_window_extent(renderer=renderer)
        x_data, y_data = ax.transData.inverted().transform(
            ((bbox.x0 + bbox.x1) / 2, bbox.y0)
        )
        text.set_y(text.get_position()[1] + 0.035)
        ax.text(x_data, y_data, f"({value:,})", ha="center", va="center")
    path = os.path.join(PANELS, "fig2_b.svg")
    fig.savefig(path, format="svg", transparent=True, bbox_inches="tight")
    plt.close(fig)
    print(f"Vocabulary size: {df['count'].sum():,}")
    print(f"-> {path}")


def main():
    """Draws the figure or writes the table."""
    draw_figure2_panel_a()
    draw_figure2_panel_b()
