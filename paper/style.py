"""Panel labels and figure saving"""

import os
import matplotlib.figure as mfigure
from .paths import FIGURES

LABEL_SIZE = 8
TITLE_SIZE = 7
HEADING_GAP_CM = 0.35
_LABELS = "_panel_labels"
_PLACED = "_panel_label_texts"
_ALIGNED = "_panel_label_columns"


def panel_title(ax, label: str, title: str):
    """Sets a centred title and registers the panel letter."""
    ax.set_title(title, fontsize=TITLE_SIZE)
    panel_label([ax], label, above=not title)


def panel_label(axes: list, label: str, above: bool = False, heading: str = None):
    """Registers a letter for the top left corner of the axes' box."""
    fig = axes[0].figure
    if not hasattr(fig, _LABELS):
        setattr(fig, _LABELS, [])
    getattr(fig, _LABELS).append((list(axes), label, above, heading))


def align_panel_labels(fig, labels: str):
    """Aligns the given letters on one left edge."""
    if not hasattr(fig, _ALIGNED):
        setattr(fig, _ALIGNED, [])
    getattr(fig, _ALIGNED).append(set(labels))


def place_panel_labels(fig):
    """Draws every registered letter."""
    for text in getattr(fig, _PLACED, []):
        text.remove()
    renderer = fig.canvas.get_renderer()
    to_figure = fig.transFigure.inverted()
    placed = []
    gap = HEADING_GAP_CM / 2.54 / fig.get_size_inches()[0]
    corners = {}
    for axes, label, above, heading in getattr(fig, _LABELS, []):
        boxes = [ax.get_tightbbox(renderer) for ax in axes]
        corners[label] = to_figure.transform(
            (min(b.x0 for b in boxes), max(b.y1 for b in boxes))
        )
    for column in getattr(fig, _ALIGNED, []):
        left = min(corners[label][0] for label in column if label in corners)
        for label in column:
            if label in corners:
                corners[label] = (left, corners[label][1])
    for axes, label, above, heading in getattr(fig, _LABELS, []):
        x0, y1 = corners[label]
        va = "bottom" if above else "top"
        placed.append(
            fig.text(
                x0,
                y1,
                label,
                fontsize=LABEL_SIZE,
                fontweight="bold",
                ha="left",
                va=va,
            )
        )
        if heading:
            placed.append(
                fig.text(x0 + gap, y1, heading, fontsize=TITLE_SIZE, ha="left", va=va)
            )
    setattr(fig, _PLACED, placed)


_savefig = mfigure.Figure.savefig


def _savefig_with_labels(fig, *args, **kwargs):
    if getattr(fig, _LABELS, None):
        place_panel_labels(fig)
    return _savefig(fig, *args, **kwargs)


mfigure.Figure.savefig = _savefig_with_labels


def save_figure(fig, stem: str, bbox_inches=None, pad_inches: float = 0.02):
    """Saves a submission figure as a 700-dpi PNG and a PDF."""
    kwargs = {"pad_inches": pad_inches}
    if bbox_inches is not None:
        kwargs["bbox_inches"] = bbox_inches
    fig.savefig(
        os.path.join(FIGURES, f"{stem}.pdf"),
        format="pdf",
        transparent=False,
        facecolor="white",
        **kwargs,
    )
    fig.savefig(
        os.path.join(FIGURES, f"{stem}.png"),
        format="png",
        dpi=700,
        facecolor="white",
        **kwargs,
    )
    print(f"{stem} -> {FIGURES}")
