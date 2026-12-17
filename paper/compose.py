"""Stacks rendered panels into the main and supplementary figures"""

import os
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from PIL import Image
from watcher.utils import set_figure_params, cm_to_inch
from .paths import FIGURES, PANELS

WIDTH_CM = 18.0
LETTER_SIZE = 8
TITLE_SIZE = 7
LETTER_GAP_CM = 0.30
TITLE_GAP_CM = 0.40
PLAIN_GAP_CM = 0.20
PANEL_DPI = 700
BLOCKS = {
    "Figure3": [
        (
            "a",
            "Agreement of overall medical event frequency between real and "
            "simulation  (7-day horizon)",
            "fig3_a.png",
        ),
        ("b", "Agreement in different time horizons", "fig3_b.png"),
        (
            "c",
            "Per-prompt prediction of each code against the patient’s observed "
            "future  (7-day horizon)",
            "fig3_c.png",
        ),
    ],
    "Figure4": [
        (None, None, "fig4_ab.png"),
        (None, None, "fig4_cd.png"),
        (None, None, "fig4_ef.png"),
    ],
    "Figure5": [
        ("a", "Distribution of timeline length", "fig5_a.png"),
        ("b", "Number of unique timepoints appearing in a time horizon", "fig5_b.png"),
        ("c", "Calibration of timeline length estimation", "fig5_c.png"),
    ],
    "Figure6": [
        (
            "a",
            "Calibration of simulated medical events within 7-day horizon",
            "fig6_a.png",
        ),
        (
            "b",
            "Quantified calibration performance across different time horizons",
            "fig6_b.png",
        ),
        ("c", "AUPRC and AUROC across different time horizons", "fig6_c_auprc.png"),
        (None, None, "fig6_c_auroc.png"),
    ],
    "SupplementaryFigure6": [
        (
            "a",
            "Agreement of per-timeline occurrence rate of medical events "
            "(7-day horizon)",
            "supp_fig6_a.png",
        ),
        ("b", "Agreement in different time horizons", "supp_fig6_b.png"),
    ],
    "SupplementaryFigure7": [
        ("a", "Laboratory test cooccurrence ($n$ = 7,503)", "supp_fig7_a.png"),
        ("b", "Laboratory test correlation", "supp_fig7_b.png"),
        (
            "c",
            "Similarity of laboratory test result distributions with real "
            "data across different time horizons",
            "supp_fig7_c.png",
        ),
    ],
}


def _gap_for(letter, title) -> float:
    if title:
        return TITLE_GAP_CM
    return LETTER_GAP_CM if letter else PLAIN_GAP_CM


def flatten(src: str, stem: str):
    """Writes a white-background PNG and TIFF of a rendered figure."""
    image = Image.open(src)
    dpi = image.info.get("dpi", (700, 700))
    if image.mode in ("RGBA", "LA", "P"):
        background = Image.new("RGB", image.size, "white")
        rgba = image.convert("RGBA")
        background.paste(rgba, mask=rgba.split()[-1])
        image = background
    image.save(os.path.join(FIGURES, f"{stem}.tiff"), dpi=dpi)
    image.save(os.path.join(FIGURES, f"{stem}.png"), dpi=dpi)


def compose(stem: str):
    """Composes one figure from its panels."""
    blocks = BLOCKS[stem]
    set_figure_params()
    images = [mpimg.imread(os.path.join(PANELS, path)) for _, _, path in blocks]
    sizes_cm = []
    for image in images:
        h, w = image.shape[:2]
        scale = min(1.0, WIDTH_CM / (w / PANEL_DPI * 2.54))
        sizes_cm.append((w / PANEL_DPI * 2.54 * scale, h / PANEL_DPI * 2.54 * scale))
    heights_cm = [
        size[1] + _gap_for(letter, title)
        for size, (letter, title, _) in zip(sizes_cm, blocks)
    ]
    total_cm = sum(heights_cm)
    fig = plt.figure(figsize=(cm_to_inch(WIDTH_CM), cm_to_inch(total_cm)))
    y = 1.0
    for image, (letter, title, _), (w_cm, h_cm) in zip(images, blocks, sizes_cm):
        gap = _gap_for(letter, title) / total_cm
        panel = h_cm / total_cm
        if title:
            fig.text(
                0.5,
                y - gap * 0.55,
                title,
                ha="center",
                va="center",
                fontsize=TITLE_SIZE,
            )
        if letter:
            fig.text(
                0.005,
                y - gap * 0.55,
                letter,
                ha="left",
                va="center",
                fontsize=LETTER_SIZE,
                fontweight="bold",
            )
        x0 = (WIDTH_CM - w_cm) / 2 / WIDTH_CM
        ax = fig.add_axes([x0, y - gap - panel, w_cm / WIDTH_CM, panel])
        ax.imshow(image)
        ax.axis("off")
        y -= gap + panel
    src = os.path.join(PANELS, f"{stem}.png")
    fig.savefig(src, dpi=700)
    plt.close(fig)
    flatten(src, stem)
    print(f"{stem}: {WIDTH_CM:.1f} x {total_cm:.2f} cm")


def main():
    """Draws the figure or writes the table."""
    for stem in BLOCKS:
        compose(stem)
