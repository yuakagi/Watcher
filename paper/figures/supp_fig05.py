"""Supplementary Fig. 5: the full generated timeline of the example (the listing was laid out by hand from this output)"""

import os
from .supp_fig04 import generated_timeline, listing
from ..paths import FIGURES


def main():
    """Draws the figure or writes the table."""
    df = listing(generated_timeline())
    path = os.path.join(FIGURES, "SupplementaryFigure05.csv")
    df.to_csv(path, index=False)
    print(f"{len(df)} rows -> {path}")
