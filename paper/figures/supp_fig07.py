"""Supplementary Fig. 7: laboratory test data across time horizons"""

from ..compose import compose
from .fig4 import draw_figure4_panels


def main():
    """Draws the figure or writes the table."""
    draw_figure4_panels()
    compose("SupplementaryFigure7")
