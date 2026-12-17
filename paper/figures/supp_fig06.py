"""Supplementary Fig. 6: per-timeline occurrence rates of medical events"""

from ..compose import compose
from .fig3 import draw_figure3_panels


def main():
    """Draws the figure or writes the table."""
    draw_figure3_panels()
    compose("SupplementaryFigure6")
