"""Supplementary Fig. 8: clinical event probabilities across tasks and horizons"""

from .fig6 import draw_supplementary_figure8, load_plot_data


def main():
    """Draws the figure or writes the table."""
    draw_supplementary_figure8(load_plot_data())
