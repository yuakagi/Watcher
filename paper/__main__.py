"""Runs the analyses and draws the figures and tables of the paper

Usage:
    python -m paper                    # every analysis, then every figure and table
    python -m paper fig3 supp_table07  # only these figures or tables, from saved results
    python -m paper --run supp_fig22   # also recompute the analyses of these modules
"""

import importlib
import sys

ANALYSES = (
    "analysis.baseline_table",
    "analysis.entry_stats",
    "analysis.code_prevalence",
    "analysis.timeline_baselines",
    "analysis.lab_distribution",
    "analysis.lab_correlation",
    "analysis.lab_cooccurrence",
    "analysis.code_brier",
    "figures.supp_fig13",
    "analysis.timeline_length",
    "analysis.fidelity_sets",
    "figures.fig4",
    "figures.supp_fig12",
    "analysis.event_indicators",
    "analysis.event_metrics",
    "figures.fig6",
    "analysis.prompt_predictions",
    "figures.supp_fig21",
    "analysis.calibration_tables",
    "figures.supp_fig09",
    "analysis.first_day",
    "analysis.competing_events",
    "analysis.next_lab_value",
    "analysis.treatment_gru",
    "analysis.treatment_labs",
    "figures.supp_fig22",
    "analysis.blinded_test",
    "analysis.memorization",
    "analysis.cohort",
    "analysis.persistence",
    "analysis.logistic_baseline",
    "analysis.next_lab_value_effects",
    "analysis.random_day",
    "analysis.recalibrated_reference",
    "analysis.testing_process",
    "analysis.zero_predictions",
    "analysis.gru_attributions",
    "analysis.gru_differences",
    "analysis.gru_negative_control",
    "analysis.blinded_test_repeat",
    "analysis.plausibility",
    "analysis.plausibility_training",
    "analysis.diversity",
    "analysis.prefix_attack",
    "analysis.example_overlap",
)
OUTPUTS = (
    "figures.fig2",
    "figures.fig3",
    "figures.fig4",
    "figures.fig5",
    "figures.fig6",
    "figures.supp_fig02",
    "figures.supp_fig04",
    "figures.supp_fig05",
    "figures.supp_fig06",
    "figures.supp_fig07",
    "figures.supp_fig08",
    "figures.supp_fig09",
    "figures.supp_fig12",
    "figures.supp_fig13",
    "figures.supp_fig14",
    "figures.supp_fig15",
    "figures.supp_fig16",
    "figures.supp_fig17",
    "figures.supp_fig18",
    "figures.supp_fig19",
    "figures.supp_fig20",
    "figures.supp_fig21",
    "figures.supp_fig22",
    "figures.supp_fig23",
    "figures.supp_fig24",
    "figures.supp_fig25",
    "tables.supp_table02",
    "tables.supp_table03",
    "tables.supp_table04",
    "tables.supp_table06",
    "tables.supp_table07",
    "tables.supp_table08",
    "tables.supp_table09",
    "tables.supp_table10",
    "tables.supp_table11",
    "tables.supp_table12",
    "tables.supp_table13",
    "tables.supp_table14",
)


def _module(name: str):
    """Imports a module of this package by its short or dotted name."""
    if "." not in name:
        name = ("tables." if name.startswith("supp_table") else "figures.") + name
    return importlib.import_module(f"{__package__}.{name}")


def main():
    args = sys.argv[1:]
    compute = "--run" in args
    names = [a for a in args if a != "--run"]
    if not names:
        for name in ANALYSES:
            print(f"===== {name}")
            _module(name).run()
        names, compute = list(OUTPUTS), False
    for name in names:
        module = _module(name)
        print(f"===== {name}")
        if compute and hasattr(module, "run"):
            module.run()
        if hasattr(module, "main"):
            module.main()


if __name__ == "__main__":
    main()
