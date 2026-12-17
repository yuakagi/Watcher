"""Input and output locations"""

import os

# NOTE: Every location is left empty here. Set them before running.
MC_RUN = ""  # <- Monte Carlo run: patient list, set results and the timelines in 000/
MC = os.path.join(MC_RUN, "000")
DATASET = ""  # <- Preprocessed dataset (watcher.preprocess)
ENTRY_STATS_DATASET = ""  # <- Preprocessed dataset for the entry counts of Fig. 2a
NOTEBOOKS = ""  # <- Summaries written by the first seven modules of ANALYSES
NOTEBOOK_DATA = os.path.join(NOTEBOOKS, "analysis")
BLUEPRINT = ""  # <- Trained model and its vocabulary catalog
RATING_DB = ""  # <- SQLite records of the blinded discrimination tests
PLAUSIBILITY_DB = ""  # <- SQLite records of the plausibility rating
RATING_SCREENSHOT = ""  # <- Screenshot of the rating interface (PNG)
OUT = ""  # <- Output folder
FIGURES = os.path.join(OUT, "figures")
PANELS = os.path.join(OUT, "panels")
TABLES = os.path.join(OUT, "tables")
MAX_WORKERS = int(os.environ.get("MAX_WORKERS", 16))


def example_dir(variable: str) -> str:
    """Resolve a private example number using the Monte Carlo directory layout."""
    number = os.environ.get(variable, "")
    if not (len(number) == 7 and number.isascii() and number.isdigit()):
        raise ValueError(f"Set {variable} to a seven-digit run number (see paper/README.md).")
    return os.path.join(MC_RUN, number[:3], number[3:5], number)


def out_dir(name: str) -> str:
    """Returns an output folder, creating it."""
    path = os.path.join(OUT, name)
    os.makedirs(path, exist_ok=True)
    return path


for _path in (FIGURES, PANELS, TABLES):
    os.makedirs(_path, exist_ok=True)
