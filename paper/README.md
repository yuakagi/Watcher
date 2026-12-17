# Analysis code for the paper

This folder contains the code actually used for the analyses of the paper.

## Selecting examples locally

Set `MC_RUN` in `paper/paths.py`. For the following analyses, provide the
seven-digit directory numbers from that run as environment variables.
Keep leading zeros and store the mapping outside the repository.

| Analysis | Environment variables |
| --- | --- |
| Overlap of the three published examples | `WATCHER_EXAMPLE_COVID19`, `WATCHER_EXAMPLE_RBC_TRANSFUSION`, `WATCHER_EXAMPLE_RESPIRATORY_FAILURE` |
| Supplementary Figures 4 and 5 | `WATCHER_EXAMPLE_NEWBORN` |

A full run needs all four variables. Other analyses can run independently
without them. The mapping is private and specific to the original run.
