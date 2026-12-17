"""Utils for interval estimation"""

import numpy as np


def _has_missing(values: np.ndarray) -> bool:
    """Checks if an array of identifiers has any missing entry.

    Args:
        values (np.ndarray): The identifiers.

    Returns:
        bool: True if anything is missing.
    """
    if values.dtype.kind == "f":
        return bool(np.isnan(values).any())
    if values.dtype.kind == "O":
        return any(v is None or (isinstance(v, float) and np.isnan(v)) for v in values)
    return False  # <- integer and string dtypes cannot hold a missing value


def group_rows_by_cluster(cluster_ids: np.ndarray) -> list:
    """Groups row indexes by the cluster each row belongs to.

    Args:
        cluster_ids (np.ndarray): One cluster identifier per row.

    Returns:
        groups (list): One array of row indexes per cluster. Row order within a
            cluster is preserved.

    Raises:
        ValueError: If any identifier is missing. A missing value does not equal
            itself, so each such row would otherwise become its own cluster.
    """
    cluster_ids = np.asarray(cluster_ids)
    if cluster_ids.ndim != 1:
        raise ValueError(f"cluster_ids must be 1-D, got shape {cluster_ids.shape}.")
    if cluster_ids.size == 0:
        return []
    if _has_missing(cluster_ids):
        raise ValueError(
            "cluster_ids contains missing values. Every row needs a cluster."
        )
    # Stable sort to keep the row order inside each cluster
    order = np.argsort(cluster_ids, kind="stable")
    sorted_ids = cluster_ids[order]
    is_new = np.concatenate(([True], sorted_ids[1:] != sorted_ids[:-1]))
    starts = np.flatnonzero(is_new)
    ends = np.append(starts[1:], sorted_ids.size)
    return [order[s:e] for s, e in zip(starts, ends)]


def cluster_bootstrap_indexes(
    n_rows: int,
    cluster_ids: np.ndarray = None,
    n_resampling: int = 1000,
    seed: int = None,
):
    """Yields the row indexes of one bootstrap replicate at a time.

    With cluster_ids, clusters are drawn with replacement and every row of each
    drawn cluster is taken. Without them, rows are drawn directly.

    NOTE:
        Rows from one patient are not independent (e.g., prompts from successive
        days of the same admission). Resampling rows in that case makes the
        intervals too narrow, so pass the patient IDs as cluster_ids.

    Args:
        n_rows (int): Number of rows in the data being resampled.
        cluster_ids (np.ndarray): One cluster identifier per row, usually the
            patient. None resamples rows instead of clusters.
        n_resampling (int): Number of replicates to yield.
        seed (int): Seed for the replicates.

    Yields:
        np.ndarray: Row indexes for one replicate.
    """
    if n_rows <= 0:
        raise ValueError(f"n_rows must be positive, got {n_rows}.")
    if n_resampling <= 0:
        raise ValueError(f"n_resampling must be positive, got {n_resampling}.")
    rng = np.random.default_rng(seed)

    if cluster_ids is None:
        for _ in range(n_resampling):
            yield rng.integers(0, n_rows, n_rows)
        return

    cluster_ids = np.asarray(cluster_ids)
    if cluster_ids.size != n_rows:
        raise ValueError(
            f"cluster_ids has {cluster_ids.size} entries for {n_rows} rows."
        )
    groups = group_rows_by_cluster(cluster_ids)
    n_clusters = len(groups)
    if n_clusters == 0:
        raise ValueError("No clusters found in cluster_ids.")

    for _ in range(n_resampling):
        picked = rng.integers(0, n_clusters, n_clusters)  # <- as many as observed
        yield np.concatenate([groups[c] for c in picked])
