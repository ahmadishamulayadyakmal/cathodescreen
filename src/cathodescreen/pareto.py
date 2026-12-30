"""Pareto dominance for screening. No hidden weights: only directions of preference."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def pareto_mask(values: np.ndarray, maximize: Sequence[bool]) -> np.ndarray:
    """True for rows not dominated by another row. Rows with a missing objective are never optimal.

    A row dominates another when it is at least as good everywhere and strictly better somewhere,
    so exact ties are all kept.
    """
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or values.shape[1] != len(maximize):
        raise ValueError("values must be (n_rows, n_objectives) matching `maximize`")
    mask = np.zeros(len(values), dtype=bool)
    valid = np.flatnonzero(np.isfinite(values).all(axis=1))
    if not len(valid):
        return mask
    cost = np.where(np.asarray(maximize), -values[valid], values[valid])
    # In lexicographic order a row can only be dominated by an earlier one.
    order = np.lexsort(cost.T[::-1])
    front = np.empty((0, cost.shape[1]))
    for i in order:
        row = cost[i]
        dominated = ((front <= row).all(axis=1) & (front < row).any(axis=1)).any()
        if not dominated:
            front = np.vstack([front, row])
            mask[valid[i]] = True
    return mask
