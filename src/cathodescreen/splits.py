"""Leakage-safe grouping and splits.

``framework_group`` is the connected component of electrodes that share either a reduced framework
formula (which covers every polymorph and every ion concentration of a host) or any underlying
material ID (which links hosts reused across working ions). It is therefore at least as strict as a
composition-group split.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence

import numpy as np
from sklearn.model_selection import GroupKFold


def connected_groups(keys_per_row: Sequence[Iterable[str]]) -> np.ndarray:
    """Integer group per row; rows sharing any key, directly or transitively, share a group."""
    parent = list(range(len(keys_per_row)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    owner: dict[str, int] = {}
    for row, keys in enumerate(keys_per_row):
        for key in keys:
            if key in owner:
                a, b = find(owner[key]), find(row)
                if a != b:
                    parent[max(a, b)] = min(a, b)
            else:
                owner[key] = row
    roots = [find(i) for i in range(len(parent))]
    relabel = {root: n for n, root in enumerate(dict.fromkeys(roots))}
    return np.array([relabel[r] for r in roots], dtype=np.int64)


def grouped_folds(
    groups: Sequence, n_splits: int = 5, seed: int = 0
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """GroupKFold over seeded, shuffled group labels, with an explicit leakage check."""
    groups = np.asarray(groups)
    unique, codes = np.unique(groups, return_inverse=True)
    codes = np.random.default_rng(seed).permutation(len(unique))[codes]
    for train, test in GroupKFold(n_splits).split(codes, groups=codes):
        assert_no_leakage(groups, train, test)
        yield train, test


def assert_no_leakage(groups: Sequence, train: np.ndarray, test: np.ndarray) -> None:
    groups = np.asarray(groups)
    shared = np.intersect1d(groups[train], groups[test])
    if len(shared):
        raise AssertionError(f"{len(shared)} groups appear in both train and test")
