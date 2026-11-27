"""Nested cross-validation for records linked by a common dependency group."""

from dataclasses import dataclass
from hashlib import sha256
import json
from math import ceil

import numpy as np
from sklearn.model_selection import GroupKFold


OUTER_SEEDS = (20261020, 20261021, 20261022, 20261023, 20261024)


@dataclass
class InnerFold:
    train: np.ndarray
    validation: np.ndarray
    fit: np.ndarray
    stop: np.ndarray


def _digest(parts):
    packed = json.dumps(parts, ensure_ascii=False, separators=(",", ":"))
    return sha256(packed.encode("utf-8")).digest()


def _seed(outer_seed, outer_fold, inner_fold, stage):
    return int.from_bytes(_digest([outer_seed, outer_fold, inner_fold, stage])[:4], "big")


def grouped_folds(groups):
    """Yield (repeat, fold, train, test, inner folds); groups are string labels."""
    groups = np.asarray(groups)
    if groups.ndim != 1 or not all(isinstance(g, str) and g for g in groups):
        raise ValueError("Expected one nonempty group label per row.")

    for repeat, seed in enumerate(OUTER_SEEDS):
        outer = GroupKFold(n_splits=5, shuffle=True, random_state=seed)
        for fold, (train, test) in enumerate(outer.split(groups, groups=groups)):
            inner_seed = _seed(seed, fold, -1, "inner")
            inner = GroupKFold(n_splits=3, shuffle=True, random_state=inner_seed)
            folds = []
            for i, (tr, va) in enumerate(inner.split(train, groups=groups[train])):
                rows = train[tr]
                labels = set(groups[rows])
                stop_seed = _seed(seed, fold, i, "stop")
                ordered = sorted(labels, key=lambda g: (_digest([stop_seed, g]), g))
                stop_labels = ordered[:ceil(0.10 * len(ordered))]
                stop = np.isin(groups[rows], stop_labels)
                folds.append(InnerFold(rows, train[va], rows[~stop], rows[stop]))
            yield repeat, fold, train, test, folds
