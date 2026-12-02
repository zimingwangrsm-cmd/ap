"""Fit the four primary CMFeed conditions from aligned numerical inputs."""
import argparse
import csv
import gzip
from functools import lru_cache
from pathlib import Path

import numpy as np

from model import predict_outer_fold, source_pca
from splits import grouped_folds

from reproduce import MODELS, CONTRASTS

PAIRS = ((0, 1), (0, 2), (1, 2))


def load_inputs(path):
    with np.load(path, allow_pickle=False) as archive:
        data = {
            key: archive[key]
            for key in (
                "groups",
                "domains",
                "shares",
                "controls",
                "visual",
                "publisher_known",
                "observed",
                "concepts",
                "embeddings",
            )
        }
    n = len(data["groups"])
    for name, shape in dict(
        groups=(n,),
        domains=(n,),
        shares=(n,),
        controls=(n, 26),
        visual=(n, 7),
        publisher_known=(n,),
        observed=(n, 3),
        concepts=(n, 3, 14),
        embeddings=(n, 3, 1024),
    ).items():
        if data[name].shape != shape:
            raise ValueError(f"{name} must have shape {shape}")
    if data["domains"].dtype.kind != "U" or data["groups"].dtype.kind != "U":
        raise ValueError("domains and groups must be Unicode strings")
    if data["observed"].dtype != bool or data["publisher_known"].dtype != bool:
        raise ValueError("observed and publisher_known must be boolean")
    if data["shares"].dtype.kind not in "iu" or np.any(data["shares"] < 0):
        raise ValueError("shares must be nonnegative integers")
    if not np.isfinite(data["embeddings"][data["observed"]]).all():
        raise ValueError("Nonfinite observed embedding")
    return data


def design_matrix(d, condition, train):
    domains = np.unique(d["domains"][train])
    indices = np.searchsorted(domains, d["domains"])
    known = np.isin(d["domains"], domains)
    domain_block = np.eye(len(domains) + 1, dtype=np.float32)[
        np.where(known, indices, len(domains))
    ]
    observed = d["observed"]
    concepts = d["concepts"]
    n = len(observed)
    valid = observed[:, :, None] & np.isfinite(concepts)
    source_pairs = [observed[:, a] & observed[:, b] for a, b in PAIRS]
    affect_pairs = [valid[:, a, c] & valid[:, b, c] for a, b in PAIRS for c in (0, 1)]
    masks = np.column_stack(
        [
            observed,
            valid.reshape(n, 42),
            *source_pairs,
            *affect_pairs,
            np.isfinite(d["visual"]),
            d["publisher_known"],
        ]
    )
    blocks = [domain_block, d["controls"], masks, d["visual"]]
    if condition == "CK":
        blocks.append(np.where(valid, concepts, np.nan).reshape(n, 42))
    elif condition == "CP":
        blocks.append(source_pca(d["embeddings"], observed, train))
    elif condition == "CE":
        blocks.append(np.where(observed[:, :, None], d["embeddings"], np.nan).reshape(n, 3072))
    elif condition != "C0":
        raise ValueError(condition)

    x = np.column_stack(blocks).astype(np.float32)
    fit = x[train]
    ok = np.isfinite(fit)
    count = ok.sum(axis=0)
    mean = np.where(ok, fit, 0).sum(axis=0, dtype=np.float64) / np.maximum(count, 1)
    var = np.where(ok, (fit - mean) ** 2, 0).sum(axis=0) / np.maximum(count, 1)
    sd = np.sqrt(var)
    use = (count > 1) & (sd > 1e-10)
    scaled = (x[:, use] - mean[use]) / sd[use]
    return np.where(np.isfinite(x[:, use]), scaled, 0).astype(np.float32)


def _bootstrap_r2(
    y: np.ndarray,
    predictions: np.ndarray,
    group_index: np.ndarray,
    group_count: int,
    draws: int,
    seed: int,
):
    """Use whole-group multiplicities, shared by all conditions and repeats."""
    group_n = np.bincount(group_index, minlength=group_count).astype(np.float64)
    # A common translation preserves weighted means/TSS while avoiding large
    # offsets. The within/between expression also avoids subtracting two large
    # squared sums when computing resampled TSS.
    centered_y = y - np.mean(y)
    group_sum = np.bincount(group_index, weights=centered_y, minlength=group_count)
    group_mean = group_sum / group_n
    group_min = np.full(group_count, np.inf)
    group_max = np.full(group_count, -np.inf)
    np.minimum.at(group_min, group_index, y)
    np.maximum.at(group_max, group_index, y)
    group_within_tss = np.bincount(
        group_index,
        weights=np.square(centered_y - group_mean[group_index]),
        minlength=group_count,
    )
    squared_error = np.square(predictions - y[None, None, :]).reshape(-1, y.size)
    group_sse = np.asarray(
        [
            np.bincount(group_index, weights=errors, minlength=group_count)
            for errors in squared_error
        ]
    )
    rng = np.random.Generator(np.random.PCG64(seed))
    result = np.empty((draws, 5, len(MODELS)), dtype=np.float64)
    accepted = attempts = invalid = 0
    max_attempts = 10 * draws
    while accepted < draws and attempts < max_attempts:
        batch_size = min(128, draws - accepted, max_attempts - attempts)
        # Equivalent to one rng.integers(0, G, size=G) call per attempt.
        sampled = rng.integers(0, group_count, size=(batch_size, group_count))
        multiplicity = np.asarray(
            [np.bincount(indices, minlength=group_count) for indices in sampled],
            dtype=np.float64,
        )
        row_weight = multiplicity * group_n[None, :]
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            weighted_mean = (multiplicity @ group_sum) / np.sum(row_weight, axis=1)
            tss = (
                np.sum(
                    row_weight * np.square(group_mean[None, :] - weighted_mean[:, None]),
                    axis=1,
                )
                + multiplicity @ group_within_tss
            )
            r2 = 1.0 - (multiplicity @ group_sse.T) / tss[:, None]
        valid = (
            np.isfinite(tss)
            & (tss > 0)
            # Summing identical decimal values can leave a tiny positive TSS
            # through roundoff. A constant resampled target is still undefined.
            & (np.max(group_max[sampled], axis=1) > np.min(group_min[sampled], axis=1))
            & np.all(np.isfinite(r2), axis=1)
        )
        # One invalid target TSS/metric rejects all 4 x 5 results together.
        valid_count = int(np.sum(valid))
        result[accepted : accepted + valid_count] = r2[valid].reshape(valid_count, 5, len(MODELS))
        accepted += valid_count
        attempts += batch_size
        invalid += batch_size - valid_count
    if accepted != draws:
        raise ValueError(f"Only {accepted} valid draws in {attempts} attempts")
    return result, attempts, invalid


def write_bootstrap(path, y, predictions, groups):
    if not np.isfinite(predictions).all():
        raise ValueError("Incomplete held-out predictions")
    levels, indices = np.unique(groups, return_inverse=True)
    r2, _, _ = _bootstrap_r2(y, predictions, indices, len(levels), draws=5000, seed=20261025)
    columns = []
    for pair in CONTRASTS:
        left, right = (MODELS.index(k) for k in pair.split("-"))
        columns.append(np.sort((r2[:, :, left] - r2[:, :, right]).mean(axis=1)))
    with gzip.open(path, "xt", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(CONTRASTS)
        writer.writerows(zip(*columns))


def run(d, writer, repeat=None, fold=None, bootstrap=None):
    y = np.log1p(d["shares"].astype(np.float64))
    saved = np.full((5, len(MODELS), len(y)), np.nan) if bootstrap else None
    for r, f, train, test, inner in grouped_folds(d["groups"]):
        if (repeat is not None and repeat != r) or (fold is not None and fold != f):
            continue
        actual = y[test]
        for ci, condition in enumerate(MODELS):

            @lru_cache(maxsize=8)
            def matrix(indices):
                return design_matrix(d, condition, np.frombuffer(indices, dtype=np.int64))

            try:
                predictions = predict_outer_fold(
                    y,
                    train,
                    test,
                    inner,
                    lambda rows: matrix(np.asarray(rows, dtype=np.int64).tobytes()),
                )
            finally:
                matrix.cache_clear()
            if saved is not None:
                saved[r, ci, test] = predictions
            error = predictions - actual
            writer.writerow(
                [
                    r,
                    f,
                    condition,
                    len(test),
                    actual.sum(),
                    (actual**2).sum(),
                    (error**2).sum(),
                    np.abs(error).sum(),
                ]
            )

    if bootstrap:
        write_bootstrap(bootstrap, y, saved, d["groups"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repeat", type=int, choices=range(5))
    parser.add_argument("--fold", type=int, choices=range(5))
    parser.add_argument("--bootstrap", type=Path, help="New .csv.gz file for a complete refit")
    args = parser.parse_args()
    if args.bootstrap and (
        args.fold is not None
        or args.repeat is not None
        or args.bootstrap.exists()
        or args.bootstrap == args.output
    ):
        parser.error("Bootstrap requires all folds and a separate new output file.")
    data = load_inputs(args.inputs)
    with args.output.open("x", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(["repeat", "fold", "condition", "n", "sum_y", "sum_y2", "sse", "sae"])
        run(data, writer, args.repeat, args.fold, args.bootstrap)
