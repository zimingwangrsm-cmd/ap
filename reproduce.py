"""Reconstruct Table 2 and conditional paired comparisons from aggregate records."""
import argparse
import csv
import gzip
import math
import statistics as st
from pathlib import Path

RESOURCE = Path(__file__).resolve().parent / "resources"
MODELS = ("C0", "CK", "CP", "CE")
METRICS = ("R2", "RMSE", "MAE")
CONTRASTS = ("CK-C0", "CP-C0", "CE-C0", "CK-CP", "CE-CK", "CE-CP")


def repeat_metrics(path):
    with path.open(newline="") as f:
        folds = list(csv.DictReader(f))
    cells = {(int(x["repeat"]), int(x["fold"]), x["condition"]) for x in folds}
    if len(folds) != 100 or cells != {
        (r, f, m) for r in range(5) for f in range(5) for m in MODELS
    }:
        raise ValueError("Expected one row per repeat, fold and condition.")
    result = {m: [] for m in MODELS}
    for repeat in range(5):
        for model in MODELS:
            rows = [x for x in folds if int(x["repeat"]) == repeat and x["condition"] == model]
            n, sy, sy2, sse, sae = (
                math.fsum(float(row[k]) for row in rows)
                for k in ("n", "sum_y", "sum_y2", "sse", "sae")
            )
            tss = sy2 - sy**2 / n
            if n != 1873 or tss <= 0 or sse < 0 or sae < 0:
                raise ValueError("Invalid pooled fold totals.")
            result[model].append((1 - sse / tss, math.sqrt(sse / n), sae / n))
    return result


def paired_comparisons(metrics, path):
    with gzip.open(path, "rt", newline="") as f:
        records = list(csv.DictReader(f))
    if len(records) != 5000 or tuple(records[0]) != CONTRASTS:
        raise ValueError("Expected 5,000 archived bootstrap estimates per contrast.")
    results = []
    for name in CONTRASTS:
        left, right = name.split("-")
        difference = st.mean(a[0] - b[0] for a, b in zip(metrics[left], metrics[right]))
        draws = [float(r[name]) for r in records]
        quantiles = st.quantiles(draws, n=40, method="inclusive")
        p = (1 + sum(abs(x - difference) >= abs(difference) for x in draws)) / (1 + len(draws))
        results.append(
            dict(contrast=name, delta=difference, low=quantiles[0], high=quantiles[-1], p=p)
        )
    ceiling = 1.0
    for rank, row in reversed(list(enumerate(sorted(results, key=lambda v: v["p"]), 1))):
        ceiling = min(ceiling, row["p"] * len(results) / rank)
        row["q"] = ceiling
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", type=Path, help="Use fold totals from a complete local refit")
    parser.add_argument(
        "--bootstrap", type=Path, help="Local bootstrap order statistics from the same full refit"
    )
    args = parser.parse_args()
    if args.bootstrap and not args.folds:
        parser.error("Supply the corresponding --folds file with --bootstrap.")
    metrics = repeat_metrics(args.folds or RESOURCE / "fold_totals.csv")
    print("Table 2. Pooled out-of-fold performance (mean ± sample SD across five repeats)")
    print("Condition\t" + "\t".join(METRICS))
    for model, values in metrics.items():
        print(
            model + "\t" + "\t".join(f"{st.mean(x):.4f} ± {st.stdev(x):.4f}" for x in zip(*values))
        )
    if args.folds is None or args.bootstrap:
        print("\nPaired R² contrasts\nContrast\tDelta\tCI low\tCI high\tp\tBH q")
        for row in paired_comparisons(
            metrics, args.bootstrap or RESOURCE / "bootstrap_quantiles.csv.gz"
        ):
            print(
                row["contrast"]
                + "\t"
                + "\t".join(f"{row[k]:.4f}" for k in ("delta", "low", "high", "p", "q"))
            )


if __name__ == "__main__":
    main()
