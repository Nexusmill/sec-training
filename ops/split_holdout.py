"""Deterministic per-stratum holdout split (parity / overfitting HIGH finding).

For each stratum with >= MIN_STRATUM_ROWS rows, move
max(1, int(n * fraction)) shuffled rows to holdout; strata below the minimum
stay entirely in train. Shuffling uses a single random.Random(seed) and
strata are processed in sorted order, so the split is fully reproducible
for a given (input file, fraction, seed). Train and holdout outputs preserve
the original file order.

Usage:
  python ops/split_holdout.py --dataset <jsonl> --out-train <jsonl>
      --out-holdout <jsonl> [--fraction 0.1] [--seed 20261223]

Printed counts include the per-stratum train/holdout split.
"""
import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

MIN_STRATUM_ROWS = 10


def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError("%s:%d: invalid JSON: %s" % (path, lineno, exc)) from exc
    return rows


def write_jsonl(path, rows):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def holdout_count(n, fraction):
    if n < MIN_STRATUM_ROWS:
        return 0
    return max(1, int(n * fraction))


def split_rows(rows, fraction=0.1, seed=20261223):
    if not 0.0 < fraction < 1.0:
        raise ValueError("fraction must be in (0, 1)")
    by_stratum = {}
    for idx, row in enumerate(rows):
        by_stratum.setdefault(row.get("stratum"), []).append(idx)
    rng = random.Random(seed)
    holdout_idx = set()
    for stratum in sorted(by_stratum, key=lambda s: str(s)):
        indices = list(by_stratum[stratum])
        rng.shuffle(indices)
        holdout_idx.update(indices[:holdout_count(len(indices), fraction)])
    train = [r for i, r in enumerate(rows) if i not in holdout_idx]
    holdout = [r for i, r in enumerate(rows) if i in holdout_idx]
    return train, holdout


def split_counts(rows, train, holdout):
    return {
        "train": {str(k): v for k, v in sorted(Counter(r.get("stratum") for r in train).items(),
                                               key=lambda kv: str(kv[0]))},
        "holdout": {str(k): v for k, v in sorted(Counter(r.get("stratum") for r in holdout).items(),
                                                  key=lambda kv: str(kv[0]))},
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out-train", required=True)
    ap.add_argument("--out-holdout", required=True)
    ap.add_argument("--fraction", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=20261223)
    args = ap.parse_args(argv)
    try:
        rows = load_jsonl(args.dataset)
        train, holdout = split_rows(rows, fraction=args.fraction, seed=args.seed)
        write_jsonl(args.out_train, train)
        write_jsonl(args.out_holdout, holdout)
    except (OSError, ValueError) as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 1
    counts = split_counts(rows, train, holdout)
    print("input rows: %d" % len(rows))
    for stratum in sorted(set(counts["train"]) | set(counts["holdout"])):
        print("stratum %s: train=%d holdout=%d" % (stratum, counts["train"].get(stratum, 0),
                                                   counts["holdout"].get(stratum, 0)))
    print("train rows: %d -> %s" % (len(train), args.out_train))
    print("holdout rows: %d -> %s" % (len(holdout), args.out_holdout))
    return 0


if __name__ == "__main__":
    sys.exit(main())
