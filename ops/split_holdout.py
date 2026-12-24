#!/usr/bin/env python3
"""DISABLED (Helium round-4 carry-over finding, 2026-12-24).

split_holdout.py leaked near-duplicate prompts into the holdout and dropped
strata smaller than MIN_STRATUM_ROWS. The dataset_v4 holdout is built by
ops/build_mix_v4.py (near-duplicate guard, every stratum covered). The symbols
below remain only so callers fail loudly instead of importing a missing module.
"""
import sys

DISABLED = "split_holdout.py is DISABLED: it leaked near-duplicates into the holdout and dropped " \
           "small strata. Use ops/build_mix_v4.py (dataset_v4 holdout builder)."


def split_rows(*args, **kwargs):
    raise RuntimeError(DISABLED)


def holdout_count(*args, **kwargs):
    raise RuntimeError(DISABLED)


def main(argv=None):
    print(DISABLED, file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
