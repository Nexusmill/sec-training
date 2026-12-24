#!/usr/bin/env python3
"""DISABLED (round-3 review HIGH, 2026-12-24).

train_qwen35_v1.py trained on the rejected, contaminated dataset_v3b with no
pre-train gate, no registry record, no early-stop restore and swallowed merge
errors. The original bytes are preserved in git history; this stub refuses to
run and points at the gated trainer.
"""
import sys

print("train_qwen35_v1.py is DISABLED: it bypassed the pre-train gate and trained on the "
      "rejected dataset_v3b. Use scripts/train_qwen35_v2.py, which calls ops/pre_train_gate "
      "in-process, records a registry entry and restores the best adapter.", file=sys.stderr)
raise SystemExit(1)
