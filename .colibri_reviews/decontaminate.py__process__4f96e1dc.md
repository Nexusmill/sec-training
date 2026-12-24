# COLIBRI PROCESS REVIEW — sec-training Policy D arc (escalation valve)

- **Unit:** ops/decontaminate.py, ops/pre_train_gate.py, tests/test_decontaminate.py, tests/test_registry_gate.py.
- **Arc id:** 4f96e1dcff321b6a (artifact tag `4f96e1dc`).
- **Date:** 2026-12-24. **Mode:** process (escalation valve: 3 gate rounds without CLEAR on this arc).
- **Reviewer:** in-session builder agent (local reviewer per G37).
- **Freshness (G36):** current worktree bytes; sha256 below.

## Reviewed bytes (sha256, current)

- `ops/decontaminate.py` — `0a5c6b05de2ad6bfb6e767a4728dd9dc557810b138d24fc6acdd9360a840b0e1`
- `ops/pre_train_gate.py` — `a6ab7cf387de8bcfd2c942a2c4b17b1fbf01555220d383a0d33b91b7638af9b0`
- `tests/test_decontaminate.py` — `f6ab3e5a2f4903f558146222efbe3dc0f1214eed849d81016c6a5126ea007ecf`
- `tests/test_registry_gate.py` — `1dcc92e902ea679029ee866c8f9dea3e72ffc4c91a966e23bcd2073126f12d79`

## Why the arc escalated

1. gate_20261224-080227 (BLOCK, MEDIUM): numeric pool ids crashed `_id_in_text` (`.lower()` on an int)
   and the overlap sort. **Fixed:** `_pool_id` always returns a string.
2. gate_20261224-080337 (BLOCK, MEDIUM + LOW): `_pool_name` derived labels from any path component, so
   flat layouts (`dev.json`/`test.json`) were both named "pools" and `/home/dev/...` mislabelled.
   **Fixed:** label from the file stem first, then the file's own directory name.
3. gate_20261224-080433 (BLOCK, MEDIUM): a numeric pool id ("1") matched any standalone "1" in a
   training row -> false blocking hits. **Fixed:** pool_id blocking only for ids of >= 4 chars.

## Local review pass (current bytes)

- `ops/decontaminate.py`: Policy D report schema v2; blocking exact_prompt / exact_answer (>= 40
  normalized chars) / prompt 5-gram ngram >= threshold / pool_id (>= 4 chars); informational
  identifier (cve/cwe/attack) and whole-word needle (>= 4 chars); pools by name with item_count;
  ok = no errors + zero blocking + dev and test pools present.
- `ops/pre_train_gate.py`: `_decontam_violation` enforces schema_version 2, errors, ok, blocking
  counts all zero, informational counters, ngram == 5, 0 < threshold <= 0.8, answer_min_chars <= 40,
  needle_min_chars <= 4, dev and test pools present non-empty at their current sha, dataset sha.
- `tests/test_decontaminate.py` / `tests/test_registry_gate.py`: assertions match the emitted keys
  and reason strings.

## Verification

- `python -m unittest discover -s tests` (sec-training): 110 tests OK.

## Verdict

Shippable: the three rounds' findings are fixed in the current bytes and the fail-closed paths are
traced.
