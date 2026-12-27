# COLIBRI PROCESS REVIEW — Phase 0 ledger v5 (.json document visible in review diff)

- **Unit:** `ops/override_ledger.py` arc. **Tag:** `9bebffc3`. **Date:** 2026-12-26.
- **Status: PROCESS ARTIFACT ONLY — NOT a gate clearance.**

## Dispositions of gate_20261226-175808 (3 findings)
- F1 MEDIUM (default ledger `.jsonl` absent from presented review diff): gate review payload excludes `.jsonl` via
  `_staged_code_files` (`_is_code`). Converted the store format to a single **`.json` JSON document**
  `spec/override_ledger.json` (`{"schema":"override-ledger-v1","entries":[...]}`) which IS `.json` and therefore rendered
  in both the staged-files review list and diff alongside `spec/override_ledger_anchor.json`. Both are named explicitly
  in `paths` of this commit (`spec/override_ledger.json`, `spec/override_ledger_anchor.json`); `promote_gate` default
  `OVERRIDE_LEDGER_PATH` now ends `.json` and no `.jsonl` reference remains in `promote_gate` (asserted). Reviewer can now
  read the entire committed genesis ledger file directly in its diff and compare it against anchor `count=1` and `head`.
- F2 MEDIUM (destructive `init_ledger` re-init): `init_ledger` now refuses under lock with `ValueError` if target file
  exists and is non-empty — never overwrites existing signed history. Unit test `test_init_ledger_refuses_overwrite_and_preserves_history`
  initializes, appends an event, calls `init_ledger` again and asserts `ValueError` plus byte-identical file.
- F3 LOW (`_atomic_write` leaked staged temp when replace raised): `_atomic_write` wraps `_replace_staged` in try/except
  `BaseException` unlinking the staged `tmp` if still present before re-raising. Unit test patches `_replace_staged` to
  raise and asserts zero leftover files starting with `<target.name>.` (excluding `.lock`) in directory.

## Prior invariants retained and tested in full pre-commit pytest
Locked atomic pair read via `verify_for_gate` under writer's `_LedgerLock` (`io_error` status for OSError -> transient_errors
not domain_failures); exact anchor count/head and `diagnostic_only_skip_max` from HEAD anchor; 64-hex amendment sha matching
real `amendment_path` bytes; pre-lock input validation; rollback errors explicit `MIXED_STATE_ROLLBACK_FAILED`; `ops/signing.py`
untouched.
