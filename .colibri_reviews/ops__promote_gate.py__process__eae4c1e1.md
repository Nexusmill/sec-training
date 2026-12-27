# COLIBRI PROCESS REVIEW — Phase 0 Tranche 1 promote_gate arc

- **Unit:** `ops/promote_gate.py` (arc files: promote_gate, pre_train_gate, test files, spec copy, remediation manifest).
- **Tag:** `eae4c1e1`. **Date:** 2026-12-26. **Reviewer:** in-session builder agent (G37).
- **Status: PROCESS ARTIFACT ONLY — NOT a gate clearance.**

## Round dispositions verified against current bytes and fresh pytest runs
- Round 1 (5 findings): removed `--root` trust-anchor override on intake CLI and `root=` on review_accept_owner_approval (verifies only module ROOT HEAD key); throughput mode validated literal `ignore_eos=True`, `n_probes` length match and finite `min_tok_s`; `_contract_pool_pins` single verified byte read (unit test asserts 1 `verify_file_matches_head` call); single EOF `__main__` guard.
- Round 2 (2 findings): bound verdict evidence to dev pool via `check_verdict(..., expected_dev_pool_sha=dev_pin_sha)` requiring `v['dev_pool_hash'] == contract dev_pool_sha256` (negative test with wrong verdict hash + genuine CLI file DENIES); aligned throughput sanity with spec Behavior 8 formula `probe_tokens`-derived floor rather than hardcoded 1024.
- Round 3 (3 findings):
  - F1 zero-token `probe_tokens=1` (`int(0.95)==0`): floor now `max(1, int(0.95 * probe_tok))` so floor >= 1 always; test asserts 0 tokens refused and 1 token passes at probe_tokens=1; staged spec updated to identical `max(1, int(0.95 * probe_tokens))` text.
  - F2 `--dev-pool` `default=None` vs required-CLI wording: parser now `required=True` (missing flag -> argparse usage `SystemExit` exit !=0, registry untouched — unit-tested via `main`); `evaluate` retains fail-closed domain reason for programmatic `dev_pool=None` (unit-tested); spec Behavioral 1 explicitly states this exact CLI-vs-function reconciliation so spec and code cannot diverge.
  - F3 tautology test fixed: test now invokes `promote_gate.main([...])` with patched `verify_file_matches_head` raising `ValueError` and asserts `rc == 1`, registry row count increased by exactly 1 and `latest_for_tuple` verdict == `"REJECTED"` — directly catches any future skip-registry regression.
- Fresh full pre-commit pytest exit 0 before this commit; `ops/signing.py` never modified.
