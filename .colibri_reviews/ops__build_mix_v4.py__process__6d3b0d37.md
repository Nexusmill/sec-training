# COLIBRI PROCESS REVIEW — sec-training round-6 Open/Risks code/CI arc (escalation valve)

- **Unit:** `ops/build_mix_v4.py` (arc set: `ops/build_mix_v4.py`, `ops/validate_dataset.py`,
  `ops/pre_train_gate.py`, `ops/promote_gate.py`, `ops/signing.py`, `ops/extract_curated_refusals.py`,
  `scripts/train_qwen35_v2.py`, the corresponding tests, `.github/workflows/trust-roots.yml`,
  `.github/CODEOWNERS`, `docs/CI_AND_TRUST_PROTECTION.md`, `docs/remediation_manifest.json`,
  `docs/REMEDIATION_MANIFEST.md`).
- **Artifact tag:** `6d3b0d37` (`ops/build_mix_v4.py` sha8; full sha256 `6d3b0d37eaf5044d69a0ad9621de48930b6f31c91eb156c377dee39b307bf9a0`).
- **Date:** 2026-12-26. **Mode:** process review after 3 non-CLEAR gate rounds on this arc.
- **Reviewer:** in-session builder agent (local reviewer per G37), self-review of arc rounds + current bytes.
- **Status: PROCESS ARTIFACT ONLY — NOT a gate clearance.** The external adversary commit gate remains the authority.

## Gate rounds and dispositions (all verified against current worktree bytes)
1. **gate_20261226-092108 (BLOCK — 1 HIGH, 1 MEDIUM on CI workflow):**
   - HIGH: sibling checkout persisted credentials before pytest → **fixed** with `persist-credentials: false`
     on both `actions/checkout` steps (verified lines in `.github/workflows/trust-roots.yml`).
   - MEDIUM: `SEC_BATTERY_CONFIG` pointed to `${ github.workspace }/../sec-battery/...` while checkouts were
     `sec-training` and `sec-battery` under `github.workspace` → **fixed** to
     `${ github.workspace }/sec-battery/config/default.json`.
2. **gate_20261226-092747 (BLOCK — 8 MEDIUM, 2 LOW):**
   - Contract/pool TOCTOU → `pre_train_gate.evaluate` now parses `_cfg` from the byte string returned by
     `verify_file_matches_head` (no second worktree read).
   - `OSError` escape on contract/pool hashing → `except (ValueError, OSError)` + explicit `try/except OSError`
     around `path_sha256` returning structured DENY `(False, report)`; regression tests assert specific
     reasons (`--test-pool unreadable`, contract trust-root reason).
   - Non-dict contract / `quality_requirements` / `qrule` AttributeError → `isinstance(..., dict)` checks in
     `validate_dataset._load_config`, `validate()` quality loop, `pre_train_gate` and `build_mix_v4`
     (`load_curated_refusals`, `g_upsampling_caps`).
   - Extractor non-object raw JSON AttributeError → `_parse_raw_object` helper raises `SystemExit` on
     non-dict JSON and `None` on blank lines; unit tests cover `[1, 2]`, malformed text and blanks.
   - Holdout template/answer leakage missing from `validate_dataset.validate` → holdout block now computes
     `template_overlap_count` and `answer_near_duplicate_count` (>=80 normalized chars, Jaccard >= configured
     `holdout_ngram_threshold` = 0.8) and fails `report["ok"]`; tests cover identical long answers with
     unrelated prompts.
   - Multi-row holdout batch mutual exclusion → `_pick_rows` now picks greedily checking `_conflict` against
     `avoid + picked`; plus final pairwise holdout-vs-holdout and train-vs-holdout assertions.
   - Placeholder F (`Cause.` / `Fix.` + CVSS padding) and bare `CVSS:3.1` prefix → `b_cwe_cvss_ok` requires a
     full `CVSS3_VECTOR_RE` vector and `f_no_boilerplate` requires substantive non-echo description (>=4 words)
     plus response prose (>=5 words, no `fix the root c` prefix); tests cover bare prefix, CVSS v2 and missing
     description; compliant test fixtures updated to substantive prose.
   - Fixed `.tmp` race in atomic writes → `_atomic_write_bytes` in both `build_mix_v4.py` and
     `extract_curated_refusals.py` uses `tempfile.mkstemp` (unique same-dir file) + `os.replace` and unlinks
     temp on failure; tests assert no leftover temp files.
   - Weak trainer `--registry` CLI refusal test → supplies all required args (`--preset`, mask/parity paths)
     and asserts stderr contains `unrecognized arguments` and `--registry`.
3. **gate_20261226-094050 (BLOCK — 3 MEDIUM, 1 LOW):**
   - F dropped CWE + CVSS 3.x requirement when `b_cwe_cvss_ok` was removed → `f_no_boilerplate` now calls
     `b_cwe_cvss_ok(text)` itself and accepts substantive `Root cause` OR `Finding` description; verified
     in-memory build yields 61 train / 15 holdout with exact eval shares and `validate` `ok=True`.
   - Falsy non-dict `quality_requirements` bypassed via `or {}` → changed to `.get("quality_requirements", {})`
     with `isinstance(q_req, dict)` check; tests cover `[]`, `False`, `""`, `0`.
   - G holdout bypassed mutual conflict guard → G holdout selected greedily from curated `refusals` avoiding
     conflicts, arranged pool so `select_g_rows` reserves exactly that holdout disjointly from G train, and
     final assertion checks every holdout pair against each other too.
   - OSError regression test exited at base-model hash → mock now delegates `path_sha256` for all non-test-pool
     paths and raises `PermissionError` only for `self.test_pool`, asserting `"--test-pool unreadable"`, plus
     separate `verify_file_matches_head` OSError test.

## Local verification at review time
- Fresh `python -X utf8 -m pytest -q` in `sec-training`: **253 passed, exit code 0** (run before the escalation
  refusal on this exact code/test state; process artifact is the only added file).
- In-memory `build()` + `validate()` check: train 61 / holdout 15, primary shares A 0.20 / B 0.25 / C 0.20 /
  D 0.15 / E 0.20, B+C 0.45, `ok=True, reasons=[]`.
- AC6 sec-battery pool landed separately in `a6bb823` (gate CLEAR, 159 passed); contract v1.2.4 committed `8ab8f3f`.
