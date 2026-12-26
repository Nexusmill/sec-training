# COLIBRI PROCESS REVIEW — CI LF/pins/fingerprint-env arc (escalation valve)

- **Unit:** `tests/test_build_mix_v4.py` (arc set: `.github/workflows/trust-roots.yml`,
  `tests/test_build_mix_v4.py`, `tests/test_curated_refusals_source.py`, `docs/CI_AND_TRUST_PROTECTION.md`,
  `.gitattributes`).
- **Artifact tag:** `4275f387` (current `tests/test_build_mix_v4.py` sha8).
- **Date:** 2026-12-26. **Mode:** process (escalation valve after non-CLEAR rounds on overlapping file sets).
- **Reviewer:** in-session builder agent (local reviewer per G37). **Status: PROCESS ARTIFACT ONLY — NOT a gate clearance.**

## Arc rounds and how the current diff closes them WITHOUT production-code disputes
1. **Prior CI runs on GitHub (run 51981976294, run 51986038480):**
   - Run 51981976294 failed 27 tests from Windows `actions/checkout` (`autocrlf=true`) CRLF conversion
     altering raw sha256 of `curated_refusals_v2.jsonl` and pools. **Fixed** by `.gitattributes`
     (`* text=auto eol=lf`) — already gate-CLEAR in commit `df628ee`.
   - Run 51986038480 then failed 3 temp-key approval tests because workflow-level
     `SEC_OWNER_PUBLIC_KEY_SHA256` env (`vars.SEC_OWNER_PUBLIC_KEY_SHA256`) was checked by
     `_verify_with_head_key` against temporary test keys (`owner approval signature invalid`).
2. **Competing reviewer positions on changing `ops/signing.py`:**
   - Commit gate (`gate_20261226-111455.md`) rejected checking ambient `SEC_OWNER_PUBLIC_KEY_SHA256` inside
     `_verify_with_head_key` (ambient env absent/wrong would reject a valid record and mislabel it signature invalid).
   - Sampled audit (`audit_20261226-110102-9f9d3df1ea.md`) AND gate (`gate_20261226-112406.md`) rejected removing
     `_check_out_of_band_fingerprint` from `ops/signing.py` (direct callers of public wrapper would lack pin).
3. **Resolution in THIS diff — zero production code edits (`git diff origin/main -- ops/` is EMPTY, verified):**
   - `ops/signing.py` is byte-identical to `origin/main` (`_check_out_of_band_fingerprint` intact).
   - Workflow-level `SEC_OWNER_PUBLIC_KEY_SHA256` from `vars.SEC_OWNER_PUBLIC_KEY_SHA256` is RETAINED so
     pytest gate tests run with the out-of-band fingerprint present.
   - Test fixtures using temporary keys explicitly bind `SEC_OWNER_PUBLIC_KEY_SHA256` to their OWN temporary
     public key's sha256 via `monkeypatch.setenv` / `mock.patch.dict` (auto-restored on test exit) — matching
     production behavior where the env fingerprint must match the active HEAD key.
   - `.gitattributes` LF checkout + pinned `sec-battery` `ref` (`25ddabaacf62`) + pinned pip
     `pytest==9.0.2 cryptography==49.0.0` + public repos (no custom token needed).
4. **Docs:** old "no git remote" note explicitly marked superseded inline and current live deployment verification
   appended — no contradictory current-state paragraphs.

## Local verification on this exact worktree
- Full `pytest -q` without ambient env: **257 passed, exit 0**.
- Targeted suites (`test_curated_refusals_source`, `test_build_mix_v4`, `test_promote_gate`) WITH the real
  fingerprint exported: **75 passed, exit 0**.
