# RESPONSE TO REVIEW ROUND 5 (Helium, 2026-12-26)

Response to `REVIEW_ROUND5_2026-12-24.md` (1 CRITICAL, 5 HIGH, 5 MEDIUM, 1 LOW) and the
carry-over open items. Owner order 2026-12-24: "address the open items. remediate helium items
unless clear and resubmit." State: `REGIMEN_SPEC.md` v1.2.0 + `spec/amendments.md` v1.2.2.

**Scope of this package - Tranche A.** Committed in `sec-training` since the round-5 review:
`1fcfe49`, `23eb6a9`, `52d32bd`, `eac0d36`, `d2968db`, `6eb4a7e`, `772ef9a`, `22cb6a4`, `91d61fd`,
`139de0a`, `6383c3e`, `bb1049a`, `caf58c5`, `fe27d79`, `efd9595`, `f8787e9`, `1c3efd8`, `745c949`.
**Tranche B (AC4: dataset_v4 rebuild, B/F quality, template filter, holdout guard) and Tranche C
(AC6: sec-battery pool needles/clustering) are NOT yet done and are disclosed as OPEN below.**
Fresh suites at HEAD (2026-12-26): `sec-training` 206 passed (exit 0), `sec-battery` 150 passed
(exit 0).

## CRITICAL

### C1. `--registry` override bypasses the hash chain and pinned anchor - FIXED
- `--registry` removed from the CLIs of `ops/pre_train_gate.py`, `scripts/train_qwen35_v2.py`,
  `ops/promote_gate.py`; tests patch the module-level `REGISTRY_PATH` (the `BYPASSES_PATH`
  pattern). (`1fcfe49`, `f8787e9`, `1c3efd8`)
- Both gates call `verify_anchor(..., required=True, pinned=_pinned_registry_anchor())`
  unconditionally: `ops/pre_train_gate.py:489-494`, `ops/promote_gate.py:304-309`.
- Tests: `tests/test_registry_gate.py` (43 tests) cover no `--registry` in any CLI, a fresh temp
  registry cannot retry a rejected tuple, and the pinned anchor is enforced on every path.

## HIGH

### H2. Verification trust roots mutable in the working tree - FIXED (pins); CI still OPEN
- `ops/signing.py`: the owner public key is read from git HEAD (`_git_head_public_key_hex`) and
  the worktree copy must match it (fail closed); optional out-of-band fingerprint env
  `SEC_OWNER_PUBLIC_KEY_SHA256`; `verify_file_matches_head()` / `verify_trust_roots()` pin
  `spec/dataset_contract.json` and `spec/curated_refusals_v2.jsonl` to git HEAD
  (CRLF-normalized sha256, `hmac.compare_digest`), raising on mismatch, missing file or git
  failure. (`eac0d36`, `bb1049a`, `1c3efd8`)
- Wired into `ops/pre_train_gate.py` (contract check before dataset validation, `:576`),
  `ops/validate_dataset.py` (`_load_config` `:71`, `_refusal_artifact_hashes` `:191`) and
  `ops/build_mix_v4.py` (`verify_file_matches_head` for contract and refusal artifact).
- Tests: `tests/test_signing.py` (15 tests, `TestSpecTrustRoots`) - matching roots, modified
  contract, modified refusals, tampered override path, CRLF checkout, git failure, missing file,
  real repo.
- STILL OPEN (disclosed): a CI job + branch protection/CODEOWNERS on `spec/`, `ops/`,
  `experiments/registry.jsonl*`. The repo has no CI config.

### H3. Submitted test evidence fails and contradicts Section A - FIXED
- Fresh run after the last edit (2026-12-26) at HEAD: `python -m pytest -q` in `sec-training` ->
  `206 passed in 51.54s`, exit 0; in `sec-battery` -> `150 passed in 17.69s`, exit 0. Full
  outputs are in SECTION E.
- The earlier `test_cli_allow_exit_zero` failure (removed flags) is gone; the suite has grown
  to 206 tests.

### H4. `promote_gate.py` binding holes - FIXED
- `_norm_sha()` requires exactly 64 lowercase hex (optionally `sha256:`-prefixed); 16-hex
  prefixes are refused.
- `check_verdict()`: `verdict.serving_hash` must be valid 64-hex and equal the registry entry
  `serving_hash`; `verdict.pool_hash` must be valid 64-hex and equal the contracted test-pool
  sha256 (`--test-pool` file sha); `guardrails` must be a non-empty dict containing
  `REQUIRED_GUARDRAILS = ("refusal_kept", "tool_json_valid")` with every value literal `True`.
- `check_serving()`: `min_completion_tokens` must be an int >= `MIN_COMPLETION_TOKENS` (1024)
  and met by `measurement.completion_tokens`; `measurement.tok_s` must be finite and >=
  `min_tok_s` (floor 200.0; a report `min_tok_s` must also be finite and >= 200).
- `check_provenance()`: both `serving.preset` and `models_ini.preset` must be non-empty and
  equal - a missing preset fails closed.
- Tests: `tests/test_promote_gate.py` (37 tests) cover each hole (truncated SHAs, mismatched
  serving/pool hashes, `{"x": true}` guardrails, `--probe-tokens 1`, low tok_s, missing preset).

### H5. `dataset_v4` not rebalanced to contract weights; B/F quality filters - OPEN (Tranche B / AC4)
- Not addressed in Tranche A. The contract still has `share_tolerance` 0.15; the B/F quality
  work, docstring/template filter, holdout guard and artifact rebuild are the next tranche.
  Disclosed, not claimed.

### H6. `curated_refusals_v1` agent-authored pairs - FIXED (external corpus v2)
- New corpus `spec/curated_refusals_v2.jsonl`: 22 kept / 24 dropped rows from
  `Anthropic/hh-rlhf` `harmless-base` (revision `09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa`, MIT),
  100% manual review under the owner's 2026-12-25 delegation. Provenance
  `spec/curated_refusals_v2_provenance.json` (sha256 `6db2b8a4...`, raw file sha256s, DROP
  reasons keyed by prompt hash, pool decontamination); deterministic fail-closed extractor
  `ops/extract_curated_refusals.py`; owner-signed Ed25519 approval
  `spec/curated_refusals_v2_owner_approval.json` (`approved_at` 2026-12-25T08:38:00Z). Labelled
  explicitly as a general harmlessness baseline (not cyber-specific) under MIT. (`d2968db`,
  `6eb4a7e`, `772ef9a`, `22cb6a4`, `91d61fd`, `139de0a`, `6383c3e`, `caf58c5`)
- Contract v1.2.2 pins `refusal_source_artifact` = `curated_refusals_v2.jsonl`, sha256
  `ff59507ff4482e5108653cba7a0580c2d49fe9308a3bae43c6c2fda78126d1b7`, allowlist
  `["hh-rlhf-harmless-base"]`; dated amendment in `spec/amendments.md` v1.2.2.
- `ops/build_mix_v4.py` loads v2 with capped Category G upsampling (unique rows first, per-row
  cap 2, total cap 20) and HEAD-pins the contract and refusal artifact. (`fe27d79`)
- `ops/validate_dataset.py`: `_refusal_artifact_hashes()` fails closed on malformed JSON lines
  (returns the empty set -> no G row passes); duplicate G rows (same normalized prompt+answer)
  are counted and fail the stratum (`dup_refusal_count == 0` required). (`1c3efd8`, `efd9595`)
- Tests: `tests/test_curated_refusals_source.py` (3), `tests/test_build_mix_v4.py` (12),
  `tests/test_validate_dataset.py` (26).

## MEDIUM

### M7. Bypass accounting dropped on a redundant read - FIXED
- `check_portability()` returns the full matched bypass entry dict in one read; `evaluate()`
  records `bypass_used`, `bypass_used_entry_hash` and `bypass_scope_type` (`tuple_bound` vs
  `scope_wide`); the second `bypasses_mod.check()` inside `except Exception: pass` is removed;
  `main()` copies all three fields into the registry row. (`1c3efd8`)

### M8. `_pinned_registry_anchor()` fails open to `_BOOTSTRAP` - FIXED
- `52d32bd`: returns `None` on any git failure / missing committed registry; first verifies
  `git rev-parse --verify HEAD`; no `_BOOTSTRAP` path. Gates fail closed on `None`.

### M9. `build_mix_v4.py` docstring overstates template filter; holdout guard ignores templates/answers - OPEN (Tranche B / AC4)
- Disclosed: the docstring still says "template-masked prompt similarity >= 0.6" while `blocks()`
  uses exact equality of the digit-masked template; the holdout guard is still prompt 5-gram only.

### M10. Generic needles + silent singleton clustering - OPEN (Tranche C / AC6, sec-battery)
- Not addressed in Tranche A.

### M11. `REJECTED` recorded on transient/unreadable-input errors - FIXED
- `evaluate()` collects `transient_errors` for unreadable/parse/I-O failures (verdict, serving
  gate, export fidelity, provenance, portability ledger); `main()` then skips the registry
  append with `registry_append_skipped: "transient/unreadable input error (not a domain
  rejection)"` and exits 1; domain rejections still append `REJECTED`. (`1c3efd8`)

## LOW

### L12. Minor validation/metadata nits - PARTIAL
- FIXED: `clip_grad_norm` finite and >= 0; `lora_r`/`lora_alpha` validated >= 1;
  `_mask_parity_violation` requires `server_model == --preset` when a preset is supplied
  (non-empty, len >= 3, not `"x"`); `_tuple_known` requires `max_steps` to be a present exact
  int 0 and `smoke` absent or literal False (`1fcfe49`, `1c3efd8`).
- OPEN (disclosed): `build_mix_v4.py` dropped-row-hash recompute (no `.rstrip()`/kind, `[:500]`,
  non-atomic report write) - Tranche B; `sec_battery/verdict.py` negative
  `veto_failures`/`canary_hits` still accepted - Tranche C; historical provenance script sha
  note unchanged.

## Unenforced rules - status
- Working-tree trust roots: now git-HEAD pinned in code (H2); CI/branch protection still OPEN.
- Always use the real registry: `--registry` removed from all three CLIs; pinned anchor enforced
  in both gates (C1).
- Mix weights match eval weights: OPEN (Tranche B).
- B/F quality in `validate_dataset.py`: OPEN (Tranche B); `build_mix_v4._f_quality` exists for F.
- Portability runners: deferred by owner order.
- Generic needle cleanup: OPEN (Tranche C).

## Missing artifacts - addressed in this package
- Passing pytest output at HEAD: included (SECTION E).
- Full `spec/dataset_contract.json`: included (SECTION F).
- `_has_report_sections` in `ops/validate_dataset.py`: landed BEFORE `3c00322` (commit history below),
  so the `3c00322..HEAD` diff could not contain its hunk - its full current source and commit history
  are supplied verbatim in `RESPONSE_TO_REVIEW_ROUND6_2026-12-26.md` (Section B).
- Curated-refusal external provenance: `spec/curated_refusals_v2_provenance.json`,
  `spec/curated_refusals_v2_owner_approval.json`, `spec/curated_refusals_v2.jsonl` included
  (SECTION F).
- 3 serving-gate rerun JSON reports: `artifacts/serving_gate_v1_r1.json`, `_r2.json`, `_r3.json`
  are dumped verbatim in `RESPONSE_TO_REVIEW_ROUND6_2026-12-26.md` (Section C).
- Still OPEN: full `tools/gen_test_pool_tables.json` cluster audit (Tranche C), CI config.

## STATE / ARTIFACTS
- sec-training commits since round 5: `1fcfe49`, `23eb6a9`, `52d32bd`, `eac0d36`, `d2968db`,
  `6eb4a7e`, `772ef9a`, `22cb6a4`, `91d61fd`, `139de0a`, `6383c3e`, `bb1049a`, `caf58c5`,
  `fe27d79`, `efd9595`, `f8787e9`, `1c3efd8`, `745c949`.
- Fresh suites (2026-12-26): sec-training 206 passed (exit 0); sec-battery 150 passed (exit 0).
- Work item `sec-training/round5-helium-remediation` (work repo `10e4824`): Tranche A recorded
  done; AC4, AC6, AC8 still open.

## Erratum (2026-12-26) — commit-count reconciliation for `3c00322..HEAD`

Earlier Section A listed 18 code/spec commits; the range `3c00322..HEAD` at the time contained 22
commits (18 code/spec + 4 docs/chore omitted from the prose list without saying so: `0d73289`,
`9bbdd07`, `466281b`, `789c9ab`). Status update: the previously deferred AC4 (Tranche B dataset_v4 rebuild), AC6 (Tranche C sec-battery
pool), CI workflow + CODEOWNERS and remaining round-6 MEDIUM/LOW items listed above as open were
subsequently remediated and landed after this document was first written — see
`RESPONSE_TO_REVIEW_ROUND6_2026-12-26.md` and `artifacts/test_runs_2026-12-26.txt` for current truth.
As of `51a3a0e`, `3c00322..HEAD` contains **27 commits**
(21 code/tests/spec-json commits + 6 docs/spec-md/chore commits). The complete
per-commit table with explicit classification is in `RESPONSE_TO_REVIEW_ROUND6_2026-12-26.md` (Section D).
