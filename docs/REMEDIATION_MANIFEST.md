# REMEDIATION MANIFEST (sec-training)
Human view of `docs/remediation_manifest.json`. Rows are never deleted.

## 2026-12-26 — HIGH — ops/promote_gate.py
- **Finding:** Helium round-6 HIGH 1: --test-pool was optional and unpinned; pool_hash was self-attested (when --test-pool was omitted check_verdict skipped the contracted-pool comparison, and any caller-chosen pool file was accepted).
- **Fix:** --test-pool is required; evaluate() checks the pool file sha256 against the git-HEAD-verified dataset contract test_pool_sha256 (contract v1.2.3) and binds verdict.pool_hash to it (contract read/HEAD failures are transient; a missing/invalid pin is a deterministic rejection). Tests cover omitted CLI flag, wrong pool file, missing contract pin, transient contract load, unreadable pool + verdict pool binding, and the provenance-independent binding.
- **Source:** REVIEW_ROUND6_2026-12-26.md — status: fixed

## 2026-12-26 — HIGH — ops/signing.py; ops/build_mix_v4.py; ops/validate_dataset.py
- **Finding:** Helium round-6 HIGH 2: curated_refusals_v2_owner_approval.json was never verified by any gate, builder, validator or test (Ed25519 sig, artifact_sha256, provenance_sha256, exp unenforced; approval/provenance not HEAD-pinned).
- **Fix:** signing.TRUST_ROOT_FILES pins approval + provenance to git HEAD; signing.verify_curated_refusals_approval verifies the Ed25519 sig (git-HEAD owner key) over canonical JSON (record minus sig) and all sha256 bindings (artifact == contract pin == provenance); enforced exp rule: signature + hashes govern dataset build/verification after exp, exp bounds only the review-acceptance window via signing.approval_review_window_open; wired into build_mix_v4.load_curated_refusals and validate_dataset._refusal_artifact_hashes (always HEAD-verified, for any contract/artifact path; TRUST_ROOT is the test-only hook for synthetic contracts); tests added.
- **Source:** REVIEW_ROUND6_2026-12-26.md — status: fixed

## 2026-12-26 — HIGH — ops/build_mix_v4.py; ops/validate_dataset.py
- **Finding:** Helium round-6 HIGH 3: build_mix_v4 capped Category G upsampling contradicted validate_dataset duplicate-G rejection (dup_refusal_count == 0), breaking as soon as upsampling triggers.
- **Fix:** contract v1.2.3 g_upsampling (per_row_cap 2, total_cap 20) is the single authority: build_mix_v4.build() reads the caps unconditionally from the HEAD-pinned contract (no caller override); validate_dataset allows repeats up to per_row_cap and total rows up to total_cap for every non_synthetic_refusal-formatted stratum while still requiring allowlist + artifact authorization + refusal phrase, and fails beyond the caps; end-to-end select_g_rows -> validate test added.
- **Source:** REVIEW_ROUND6_2026-12-26.md — status: fixed

## 2026-12-26 — HIGH — ops/promote_gate.py
- **Finding:** Helium round-6 HIGH 4: transient_errors suppressed REJECTED even when deterministic domain failures existed (any corrupt input could prevent a failing tuple from being recorded REJECTED).
- **Fix:** evaluate() tracks domain_failures separately from transient_errors: independent deterministic checks (test pool + contract pin, serving, export fidelity, provenance, portability) still run when the verdict or serving gate is unreadable, and comparisons whose inputs are unavailable (model_sha/serving) are skipped rather than emitting spurious reasons; transient contract-load errors are separated from deterministic pin defects; main() records REJECTED whenever any domain failure exists and skips the append only when transient/unreadable errors are the sole cause; tests cover domain+transient, unreadable-verdict+missing-portability, unreadable-verdict+failed-serving/fidelity, unreadable-serving+bad-provenance, and transient contract load.
- **Source:** REVIEW_ROUND6_2026-12-26.md — status: fixed

## 2026-12-26 — HIGH — ops/build_mix_v4.py; ops/validate_dataset.py; spec/dataset_contract.json
- **Finding:** Helium round-5 HIGH H5 (AC4) + MEDIUM M9: dataset_v4 shares skewed (E 5.06% vs 20%, B+C 72.5% vs 45%) inside 0.15 tolerance; B allowed CWE: n/a / CVSS v2; F boilerplate/prompt-echo remediation; docstring template filter claim vs code mismatch; holdout guard ignored templates/answers; dropped_row_hashes recomputed without rstrip/kind and report written non-atomically.
- **Fix:** contract v1.2.4 share_tolerance 0.05 + B+C combined-share check + quality_requirements (B cwe_cvss3 1.0, F report_no_boilerplate 1.0) enforced in validate_dataset; build_mix_v4 selects B via _b_quality and F via strengthened _f_quality (CWE + full CVSS 3.x vector via b_cwe_cvss_ok, non-boilerplate >=5-word response, non-echo Root cause/Finding >=4 words), reads SRCS (dataset_v3b + dataset_v3) deduplicated by normalized prompt, uses masked template signature equality filter (IPv4/CVE/digits masked) matching docstring, selects holdout before train with global prompt-ngram + template + answer guard and a final train/holdout conflict assertion, records dropped_rows with prompt rstrip sha + kind in main loop, and writes build_report.json atomically. Rebuilt dataset + regenerated reports recorded in artifacts (contract PASS, Policy D CLEAN). Gate round follow-up: contract parsed from verify_file_matches_head bytes (no TOCTOU re-read); OSError on contract/pool read returns structured DENY; non-dict contract/quality rules fail closed without AttributeError; CVSS full 3.x vector regex required for B; F requires substantive Root cause (>=4 words non-echo) + non-boilerplate response; validate_dataset holdout guard also checks masked templates and answer near-duplicates; build holdout picks checked mutually; atomic writers use tempfile.mkstemp unique same-dir files.
- **Source:** REVIEW_ROUND5_2026-12-24.md (H5, M9, L12) — status: fixed

## 2026-12-26 — MEDIUM — ops/extract_curated_refusals.py
- **Finding:** Helium round-6 MEDIUM: _pool_shingles failed open on non-list pool JSON (dict wrapper/null/string indexed 0 items and reported success); LOW: non-atomic output write_bytes, malformed raw HH-RLHF lines silently skipped, stale 'round-10' comment.
- **Fix:** _pool_shingles raises SystemExit on non-list, empty list, non-dict item or item without prompt/answer tokens; main fails closed (SystemExit) on malformed non-blank raw JSON lines; outputs written via _atomic_write_bytes (temp + os.replace); comment corrected to round-5 AC5 source selection.
- **Source:** REVIEW_ROUND6_2026-12-26.md (MEDIUM, LOW) — status: fixed

## 2026-12-26 — MEDIUM — RESPONSE_TO_REVIEW_ROUND5_2026-12-26.md
- **Finding:** Helium round-6 MEDIUM: package claims outran submitted artifacts - _has_report_sections diff claimed in Section B but predated 3c00322; 3 serving-gate JSONs referenced not dumped; commit list said 18 while range had 22; brief AC2/AC3 checkboxes overstated closure.
- **Fix:** Brief AC2/AC3 already downgraded to open [ ] in 6f07bb4. RESPONSE_TO_REVIEW_ROUND5_2026-12-26.md corrected and appended with verbatim _has_report_sections current source + its actual introducing commit/diff, verbatim contents of artifacts/serving_gate_v1_r1/r2/r3.json, and reconciled full commit list (code/spec vs docs/chore counted explicitly).
- **Source:** REVIEW_ROUND6_2026-12-26.md (MEDIUM, Missing artifacts) — status: fixed

## 2026-12-26 — MEDIUM — ops/decontaminate.py; artifacts/refusal_curated_v2_decontamination.json
- **Finding:** Helium round-6 MEDIUM: disclosed OPEN Tranche B/C allowed weak mix/pools; curated_refusals_v2 must be re-decontaminated against new pool SHAs once Tranche C regenerates pools.
- **Fix:** Tranche B (AC4) and Tranche C (AC6) completed in this arc (pool test sha 88fe3728... pinned in contract v1.2.4). Curated corpus spec/curated_refusals_v2.jsonl re-decontaminated against the NEW dev and test pools and recorded in artifacts/refusal_curated_v2_decontamination.json (pool sha256s + blocking_hits_total=0) with a regression test asserting the recorded shas match current pool files and contract. Signed JSONL/provenance/approval bytes untouched.
- **Source:** REVIEW_ROUND6_2026-12-26.md (MEDIUM) — status: fixed

## 2026-12-26 — LOW — ops/pre_train_gate.py; ops/promote_gate.py; ops/signing.py; ops/validate_dataset.py; scripts/train_qwen35_v2.py
- **Finding:** Helium round-6 LOW + MEDIUM fingerprint: pre_train server_model bound to --preset only when supplied (default None); _pinned_registry_anchor accepted any truthy head without count/64-hex validation; SEC_OWNER_PUBLIC_KEY_SHA256 optional; corpus curly-apostrophe/capability/test-split nits; smoke test reused tuple hash; validate_dataset CRLF sha consistency check.
- **Fix:** --preset required in pre_train_gate, train_qwen35_v2 and _mask_parity_violation (evaluate fails fast on missing preset); _pinned_registry_anchor validates exact int count>=1 and 64-hex head on all branches; signing.require_out_of_band_fingerprint() required by BOTH pre_train_gate and promote_gate evaluate(); _norm_text and _is_refusal normalize curly apostrophes; corpus property notes + exp rule documented in spec/amendments.md v1.2.4 (signed bytes unchanged); validate_dataset refusal sha computed on LF HEAD bytes returned by verify_file_matches_head (consistent with contract sha); smoke test uses distinct sha256-derived tuple hashes; tests added.
- **Source:** REVIEW_ROUND6_2026-12-26.md (LOW, MEDIUM fingerprint) — status: fixed

## 2026-12-26 — MEDIUM — ops/pre_train_gate.py; .github/workflows/trust-roots.yml; .github/CODEOWNERS
- **Finding:** pre_train_gate --test-pool bound to current pool file via decontam report only, not the contracted test_pool_sha256; CI / branch protection / CODEOWNERS unenforced (Helium round-5 H2 / round-6 H2 and Unenforced rules).
- **Fix:** pre_train_gate evaluate() checks --test-pool sha256 against the HEAD-verified contract test_pool_sha256 (TRUST_ROOT test-only hook); adds .github/workflows/trust-roots.yml (verifies trust roots + fingerprint, checks out sibling sec-battery for SEC_BATTERY_CONFIG, runs pytest -q with SEC_OWNER_PUBLIC_KEY_SHA256 pinned in workflow) and .github/CODEOWNERS on spec/, ops/, scripts/train_qwen35_v2.py, experiments/registry.jsonl*, .github/. Live GitHub branch ruleset documented in docs/CI_AND_TRUST_PROTECTION.md; sec-training has no git remote configured (stated honestly).
- **Source:** REVIEW_ROUND5_2026-12-24.md (H2, Unenforced rules); REVIEW_ROUND6_2026-12-26.md — status: fixed

## 2026-12-26 — HIGH — ops/validate_dataset.py; ops/build_mix_v4.py; ops/grow_clean_sources.py
- **Finding:** Helium round-7 HIGH: AC4 passed only because dataset_v4 collapsed to 61 rows (40 primary, 54% synthetic) and the contract had no minimum dataset-size floor.
- **Fix:** Grew real clean B pool from NIST NVD modern HIGH windows (4 cached raw pages, sha256s in manifests/clean_sources_growth.json) to 400 screened CWE+CVSS3.1 rows, plus screened trajectory tool_calls E (159) and A/D/H templates with explicit synthetic-*-clean labels. build_mix_v4 prefers grown source file first (dedup priority) with TRAIN_PRIMARY 24/30/24/18/24 (120 primary, exact weights, E all tool_calls) and TRAIN_H 10 -> 148 train rows (vs 61). Contract v1.2.5 min_train_rows=140 enforced in validate_dataset with regression tests. Final committed floor is 140 (contract 140, validator bootstrap default 140; manifest itself is HEAD-verified before build trusts its out_sha256, source bytes read once and rows parsed from those exact bytes, SRCS allowlist enforced).
- **Source:** Helium REVIEW_ROUND7_2026-12-26 (local); owner choice Grow clean data first 2026-12-26 — status: fixed

## 2026-12-26 — MEDIUM — ops/promote_gate.py
- **Finding:** promote_gate pinned test_pool_sha256 but never dev_pool_sha256 (0 dev_pool refs on origin/main), allowing promotion comparison against substituted dev pool; Helium round-1 CRIT target.
- **Fix:** Added --dev-pool (required fail-closed in evaluate) and dev_pool_sha256 contract pin check via _contract_pool_sha('dev_pool_sha256') mirrored on test_pool with negative domain-failure tests.
- **Source:** Helium round-7 MEDIUM / frontier plan review #1 CRIT-1 — status: fixed

## 2026-12-26 — MEDIUM — ops/promote_gate.py
- **Finding:** _contract_pool_sha caught ValueError from signing.verify_file_matches_head (HEAD mismatch/missing trust root) as transient load_error causing main to skip recording REJECTED.
- **Fix:** ValueError now returns deterministic pin_err (domain_failures), leaving load_error only for non-ValueError I/O errors on test-override paths; unit tests verify both classification and domain_failures.
- **Source:** Helium round-7 / plan review ValueError classification finding — status: fixed

## 2026-12-26 — MEDIUM — ops/pre_train_gate.py
- **Finding:** signing.approval_review_window_open had zero production callers so exp review-acceptance window was never enforced on review intake while build/verify used signature+hash only.
- **Fix:** Added pre_train_gate.review_accept_owner_approval and --review-accept-approval CLI intake mode in pre_train_gate.main calling signing.approval_review_window_open (real Ed25519 temp-HEAD tests assert spy called on production CLI and expired exp DENY exit 1, open window exit 0, dataset verify still succeeds on expired exp).
- **Source:** Helium round-7 MEDIUM 'approval_review_window_open never called' — status: fixed

## 2026-12-26 — HIGH — ops/pre_train_gate.py
- **Finding:** Gate review found intake --root allowed caller to point owner public-key git trust anchor at attacker repo and forge approvals.
- **Fix:** Removed --root CLI flag and root parameter from review_accept_owner_approval; intake always verifies under module ROOT git-HEAD key; tests patch module ROOT constant (no production override) and assert CLI rejects --root with SystemExit.
- **Source:** adversary gate T1 review finding 1 — status: fixed

## 2026-12-26 — HIGH — ops/promote_gate.py
- **Finding:** check_serving throughput branch selected by mode string alone skipped ignore_eos, completion floor and ignored malformed min_tok_s.
- **Fix:** Throughput branch now requires literal ignore_eos=True, positive n_probes matching measurement count, min_completion_tokens >= default floor with per-measurement completion_tokens >= floor, and present finite numeric min_tok_s before min-of-N comparison; tests for every bypass probe.
- **Source:** adversary gate T1 review findings 2 and 3 — status: fixed

## 2026-12-26 — MEDIUM — ops/promote_gate.py
- **Finding:** test_pool and dev_pool pins were read via two independent verify_file_matches_head calls enabling mixed-snapshot contract pins (T1,D2).
- **Fix:** _contract_pool_pins reads verified contract bytes ONCE and derives both pins from same raw bytes; unit test asserts verify_file_matches_head called exactly once even if second call would return different snapshot.
- **Source:** adversary gate T1 review finding 4 — status: fixed

## 2026-12-26 — HIGH — ops/promote_gate.py
- **Finding:** Throughput mode bypassed ignore_eos/floor and malformed min_tok_s; test/dev pins read two snapshots; throughput floor conflicted with spec Behavior 8.
- **Fix:** Throughput requires literal ignore_eos=True, n_probes match, present finite min_tok_s, probe_tokens positive int and completion_tokens >= int(0.95*probe_tokens) matching spec Behavior 8 defaults (486 for 512); pins read from one verified snapshot.
- **Source:** adversary gate T1 round 1 & 2 reviews — status: fixed

## 2026-12-26 — HIGH — ops/promote_gate.py
- **Finding:** Dev-pool check hashed only CLI --dev-pool file, not the dev_pool_hash recorded inside verdict evidence.
- **Fix:** check_verdict now requires verdict dev_pool_hash == contracted dev_pool_sha256 (expected_dev_pool_sha); baseline fixtures carry dev_pool_hash and negative test proves substituted verdict hash DENIES even with genuine CLI file.
- **Source:** adversary gate T1 round 2 finding 1 — status: fixed

## 2026-12-26 — HIGH — ops/override_ledger.py
- **Finding:** Plan v2.2 required tamper-evident override/skip accounting in promote_gate (no pre-existing override ledger file existed in repo HEAD before this change).
- **Fix:** Hash-chained Ed25519-signed ledger read under shared cross-process lock via verify_for_gate; external HEAD-verified spec/override_ledger_anchor.json provides exact count/head match (blocks truncation and in-flight generation races) AND supplies integer diagnostic_only_skip_max cap enforced unconditionally from that anchor (not from any program contract); override requires 64-hex amendment_sha256 matching existing amendment_path bytes; I/O/lock OSError returns status='io_error' classified into transient_errors so main() never persists a transient REJECTED.
- **Source:** Helium frontier plan review #2 condition 2 — status: fixed
