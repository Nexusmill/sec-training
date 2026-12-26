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
