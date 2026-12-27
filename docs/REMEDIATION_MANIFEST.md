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


## Phase 0 tier-2 daily-docket audit remediation (2026-12-26)

- **ID:** P0-REC-DS-REPLAY (HIGH, `ops/pre_train_gate.py`)
- **Finding:** Audit finding 47f5 F1 HIGH: Phase 1 audit and license receipts could be replayed against a different dataset (dataset_path only row-counted).
- **Fix:** Verified dataset sha256 required in receipts AND passed as expected_dataset_sha256 + expected_license_manifest_sha256 into verify_audit_report_file; both fields live inside Ed25519-signed reexec audit payload so neither dataset swap, unsigned receipt edit, nor manifest swap passes. Tested with cross-dataset, manifest-swap and tampered-JSON cases.
- **Source:** adversary tier-2 audit artifacts audit_20261226-183732-47f5c37e99.md and audit_20261226-182717-98173b0df7.md — status: fixed

- **ID:** P0-SBG-FOREIGN-PORT (HIGH, `ops/serving_bench_gate.py`)
- **Finding:** Audit finding 47f5 F2 HIGH: ignore-EOS benchmark could measure an unrelated server already occupying --port.
- **Fix:** Added _port_in_use pre-spawn refusal (never spawns on occupied port) and proc.poll() liveness checks during startup loop, before each probe and after each response so an exited spawn cannot redirect probes. Tested with real occupied socket (Popen mocked to assert never called) and early-exit fake Popen.
- **Source:** adversary tier-2 audit artifacts audit_20261226-183732-47f5c37e99.md and audit_20261226-182717-98173b0df7.md — status: fixed

- **ID:** P0-REC-TEACHER-DEFAULT (MEDIUM, `ops/pre_train_gate.py`)
- **Finding:** Audit finding 47f5 F3 MEDIUM: missing or empty teacher_kind defaulted to clearance-exempt local_open_weight (fail open).
- **Fix:** teacher_kind must be explicitly present non-empty string; only exact local_open_weight skips signed legal clearance. Tested missing key, empty string and whitespace-only string.
- **Source:** adversary tier-2 audit artifacts audit_20261226-183732-47f5c37e99.md and audit_20261226-182717-98173b0df7.md — status: fixed

- **ID:** P0-SBG-NAN-PASS (MEDIUM, `ops/serving_bench_gate.py`)
- **Finding:** Audit finding 47f5 F4 MEDIUM: --min-tok-s nan and NaN/Inf measurement tok_s bypassed comparisons yielding pass=True and non-standard JSON.
- **Fix:** min_tok_s validated finite >0 and every measurement tok_s validated finite non-bool numeric; non-finite values replaced with None in report measurements copy so json.dumps(..., allow_nan=False) succeeds. Tested nan/inf/-inf/0/negative thresholds and nan/inf measurements.
- **Source:** adversary tier-2 audit artifacts audit_20261226-183732-47f5c37e99.md and audit_20261226-182717-98173b0df7.md — status: fixed

- **ID:** P0-SBG-PRESET-CRASH (MEDIUM, `ops/serving_bench_gate.py`)
- **Finding:** Audit finding 47f5 F5 MEDIUM: evaluate_ignore_eos lacked explicit missing-preset guard before preset access.
- **Fix:** Explicit guard for parse error, non-dict or empty preset returning structured (False, report) with preset-missing reason and models_ini_sha256; tested on real ini missing preset and mocked None parse result.
- **Source:** adversary tier-2 audit artifacts audit_20261226-183732-47f5c37e99.md and audit_20261226-182717-98173b0df7.md — status: fixed

- **ID:** P0-SBG-MEDIAN-EVEN (LOW, `ops/serving_bench_gate.py`)
- **Finding:** Audit finding 47f5 F6 LOW: even-sized probe set median used upper middle element instead of mean of two middles.
- **Fix:** Standard median computation for odd/even n; [100,200,300,400] -> 250.0 asserted.
- **Source:** adversary tier-2 audit artifacts audit_20261226-183732-47f5c37e99.md and audit_20261226-182717-98173b0df7.md — status: fixed

- **ID:** P0-SBG-DICT-NONE-CRASH (LOW, `ops/serving_bench_gate.py`)
- **Finding:** Audit finding 47f5 F7 LOW: measurements=[None] crashed dict(None) after malformed checks.
- **Fix:** Safe _clean_measurement mapper returns {} for non-dict entries; measurements=[None] returns failing report without exception.
- **Source:** adversary tier-2 audit artifacts audit_20261226-183732-47f5c37e99.md and audit_20261226-182717-98173b0df7.md — status: fixed

- **ID:** P0-PRL-MSG-AGGREGATE (MEDIUM, `ops/pre_rl_gate.py`)
- **Finding:** Audit finding 9817 F1 MEDIUM: aggregating message contents into one string let identical 13-word message buried in 100 unique words evade both SHA and Jaccard.
- **Fix:** _extract now emits EACH individual non-empty message content as a separate variant (plus prompt and joined text) so exact SHA overlap catches the shared message regardless of surrounding unique words. Tested exact 100-unique-word suffix scenario.
- **Source:** adversary tier-2 audit artifacts audit_20261226-183732-47f5c37e99.md and audit_20261226-182717-98173b0df7.md — status: fixed

- **ID:** P0-PRL-FALSY-MSGS (MEDIUM, `ops/pre_rl_gate.py`)
- **Finding:** Audit finding 9817 F2 MEDIUM: item.get('messages') or [] coerced falsy non-list False/''/0/{} to valid empty list.
- **Fix:** Only None (absent/null) maps to [] while False/''/0/{} flow into isinstance list check and increment bad_count (fail closed). Tested all four falsy non-list containers.
- **Source:** adversary tier-2 audit artifacts audit_20261226-183732-47f5c37e99.md and audit_20261226-182717-98173b0df7.md — status: fixed

- **ID:** P0-HW-MOUNT-UNESCAPE (MEDIUM, `ops/hardware_inventory.py`)
- **Finding:** Audit finding 9817 F3 MEDIUM: _parse_proc_mounts decoded only \040 missing \011 tab, \012 newline and \134 backslash.
- **Fix:** Single-pass regex re.sub over all four octal escapes (no double decoding of \134040). Tested space/tab/newline/backslash and literal \134040.
- **Source:** adversary tier-2 audit artifacts audit_20261226-183732-47f5c37e99.md and audit_20261226-182717-98173b0df7.md — status: fixed

- **ID:** P0-HW-AVAIL-PAGES-EXC (LOW, `ops/hardware_inventory.py`)
- **Finding:** Audit finding 9817 F4 LOW: SC_AVPHYS_PAGES sysconf raising ValueError discarded already-computed total RAM.
- **Fix:** Total pages/page_size and avail pages queried in separate try/except blocks so avail failure yields (total_gb, None). Tested ValueError on avail key.
- **Source:** adversary tier-2 audit artifacts audit_20261226-183732-47f5c37e99.md and audit_20261226-182717-98173b0df7.md — status: fixed

- **ID:** P0-PRL-CLI-TEST-BLIND (LOW, `tests/test_pre_rl_gate.py`)
- **Finding:** Audit finding 9817 F5 LOW: signed-contract CLI test passed even if program_contract loading itself failed with perr.
- **Fix:** Test now asserts absence of 'program contract load failed', presence of scaffold_sha problem, and positive control with matching scaffold exits 0.
- **Source:** adversary tier-2 audit artifacts audit_20261226-183732-47f5c37e99.md and audit_20261226-182717-98173b0df7.md — status: fixed


## Phase 0 T4 pre-commit gate round gate_20261226-190158 remediation (2026-12-26)

- **ID:** P0-SBG-BASE-PASS-DROP (MEDIUM, `ops/serving_bench_gate.py`)
- **Finding:** Pre-commit gate gate_20261226-190158 F1: base_pass=False was dropped from reason derivation so clean measurements with base_pass=False reported pass=True.
- **Fix:** Restored explicit base_pass reason when not base_pass and pass requires (not reasons) and bool(base_pass). Tested base_pass=False with clean measurements and no reasons_extra.
- **Source:** gate_20261226-190158.md

- **ID:** P0-SBG-PROBE-TOKENS-VALID (MEDIUM, `ops/serving_bench_gate.py`)
- **Finding:** Pre-commit gate F2: nonpositive, fractional or bool probe_tokens could produce pass=True via floor clamp.
- **Fix:** Strict probe_tokens check (int >=1, not bool) appends fail-closed reason and normalizes report probe_tokens to safe int. Tested 0, -4, 2.5, True, False.
- **Source:** gate_20261226-190158.md

- **ID:** P0-REC-LM-TOCTOU (MEDIUM, `ops/pre_train_gate.py`)
- **Finding:** Pre-commit gate F3: lm_sha hashed Path(lp).read_bytes() and evaluate_manifest reopened Path(lp) (TOCTOU window).
- **Fix:** License manifest read ONCE into lm_bytes; lm_sha and parsed man_obj both derive from that single byte buffer and evaluate_manifest(man_obj) evaluates that exact in-memory dict. Tested with side-effecting Path.read_bytes wrapper that overwrites file on disk after first read with invalid sources manifest — gate still passes on hashed/evaluated A bytes.
- **Source:** gate_20261226-190158.md

- **ID:** P0-SBG-IDENTITY-AND-OERR (MEDIUM, `ops/serving_bench_gate.py`)
- **Finding:** Pre-commit gate F4: port precheck/liveness checks did not verify model identity and _port_in_use swallowed OSError returning False.
- **Fix:** _port_in_use lets OSError propagate (fail closed). Spawn appends --alias phase0-tps-<port>; readiness and every probe verify /props model_path realpath/normcase equality with preset model (ValueError while unpopulated retries; RuntimeError mismatch aborts immediately) and /v1/models alias id; probe payload model field set to alias. Tested _port_in_use OSError and wrong-model_path /props rejection.
- **Source:** gate_20261226-190158.md

- **ID:** P0-SBG-MEDIAN-OVERFLOW (MEDIUM, `ops/serving_bench_gate.py`)
- **Finding:** Pre-commit gate F5: 0.5*(a+b) even median could overflow two ~1e308 finite values to Infinity.
- **Fix:** Median uses (0.5*a + 0.5*b) avoiding sum overflow plus final math.isfinite guard on median and min_tps. Tested [1e308,1e308] allow_nan=False.
- **Source:** gate_20261226-190158.md

- **ID:** P0-SBG-HUGE-INT-OVERFLOW (LOW, `ops/serving_bench_gate.py`)
- **Finding:** Pre-commit gate F6: math.isfinite(10**1000) raised OverflowError crashing report builder instead of structured denial.
- **Fix:** Central _as_finite_float helper wraps float(v) in try/except (OverflowError, ValueError, TypeError) and math.isfinite; used for both tok_s and min_tok_s. Tested 10**1000 in both positions.
- **Source:** gate_20261226-190158.md


## Phase 0 T4 gate round gate_20261226-191523 remediation (2026-12-26)

- **ID:** P0-REC-TEACHER-SIGNED-BIND (HIGH, `ops/pre_train_gate.py`)
- **Finding:** Pre-commit gate gate_20261226-191523 F1 HIGH: teacher_kind remained only in unsigned receipts JSON so editing teacher_kind to local_open_weight skipped legal clearance.
- **Fix:** build_signed_report gains teacher_kind signed payload field and verify_audit_report_file gains expected_teacher_kind; verified_sft_receipts_check validates non-empty teacher_kind BEFORE audit verification and requires signed doc teacher_kind == receipts teacher_kind. Editing unsigned teacher_kind from paid_api to local_open_weight while dropping clearance now fails signature/binding check (unit-tested with positive paid_api control).
- **Source:** gate_20261226-191523.md

- **ID:** P0-SBG-MODELS-ALIAS-STRICT (MEDIUM, `ops/serving_bench_gate.py`)
- **Finding:** Pre-commit gate F2: empty or malformed /v1/models data produced ids=[] and if ids and alias not in ids skipped alias verification returning True.
- **Fix:** _verify_server_identity now requires top-level dict with non-empty data list where every entry is a dict with string id and alias in ids, else raises RuntimeError. Tested 5 malformed/empty/wrong-alias payloads plus valid control.
- **Source:** gate_20261226-191523.md

- **ID:** P0-SBG-HUGE-PT-AND-STR (MEDIUM, `ops/serving_bench_gate.py`)
- **Finding:** Pre-commit gate F3: probe_tokens=10**1000 passed pt_valid then 0.95*pt_val raised OverflowError; repr/str of 10**5000 could raise ValueError on digit-limit runtimes.
- **Fix:** _probe_tokens_ok bounds int in [1, 10000000]; floor computed by integer math (pt_val*95)//100; _safe_desc wraps repr in try/except and _clean_measurement clamps ints >10**15 to None so json.dumps(allow_nan=False) never raises. Tested 10**1000 and 10**5000 in probe_tokens, tok_s, min_tok_s, completion_tokens.
- **Source:** gate_20261226-191523.md

- **ID:** P0-SBG-PRELAUNCH-VALIDATE (LOW, `ops/serving_bench_gate.py`)
- **Finding:** Pre-commit gate F4: evaluate_ignore_eos launched server and ran probes before validating probe_tokens/min_tok_s.
- **Fix:** Shared _config_reasons helper used by both builder and evaluate_ignore_eos; invalid probe/threshold config sets base_ok=False before measure_tps_ignore_eos call. Tested 6 invalid (probe_tokens, min_tok_s) combinations asserting measure_tps_ignore_eos mock never called.
- **Source:** gate_20261226-191523.md


- **ID:** P0-LICENSE-BYTES-CALLEE
- **Finding:** Pre-commit gate gate_20261226-192921: evaluate_manifest(man_obj dict) without ingest_license_gate.py in staged diff left callee contract unverified for reviewer; also raw dict branch re-serialized man dict for manifest_sha256 instead of raw file bytes.
- **Fix:** Added explicit raw-bytes branch (isinstance(manifest, (bytes, bytearray))) to ops/ingest_license_gate.py evaluate_manifest (committed in sibling T4 tranche 1 commit fd42c09 on this branch): parses JSON from exact man_bytes buffer and report manifest_sha256 = sha256(man_bytes). pre_train_gate passes single-read lm_bytes and asserts lrep['manifest_sha256'] == lm_sha. Unit-tested raw bytes exact hash and invalid bytes fail-closed.
- **Source:** gate_20261226-192921.md


- **ID:** P0-SBG-INISHA-NONE
- **Finding:** Pre-commit gate gate_20261226-194558: evaluate_ignore_eos swallowed OSError reading models.ini for sha256 (ini_sha=None, no reason) and builder did not validate ini_sha, so pass=True could pair with models_ini_sha256=None.
- **Fix:** build_ignore_eos_report now rejects non-64-hex ini_sha unconditionally and evaluate_ignore_eos computes ini_sha_ok into base_ok and appends explicit ini-sha reason (preventing passing reports that promote_gate.check_serving would reject for missing ini sha). Tested RED-first for both builder and evaluate paths.


## Phase 0 T4 gate round gate_20261226-195454 remediation (2026-12-26)

- **ID:** P0-INI-SINGLE-BUFFER (MEDIUM)
- **Finding:** Gate 195454 F1: models.ini parsed via parse_ini_preset path read and hashed via separate Path.read_bytes (pathname swap race could attribute preset A to digest B).
- **Fix:** evaluate_ignore_eos reads ini_bytes ONCE into memory, computes ini_sha from ini_bytes and parses preset via pure parse_ini_text(ini_bytes.decode(...)) (parse_ini_preset refactored to delegate to parse_ini_text). Test asserts ini opened/read exactly once and hashed sha matches parsed buffer.

- **ID:** P0-MODEL-SHA-VALID (MEDIUM)
- **Finding:** Gate 195454 F2: builder accepted model_sha=None or non-hex producing pass=True; evaluate_ignore_eos model_sha had if Path(model).is_file() branch with no failing else leaving base_ok True on missing hash.
- **Fix:** build_ignore_eos_report unconditionally requires 64-hex model_sha and ini_sha (rejects None/not-hex/None-typed). evaluate_ignore_eos hashes inside try block (any failure appends error reason and base_ok False) and folds model_sha_ok into base_ok. RED-first tests for model_sha=None and not-hex.

- **ID:** P0-MODEL-SNAPSHOT-BIND (HIGH)
- **Finding:** Gate 195454 F3: model quant/hash and served bytes not bound to one snapshot — same-path replacement between hashing and server load or during run left realpath equality passing.
- **Fix:** Model snapshot bound by (1) realpath resolved ONCE before locking and used for lock, quant_check and server preset (symlink retarget cannot redirect); (2) Windows CreateFileW FILE_SHARE_READ exclusive of write/delete sharing held across hash, quant and server (non-Windows refuses RuntimeError, no unprotected fallback).

- **ID:** P0-MEAS-JSON-SAFE (LOW)
- **Finding:** Gate 195454 F4: _clean_measurement preserved arbitrary values (object() or nested 10**5000) and builder stored raw model_sha/ini_sha objects causing json.dumps TypeError/ValueError.
- **Fix:** Recursive _json_safe sanitizer (depth-capped, list/dict-bounded) converts only JSON-safe primitives with finite floats and bounded ints and replaces unknown objects with type-name strings; model_sha/ini_sha/preset/quant stored in report are type-guarded strings/None. Tested with object() fields, nested 10**5000, and object() digests under json.dumps(allow_nan=False).

- **ID:** P0-SBG-KERNEL-CONN-PID
- **Finding:** Foreign server spoofing via self-reported HTTP identity strings and cross-connection identity sampling races.
- **Fix:** Server process identity verified WITHOUT spoofable HTTP /props or /v1/models strings: one persistent http.client.HTTPConnection carries readiness, warmup and all probes, and after EVERY response is read _verify_conn_owner queries kernel GetExtendedTcpTable for the ESTABLISHED server-side row matching THAT connection's exact (server_port, client_local_port) 5-tuple and requires owner PID == proc.pid. Verified on real child http.server process (owner PID matched across keep-alive responses; wrong PID rejected); logic tests exercise persistent measure_tps loop against real child HTTP server.
- **Source:** gate_20261226-210802.md

- **ID:** P0-SBG-LOADED-MODEL-BOUND
- **Finding:** Spawned process PID ownership and model-file lock alone did not prove which model file the process loaded.
- **Fix:** Loaded-model binding verified over process-owned persistent socket: _verify_loaded_model_on_conn issues GET /props on the SAME persistent connection, reads bytes, checks status 200, first proves via kernel TCP 5-tuple table that THIS socket's server-side PID == proc.pid, and only then compares realpath(props.model_path) to locked expected model_real realpath (called at readiness and after all probes). Readiness loop re-raises verification RuntimeErrors immediately (never retries semantic mismatch for 300s; HTTP non-200 startup 503 retries as OSError). Tested against real child HTTP server: matching model passes measure_tps loop, mismatched model_path raises RuntimeError fast (file tests 16/16 in 3.46s).
- **Source:** gate loaded-model review


## Phase 0 T4 gate_20261226-214716 remediation

- **ID:** P0-SBG-HTTP-STATUS-CHECK (HIGH)
- **Finding:** Failed chat HTTP responses (e.g. 503 with usage JSON) counted as throughput probes
- **Fix:** Probe loop checks resp.status == 200 after resp.read() and raises RuntimeError before parsing usage or recording measurements. Tested with owned child server returning 503 + completion_tokens=512 body: RuntimeError with 'HTTP 503'.

- **ID:** P0-SBG-TIMEOUT-HONORED (MEDIUM)
- **Finding:** Persistent HTTPConnection socket stayed on 5s startup timeout ignoring caller timeout (e.g. 900s)
- **Fix:** _apply_timeout_to_conn sets both conn.timeout and existing conn.sock.settimeout(float(timeout)) right after readiness before probes. Unit-tested on mock conn.

- **ID:** P0-SBG-PROPS503-RETRY (MEDIUM)
- **Finding:** /props non-200 startup 503 raised RuntimeError and got re-raised as non-retryable by readiness loop
- **Fix:** _verify_loaded_model_on_conn raises OSError for non-200 /props so readiness retries transient startup non-200, while semantic model_path/owner mismatches still raise RuntimeError immediately. Tested child server returning 503 once on /props then 200: benchmark completes cleanly.

- **ID:** P0-SBG-DRAFT-LOCK (MEDIUM)
- **Finding:** Only main model locked; speculative draft model file/symlink left mutable during server load
- **Fix:** All draft model keys (spec-draft-model, model-draft, -md) resolved via realpath into server_preset and locked alongside main model via contextlib.ExitStack of _locked_model_read across hash/quant/measure. Tested draft write_bytes blocked with OSError during measure and resolved real path in server preset.

- **ID:** P0-SBG-CLEAN-VALUE-VALIDATE
- **Finding:** Validation/aggregation mismatch between raw measurement values and cleaned emitted values.
- **Fix:** Measurement loop now validates and aggregates from cm = _clean_measurement(m) (the exact values emitted into report['measurements']) for both tok_s and completion_tokens instead of raw m values clamped later by _json_safe — eliminating raw-vs-emitted divergence where 10**16 validated finite but emitted None under pass=True. RED-first tested tok_s=10**16 returning pass=False and passing reports emitting non-null numeric tok_s.

- **ID:** T4S2-UNITTEST-DISCOVERY-AND-PORT-HANDOFF
- **Finding:** Standalone tests skipped by unittest.main() and child-server port bind-close race.
- **Fix:** Consolidated all standalone module-level test functions into unittest.TestCase classes (21 TestCase methods; both pytest and direct unittest.main() pass 21/21). Replaced all close-before-bind port patterns with _running_inprocess_server (single @contextlib.contextmanager): an in-process HTTPServer is bound atomically ONCE on OS-assigned port 0 and its listening socket is never closed or rebound; measure_tps_ignore_eos receives that live port with _port_in_use mocked False for the pre-launch check only and Popen returning _DummyProc(pid=os.getpid()), so real HTTP traffic, persistent-connection GetExtendedTcpTable owner-PID checks and loaded-model checks run against an already-bound server with zero port-steal window. Added @unittest.skipUnless(os.name == 'nt') Windows TCP-owner-PID guard to test_persistent_connection_owner_pid_and_measure_loop_against_real_child matching its three sibling tests. Also removed unused _text helper from ops/pre_rl_gate.py.

- **ID:** T4S2-GATE-R2-PORT-REBIND-AND-NT-GUARD
- **Finding:** gate_20261226-224841 F1 close-before-rebind window and F2 missing non-Windows guard on owner-PID integration test.
- **Fix:** Consolidated all standalone module-level test functions into unittest.TestCase classes (21 TestCase methods; both pytest and direct unittest.main() pass 21/21). Replaced all close-before-bind port patterns with _running_inprocess_server (single @contextlib.contextmanager): an in-process HTTPServer is bound atomically ONCE on OS-assigned port 0 and its listening socket is never closed or rebound; measure_tps_ignore_eos receives that live port with _port_in_use mocked False for the pre-launch check only and Popen returning _DummyProc(pid=os.getpid()), so real HTTP traffic, persistent-connection GetExtendedTcpTable owner-PID checks and loaded-model checks run against an already-bound server with zero port-steal window. Added @unittest.skipUnless(os.name == 'nt') Windows TCP-owner-PID guard to test_persistent_connection_owner_pid_and_measure_loop_against_real_child matching its three sibling tests. Also removed unused _text helper from ops/pre_rl_gate.py.

- **ID:** CI-OOB-FINGERPRINT-ENV-INTAKE-TEST
- **Finding:** Intake test random keypair clashed with job-wide SEC_OWNER_PUBLIC_KEY_SHA256 on CI windows-latest.
- **Fix:** In tests/test_pre_train_intake.py setUp, patch SEC_OWNER_PUBLIC_KEY_SHA256 (signing.OUT_OF_BAND_KEY_FINGERPRINT_ENV) via mock.patch.dict to sha256 of the test's own generated raw Ed25519 public key bytes with addCleanup stop; added test_mismatched_out_of_band_fingerprint_denied_even_for_valid_signature proving wrong fingerprint still denies a valid signature. ops/signing.py unchanged (hash-object d081c70d...). Root cause of CI PR#5 failure: .github/workflows/trust-roots.yml sets repo variable SEC_OWNER_PUBLIC_KEY_SHA256 job-wide while test fixture used random temp keypairs without setting that env, so _check_out_of_band_fingerprint correctly failed closed on CI but env was unset locally.

- **ID:** YK-PIN-WIPE-ARRAY-COPY-GATE
- **Finding:** Arrays.fill targeted fresh toCharArray() copy rather than PIN array given to ks.load.
- **Fix:** Interim remediation row consolidated into canonical fix row YK-FINAL-CONSOLIDATED (defect closed in final YK batch design; superseded intermediate implementation text omitted to keep manifest compact).
- **ID:** YK-BATCH-VERIFY-DEFAULT-AND-DEAD-RUNNER
- **Finding:** Batch signer skipped local verify by default and ignored runner= injection parameter.
- **Fix:** Interim remediation row consolidated into canonical fix row YK-FINAL-CONSOLIDATED (defect closed in final YK batch design; superseded intermediate implementation text omitted to keep manifest compact).
- **ID:** YK-GATE-R3-OOB-BINDING-P256-TEST
- **Finding:** OOB fingerprint omitted in HEAD SPKI helper, key-selection sha unbound from verification SPKI, and vacuous P-256 refusal test.
- **Fix:** Interim remediation row consolidated into canonical fix row YK-FINAL-CONSOLIDATED (defect closed in final YK batch design; superseded intermediate implementation text omitted to keep manifest compact).
- **ID:** YK-GATE-R4-AUTH-ROOT-CHILD-LIFECYCLE-PS1-BSTR
- **Finding:** Explicit spki_der bypassed HEAD/OOB root; child cleanup skipped on BaseException or unverified kill failure; PS1 BSTR release not in finally.
- **Fix:** Interim remediation row consolidated into canonical fix row YK-FINAL-CONSOLIDATED (defect closed in final YK batch design; superseded intermediate implementation text omitted to keep manifest compact).
- **ID:** YK-GATE-R5-CONSOLE-PIN-POLL-STATUS-BOUNDARY-DEDUP
- **Finding:** Hardcoded pubkey status, PIN in env/String copies, duplicate defs, 16MiB boundary mismatch, Popen flag race.
- **Fix:** Interim remediation row consolidated into canonical fix row YK-FINAL-CONSOLIDATED (defect closed in final YK batch design; superseded intermediate implementation text omitted to keep manifest compact).
- **ID:** YK-GATE-R6-STDIN-PIPE-PIN-ENTRY-ORDER-POLL
- **Finding:** gate_20261227-005434 F1 HIGH duplicate premature __main__ guard called main() before def; F2 unreaped child cleanup semantics mismatch; F3 System.console() null under redirected stdout/stderr launch; F4 stale module docstring describing PS Read-Host/env PIN flow.
- **Fix:** Interim remediation row consolidated into canonical fix row YK-FINAL-CONSOLIDATED (defect closed in final YK batch design; superseded intermediate implementation text omitted to keep manifest compact).
- **ID:** YK-FINAL-CONSOLIDATED
- **Finding:** Consolidated final YK trust-root and hardware batch signing remediation across gate review rounds (all classes closed; supersedes interim YK-* rows).
- **Fix:** Canonical verified YK design: PIN via getpass.getpass -> Java System.in byte[]/char[] wiped in one outer finally before signing (no env/arg/String PIN); root always _expected_spki_from_head() (SPKI DER parse + SECP384R1 curve + SEC_OWNER_PUBLIC_KEY_SHA256 OOB pin; no caller key override). Immutable tuple-of-bytes message snapshot after pre-copy count/size checks; budget scan via json.loads on bytes (UTF-8 BOM/UTF-16/32 auto-detect, parse_float=Decimal, object_pairs_hook rejecting duplicates; all budget values type-validated before dedup) with exact Decimal typed confirmation before PIN; make_envelope confirm_budget_ceiling Decimal check with exact signature documented in spec. Bounded file/sig reads, Java readBounded, bounded _tail_text log reads and file-handle compiler output (no capture_output). rmtree cleans when child poll() confirms exit or pre_spawn_phase (pre-Popen failures clean temp dir); only uncertain post-Popen no-handle window preserves dir and unreaped child raises RuntimeError. Strict hex whitelist on signature hex; --check-pubkey exits 2 on mismatch/error in all flag combinations; test class named TestYkEcdsaRootVerify matching default Test* pytest discovery (collect-only count verified equal to AST test method count); single __main__ guard after main; JSON/MD parity. Additional final review closures: removed redundant unmocked FakeProc helper call in lifecycle test section C (all taskkill calls now mocked with asserted mock invocation so tests can never taskkill a real PID) and changed temp-dir cleanup to shutil.rmtree without ignore_errors=True so AV/permission deletion errors propagate visibly instead of silently returning success. Hermetic test hygiene verified in latest pass: rmtree spies use named factory _mk_rm_spy with optional real deletion and tearDown sweeps any test-preserved yk-sign-* dirs AFTER mocks exit; section C mocks both os.name=='nt' taskkill path and os.name=='posix' fake kill path so tests never invoke real process termination on any host OS.

- **ID:** KG-T2-LOAD-HASHES-FAILCLOSED
- **Finding:** Malformed JSON hash file fell back to line-splitting producing nonmatching literal string; arbitrary non-64-hex lines accepted.
- **Fix:** _load_hashes rejects malformed JSON-like input with ValueError and validates every entry is exact 64-hex sha256 (strip/lower canonicalized).

- **ID:** KG-T2-API-DECONTAM-CANONICAL
- **Finding:** Direct build_tasks(decontam_hashes=...) did not strip/lowercase caller hashes (uppercase/padded hash bypassed).
- **Fix:** build_tasks canonicalizes direct API hashes via {str(h).strip().lower() for h in (decontam_hashes or [])} before comparing.

- **ID:** KG-T2-GEN-COUNT-POSTCONDITION
- **Finding:** Attempt exhaustion or max_attempts_multiplier=0 returned partial/empty rows as success and wrote partial outputs with exit 0.
- **Fix:** multiplier<1 refused and len(rows)==count postcondition raises before write_outputs; main writes files only after build_tasks succeeds.

- **ID:** KG-T2-LOOKUP-OPERR-PROPAGATE
- **Finding:** lookup_cwe_graph broad except conflated missing/corrupt config or KG with unknown IDs via found=False.
- **Fix:** Removed broad try/except around load_config/_graph so operational errors propagate; valid unknown str IDs still return found=False.

- **ID:** KG-T2-SAMPLER-ONESHOT-ITER
- **Finding:** compute_sampling_weights rebuilt set(node_ids) per node exhausting one-shot iterators.
- **Fix:** Materializes wanted_ids = set(node_ids) ONCE before filtering.
