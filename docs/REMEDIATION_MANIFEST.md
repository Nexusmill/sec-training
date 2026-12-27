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

- **ID:** DEV160-T6-DIRECTIONAL-STATS
- **File:** ops/dev160_eval.py
- **Finding:** One-sided McNemar used P(X<=min(b,c)) so significant candidate regression passed promotion gate; greater/less alternatives returned identical values; less permutation used greater tail.
- **Fix:** mcnemar_exact exposes p_cand_greater=P(X>=b) (improvement) and p_cand_less=P(X<=b); mcnemar_exact_pvalue maps greater/one_sided and less to distinct tails; permutation greater vs less branched; promotion_gate requires b_wins > c_wins AND p_cand_greater<alpha and permutation alternative='greater'; selftest direction updated.

- **ID:** DEV160-T6-TRACK-RUNAWAY-EMPTY
- **File:** ops/dev160_eval.py
- **Finding:** Non-routine track runaway_rate checked tokens>=cap only and omitted empty final answers.
- **Fix:** track_metrics non-routine branch computes tokens>=cap OR empty/whitespace answer.

- **ID:** DEV160-T6-FIREWALL-FAILCLOSED
- **File:** ops/dev160_pool.py
- **Finding:** Template firewall skipped missing/SyntaxError sources and returned ok=True with zero templates.
- **Fix:** extract_generator_templates raises PoolError on missing/OSError/SyntaxError; check_template_firewall raises PoolError if configured sources yield zero templates.

- **ID:** DEV160-T6-NOTES-AND-SELFTEST-SYNC
- **File:** config/dev160.json
- **Finding:** _notes still claimed non-null pinned candidates were null and selftest sp_null used default non-null config.
- **Fix:** config/_notes updated truthfully; _selftest passes explicit null candidates override; both --selftest CLIs verified rc=0 in unit tests.

- **ID:** DEV160-T6-MEM-COUNTER-SHARED
- **File:** ops/dev160_eval.py
- **Finding:** No-path ComparisonBudget used per-instance _mem instead of shared _MEM_COUNTER.
- **Fix:** No-path ComparisonBudget reads/writes shared _MEM_COUNTER under process RLock.

- **ID:** DEV160-T6-FILE-COUNTER-ATOMIC
- **File:** ops/dev160_eval.py
- **Finding:** File-backed budget check-then-write had no inter-process lock or atomic replace.
- **Fix:** allow uses process RLock + OS file lock (msvcrt/fcntl with config timeout) with fresh disk reload inside lock and temp-file os.replace; 8-thread/8-instance test yields exactly 12 allows.

- **ID:** DEV160-R2-CONFIG-FINAL-POOL-LOADED
- **File:** ops/dev160_pool.py
- **Finding:** Separate-dev build with only config paths left test_ref empty (fallback required explicit source_path argument) so ID/SHA held-out overlap checks were vacuous.
- **Fix:** build_pool separate_dev branch loads config['final_test_pool_path'] whenever explicit test_624_items/test_624_path absent and test_ref still empty, raising PoolError fail-closed if path unset/missing or loads zero items; unit test verifies clean build and injected test-pool ID/prompt refusal without explicit test args.

- **ID:** DEV160-R2-BINARY-MCNEMAR-EXCLUSIVE
- **File:** ops/dev160_eval.py
- **Finding:** Binary promotion ORed stat_avg/stat_perm into stat_ok so single [1] vs [0] (McNemar p=0.5 non-significant) passed via bootstrap.
- **Fix:** promotion_gate sets stat_ok = stat_mcn if binary else (stat_avg or stat_perm): binary inputs require direction-guarded exact McNemar (b_wins>c_wins and p_cand_greater<alpha); continuous avg@4 uses bootstrap/permutation. Unit test verifies single [1] vs [0] returns pass=False.

- **ID:** DEV160-R2-POSIX-NB-LOCK-DEADLINE
- **File:** ops/dev160_eval.py
- **Finding:** POSIX budget lock used blocking fcntl.flock(LOCK_EX) ignoring comparison_lock_timeout_s.
- **Fix:** POSIX _acquire_os_lock uses LOCK_EX|LOCK_NB in retry loop with monotonic deadline = lock_timeout_s and poll interval = lock_poll_s raising TimeoutError; hermetic unit test injects fake fcntl module and asserts TimeoutError within <3s.

- **ID:** DEV160-R3-EMPTY-EXPLICIT-REFUSED
- **File:** ops/dev160_pool.py
- **Finding:** Explicit test_624_items=[] or zero-row test_624_path suppressed fallback and left test_ref empty with vacuous overlap checks.
- **Fix:** build_pool separate_dev branch raises PoolError whenever separate_dev and not test_ref after all loading/fallback steps before overlap checks; unit test covers both forms.

- **ID:** DEV160-R3-SINGLE-CANDIDATE-MARGIN
- **File:** ops/dev160_eval.py
- **Finding:** select_prompt fabricated 0.0 runner-up for len(ranked)==1.
- **Fix:** select_prompt returns empty fallback with margin_pp=0.0 when len(ranked)<2; unit tests cover select_prompt and wrapper.

- **ID:** DEV160-R3-BUDGET-AFTER-VALIDATION
- **File:** ops/dev160_eval.py
- **Finding:** budget.allow charged durable counter before validation so malformed calls denied later valid comparison.
- **Fix:** promotion_gate validates required runaway metrics first and charges budget only inside valid non-empty paired statistical branch; 24 malformed calls leave counter unchanged and subsequent valid call not budget-exceeded.

- **ID:** DEV160-R3-PROVENANCE-CONSISTENCY
- **File:** ops/dev160_pool.py
- **Finding:** Path+memory args mixed file A sha with memory B rows and emitted path A with canonical hash of memory B.
- **Fix:** test_src_sha recomputed as sha256(canonical_json(test_ref)) when test_624_items supplied; source_battery_path None and kind='in_memory_items' for dev_items; partition records test_624_source_kind; unit test asserts exact consistency.

- **ID:** DEV160-R3-HERMETIC-TESTS
- **File:** tests/test_dev160_pool_and_eval.py
- **Finding:** R2 test used hardcoded machine C:/... pool path; template-ID test could false-pass ValueError on missing file.
- **Fix:** R2 test writes hermetic jsonl ref pool via write_jsonl and points cfg_local.final_test_pool_path to it with 'overlap' message assertion; template-ID test passes explicit test_624_items and asserts 'template_id' in message.

- **ID:** DEV160-R3-TFIDF-LIST-LEN
- **File:** ops/dev160_pool.py
- **Finding:** max_tfidf_cosine used len(query_prompts) after list() exhausted generator.
- **Fix:** Uses qn = len(q_list); unit test passes generator query iterable and asserts 2 per-query values.

- **ID:** DEV160-R4-RUNAWAY-DOMAIN
- **File:** ops/dev160_eval.py
- **Finding:** promotion_gate and gate_decision compared runaway_rate without finite [0,1] domain check (e.g. -0.01 gave rel=1.1 and pass=True).
- **Fix:** Added _valid_rate01 finite non-bool [0,1] validator enforced in BOTH promotion_gate and gate_decision immediately after missing-key checks. Unit tests cover negative, >1, 'bad', nan, inf, bool.

- **ID:** DEV160-R4-BUDGET-AFTER-CONVERT
- **File:** ops/dev160_eval.py
- **Finding:** budget.allow ran before float conversions on paired items/runaway values so malformed ['bad'] or 'bad' runaway charged counter then raised.
- **Fix:** Deltas converted with try/except and finiteness-checked BEFORE budget.allow and runaway domain-checked earlier; malformed calls return pass=False with zero durable increment (24 malformed triggers then valid call passes).

- **ID:** DEV160-R4-TRAIN-ZERO-REFUSED
- **File:** ops/dev160_pool.py
- **Finding:** Existing train source yielding zero usable prompts or empty train_sources produced vacuous train decontamination.
- **Fix:** Each configured train source must yield >=1 non-empty prompt and global train_prompts non-empty else PoolError. Tests cover unsupported dict, non-dict rows, empty prompts and empty list.

- **ID:** DEV160-R4-STR-TEMPLATE-IDS
- **File:** ops/dev160_pool.py
- **Finding:** Raw integer template IDs in direct/config reference sets never intersected stringified dev IDs.
- **Fix:** All train_tids unions use str(x) matching dev item normalization; numeric 123 vs '123' firewall unit test.

- **ID:** DEV160-R4-COMBINED-PROVENANCE
- **File:** ops/dev160_pool.py
- **Finding:** Combined split replaced test_ref without recomputing external test_src_sha/kind.
- **Fix:** Unified post-mode block computes test_kind='combined_partition' for split and test_src_sha from canonical test_ref in both modes.

- **ID:** DEV160-R4-COMBINED-EMPTY-REFUSED
- **File:** ops/dev160_pool.py
- **Finding:** Combined split with 160 source items and omitted test_464 count succeeded with empty remainder test_ref.
- **Fix:** Mandatory if not test_ref PoolError guard placed after final test_ref assignment covering BOTH modes; exact 160-item unit test asserts refusal.

- **ID:** DEV160-R5-PROMPTLESS-HELDOUT
- **File:** ops/dev160_pool.py
- **Finding:** Held-out test_624_path containing '{}' or test_624_items with prompt-less rows passed length-only guard with empty prompt.
- **Fix:** load_items rejects unsupported single JSON object schemas lacking items/pool/data lists (with multi-line JSONL exception); train load wraps PoolError with train context; unified post-mode block requires EVERY test_ref prompt non-blank string else PoolError. Unit test covers '' prompt, missing prompt field and literal '{}' file.

- **ID:** DEV160-R5-UNKNOWN-STRATA-CONSERVATION
- **File:** ops/dev160_pool.py
- **Finding:** Combined split iterated only strata_cfg and silently dropped items in unconfigured strata while still reporting source_total=625.
- **Fix:** Combined mode raises PoolError on any by_stratum key outside configured strata BEFORE selection and verifies src_total == len(selected) + len(test_ref) after partition. Unit test 624 A-H + 1 stratum X item asserts refusal.

- **ID:** DEV160-R5-MCNEMAR-LOGSPACE
- **File:** ops/dev160_eval.py
- **Finding:** _binom_pmf computed math.comb(n,k)*(0.5**n) which underflows 0.5**2000 to 0 and raises OverflowError converting huge comb to float.
- **Fix:** _binom_pmf uses log-space lgamma(n+1)-lgamma(k+1)-lgamma(n-k+1)-n*log(2) and mcnemar_exact precomputes pmfs once. Unit tests mcnemar_exact(1000,1000) -> two_sided~1, greater~0.5 and (1200,800) extreme tail non-zero.

- **ID:** DEV160-R5-METRIC-DOMAIN-ALL
- **File:** ops/dev160_eval.py
- **Finding:** pass1/veto_failure out of [0,1], p95_tokens invalid, calibration rates 2.0, paired scores 2.0, avg4_pass1='bad' and select_prompt score 2.0 passed or raised.
- **Fix:** _valid_rate01 enforced on gate_decision pass1/veto_failure, calibration_check all rates (+ non-empty legacy), promotion_gate ALL paired elements BEFORE budget.allow and scalar avg4_pass1; _valid_nonneg on p95_tokens; select_prompt filters candidates via _valid_rate01 and _valid_nonneg. Regression tests for every trigger incl. budget non-consumption.

- **ID:** DEV160-R5-WHITESPACE-TRAIN
- **File:** ops/dev160_pool.py
- **Finding:** Train prompt '   ' is truthy so non-vacuous train guard passed though normalized shingles are empty.
- **Fix:** Train usable prompt checks require r['prompt'].strip() for both per-source check and accumulated train_prompts; unit test whitespace-only train file asserts PoolError with train context.

- **ID:** DEV160-R5-PROVENANCE-TEST-ASSERT
- **File:** tests/test_dev160_pool_and_eval.py
- **Finding:** Combined provenance test compared emitted sha to unrelated first dev prompt hash so stale external ext hash would not fail it.
- **Fix:** Test now computes exact canonical stale external hash sha256(canonical_json([_normalize_ref(r, t-i) for ext])) and asserts emitted test_624_sha256 != stale_ext_sha plus remainder length 40.

- **ID:** DEV160-R6-EMPTY-GATE-DECISION-N
- **File:** ops/dev160_eval.py
- **Finding:** gate_decision(compute_metrics([], cfg), base, cfg) passed on all-zero candidate metrics with n=0.
- **Fix:** gate_decision rejects any side carrying an 'n' key that is not a positive non-bool int (n>=1) before comparisons. Unit test uses compute_metrics([]) trigger.

- **ID:** DEV160-R6-SCORE-PRECOERCE-RAW
- **File:** ops/dev160_eval.py
- **Finding:** _score_of float() coerced bool True and string '0.9' before validators, laundering them into valid scores.
- **Fix:** _score_of validates RAW values with _valid_rate01/_valid_nonneg before float() and raises on bool/non-dict non-numeric entries; select_prompt try/except skips invalid entries. Tests cover True, False, dict bool fields and '0.9' string.

- **ID:** DEV160-R6-CALIBRATION-DEV-KEYS
- **File:** ops/dev160_eval.py
- **Finding:** calibration_check defaulted missing dev/stratum entries to 0.0 so {} dev vs all-zero legacy passed.
- **Fix:** calibration_check requires non-empty dev AND legacy mappings with identical key sets and all _valid_rate01 values before computing deltas; miscalibration_report non-empty on refusal. Tests cover {} dev with zero legacy and partial dev strata.

- **ID:** DEV160-R6-LOADER-NONDICT-FAILCLOSED
- **File:** ops/dev160_pool.py
- **Finding:** load_items silently `continue`d past non-dict rows mixed with dict rows, truncating decontamination reference.
- **Fix:** load_items raises PoolError on non-dict row at index i instead of skipping; train wrapper adds train context. Test feeds [valid_dict, 42] jsonl to load_items and build_pool test_624_path.

- **ID:** DEV160-R6-PAIRED-MCNEMAR-LEN
- **File:** ops/dev160_eval.py
- **Finding:** paired_mcnemar zip-truncated unequal lists and exhausted one-shot generators across two sum() passes.
- **Fix:** Materializes c_l/b_l once, raises ValueError on unequal lengths, and computes b/c in one pass. Tests unequal lengths raise and generator inputs give exact (b,c).

- **ID:** DEV160-R6-ABS2PCT-COUNT-DOMAIN
- **File:** ops/dev160_eval.py
- **Finding:** absolute_2pct_on_624(-1, 624) returned True for negative failure count.
- **Fix:** Requires n non-bool int == 624 and fail_or_runaway_count non-bool finite in [0, 12]. Tests -1, True and 12.

- **ID:** DEV160-R6-RESAMPLE-BEFORE-CHARGE
- **File:** ops/dev160_eval.py
- **Finding:** n_resamples=0 or permutation_n=-1 crashed after budget.allow durably incremented the counter.
- **Fix:** promotion_gate validates effective n_resamples and permutation_n (non-bool integer >=1) BEFORE compute/charge, and moves budget.allow AFTER bootstrap and permutation computations finish; paired_bootstrap_ci and paired_permutation_pvalue also validate positive integer counts directly. Tests fire 12x each malformed case then verify valid call not budget-blocked.

- **ID:** DEV160-R6-BUDGET-NEG-COUNTER
- **File:** ops/dev160_eval.py
- **Finding:** Negative stored counter (-100) bypassed cap allowing 112 successes; non-dict counter JSON unvalidated.
- **Fix:** ComparisonBudget._check_data validates top-level dict and every value non-bool int >=0 on every _load (called fresh inside OS lock in allow); corrupt files raise ValueError fail-closed. Tests write -100 and list JSON and assert repeated allow raises without granting.

- **ID:** DEV160-R7-BUDGET-LAST-CONFIG-PREPARSE
- **File:** ops/dev160_eval.py
- **Finding:** budget.allow ran before float() conversions of avg4_delta_pp/permutation_alpha/runaway_rel_reduction/dev_runaway_max_rate/bootstrap_ci_lower_gt so 'bad' config raised after charging.
- **Fix:** All six promotion thresholds and seed pre-parsed via float() and finiteness-checked in a try/except returning pass=False before branch/charge; budget.allow moved to the ABSOLUTE last statement after result dict `out` is fully constructed (for paired branch only). Tests fire 12x per 6 bad keys then verify valid call passes budget.

- **ID:** DEV160-R7-ZERO-ITEM-ID
- **File:** ops/dev160_pool.py
- **Finding:** item_id used item.get('id') or ... turning numeric id=0 into '' and fallback dev-0/t-0 so ID overlap was missed.
- **Fix:** item_id iterates ('id','item_id') checking key presence and `is not None` and non-empty str — returns '0' (truthy string) for numeric 0 so all callers' `or fallback` keep '0' and overlap checks intersect. In-memory and file-backed tests assert overlap refusal.

- **ID:** DEV160-R7-RESAMPLE-NAN-INF-TOTAL
- **File:** ops/dev160_eval.py
- **Finding:** int(rv) inside resample guard raised ValueError/OverflowError on NaN/Inf instead of returning False / raising clean ValueError.
- **Fix:** Added _valid_pos_int total predicate wrapping float(v) in try/except (OverflowError, ValueError, TypeError) plus math.isfinite and is_integer checks; used in promotion_gate (returns pass=False) and both paired_bootstrap_ci and paired_permutation_pvalue (raise ValueError). Tests cover nan/inf/-inf.

- **ID:** DEV160-R7-PERM-EMPTY-COUNT-VALIDATE
- **File:** ops/dev160_eval.py
- **Finding:** paired_permutation_pvalue returned 1.0 on empty deltas before validating n_permutations.
- **Fix:** Moved n_permutations validation above `if not n: return 1.0` so invalid counts always raise ValueError on empty or non-empty inputs; valid counts still return 1.0 on empty.

- **ID:** DEV160-R7-ABS2PCT-HUGE-INT
- **File:** ops/dev160_eval.py
- **Finding:** float(10**1000) in absolute_2pct_on_624 raised OverflowError.
- **Fix:** Replaced float() conversions with direct numeric chained comparison `0 <= fail_or_runaway_count <= 12` (exact on arbitrary ints, False on NaN/Inf without raising). Test asserts 10**1000 and nan return False.

- **ID:** DEV160-R8-ALPHA-OPEN-INTERVAL
- **File:** ops/dev160_eval.py
- **Finding:** mcnemar_alpha=2.0 or permutation_alpha=2.0 passed finiteness-only checks making p<alpha trivially true; ci_alpha=2.0 inverted bootstrap CI bounds and empty deltas skipped alpha validation.
- **Fix:** _parse_alpha01 enforces strict (0,1) domain on non-bool numeric values (rejecting NaN/Inf/bool/str); paired_bootstrap_ci parses/validates ci_alpha BEFORE empty early return and index math; promotion_gate validates mcnemar_alpha, permutation_alpha and bootstrap.ci_alpha inside pre-branch try block returning pass=False without charging budget. Tests cover all triggers and 12x budget non-consumption.

- **ID:** DEV160-R8-PERM-ALT-BEFORE-EMPTY
- **File:** ops/dev160_eval.py
- **Finding:** paired_permutation_pvalue returned 1.0 on empty deltas before validating alternative enum (typo 'greather' accepted on empty only).
- **Fix:** Moved alternative normalization and membership check above `if not n: return 1.0` (alongside count validation). Tests assert ValueError for typo on empty and non-empty, and 1.0 for valid alternative on empty.

- **ID:** DEV160-R8-DOCSTRING-LGAMMA
- **File:** ops/dev160_eval.py
- **Finding:** Module docstring still said 'math.comb exact binomial McNemar' after switching _binom_pmf to log-space lgamma.
- **Fix:** Updated module docstring to 'log-space lgamma exact binomial McNemar, no scipy' matching implementation. Unit test asserts docstring names lgamma and not math.comb.

- **ID:** DEV160-R9-DELTAS-FINITE-HELPERS
- **File:** ops/dev160_eval.py
- **Finding:** Direct paired_permutation_pvalue/paired_bootstrap_ci float()-converted deltas without isfinite check: NaN deltas gave false p~1/10001 and NaN CIs.
- **Fix:** Both helpers wrap float() conversion in try/except and require all(math.isfinite(v) for v in vals) else raise ValueError before computing means/tails. Tests cover nan/inf/-inf/'bad' on both.

- **ID:** DEV160-R9-SCORE-NO-KEY-NO-ZERO
- **File:** ops/dev160_eval.py
- **Finding:** _score_of defaulted dict with no avg4/pass1/avg4_pass1 to 0.0, fabricating a 0-score runner-up and passing the >=2-candidate margin guard.
- **Fix:** _score_of scans ('avg4','pass1','avg4_pass1') for first present non-None key and raises ValueError if none exists so select_prompt skips it; single genuine candidate then hits the <2 fallback to empty. Tests use exact review trigger {avg4:0.60} vs {} and {p95_tokens:100}.

- **ID:** DEV160-R9-BUDGET-PATH-ROOT-ANCHOR
- **File:** ops/dev160_eval.py
- **Finding:** Relative comparison_counter_path 'artifacts/dev160_selection_comparisons.json' resolved against process CWD, creating independent 12-call counter files from different directories.
- **Fix:** ComparisonBudget resolves any relative configured/override path against module ROOT (and calls .resolve()) before _load/lock/write, so one logical counter maps to one absolute file regardless of CWD; explicit absolute paths unchanged. Test constructs budgets from a foreign temp CWD and verifies identical .path.

- **ID:** DEV160-R10-PROMO-THRESHOLD-DOMAINS
- **File:** ops/dev160_eval.py
- **Finding:** Negative avg4_delta_pp/bootstrap_ci_lower_gt (-30) and runaway_rel_reduction=-1 / dev_runaway_max_rate=2.0 allowed candidate regressions to pass promotion_gate.
- **Fix:** In pre-branch promotion_gate try block enforce avg4_delta_pp>=0, bootstrap_ci_lower_gt>=0, runaway_rel_reduction in (0,1], dev_runaway_max_rate in [0,1] via _valid_rate01; invalid values return pass=False with zero budget charge. Unit tests reproduce both exact reviewer false-pass routes plus 12x budget non-consumption.

- **ID:** DEV160-R10-TOKEN-BEARING-REFS
- **File:** ops/dev160_pool.py
- **Finding:** Prompt '!!!' passed .strip() non-empty guards while tokens('!!!')=[] produced empty shingles and TF-IDF vectors in train and held-out references.
- **Fix:** Train per-source and accumulated prompt checks require `tokens(prompt)` non-empty, and unified held-out guard requires `tokens(t['prompt'])` non-empty (also subsumes whitespace check). Unit test asserts PoolError for sole '!!!' train row and '!!!' held-out row.

- **ID:** DEV160-R10-LOCK-TIMEOUT-DOMAIN
- **File:** ops/dev160_eval.py
- **Finding:** NaN comparison_lock_timeout_s made `time.monotonic() >= deadline` permanently False so OS lock retry loops never timed out while holding _THREAD_LOCK.
- **Fix:** ComparisonBudget.__init__ parses lock_timeout_s/lock_poll_s in try/except and requires finite lock_timeout_s >= 0 and finite lock_poll_s > 0, raising ValueError before any lock acquisition. Unit tests cover nan/inf/negative/bad timeout and nan/inf/zero/negative poll.

- **ID:** DEV160-R11-PERM-ABS-SLACK
- **File:** ops/dev160_eval.py
- **Finding:** paired_permutation_pvalue used fixed 1e-12 absolute slack so tiny obs (e.g. 1e-13) counted opposite-sign draws and returned 1.0 instead of 0.5.
- **Fix:** Removed fixed 1e-12 slack in all three permutation tail comparisons (exact abs(m)>=abs(obs), m>=obs, m<=obs matching docstring). Regression test covers all 3 reviewer triggers asserting 0.5.

- **ID:** DEV160-TA-REAL-FIREWALL-COVERAGE
- **File:** tests/test_dev160_pool_and_eval.py
- **Finding:** test_template_id_and_skeleton_and_tfidf_firewalls never called build_pool for skeleton/TF-IDF refusals (cfg2 dead variable, helper checks only) so both build_pool refusal branches could be deleted undetected.
- **Fix:** Rewrote test to run build_pool with 160 distinct-skeleton dev rows asserting PoolError messages contain 'skeleton' (planted shared skeleton with held-out ref), 'TF-IDF' (low tfidf_max_cosine near-duplicate body with no skeleton collision), and 'template firewall' (hermetic .py template source file refusal branch).

- **ID:** DEV160-TA-VACUOUS-ASSERTS
- **File:** tests/test_dev160_pool_and_eval.py
- **Finding:** Tautologies assertIsInstance(pass,bool), p_zero>0.2 (identically 1.0), lo<=hi on sorted means and 0<r<=1 did not verify claimed properties; False coercion passed via ranking order anyway.
- **Fix:** Replaced with mcnemar is None + pass True on fractional pass list, two-sided identity plus one-sided null 0.2<p<0.8, positive CI width hi_pp-lo_pp>0, directional r_greater<r_less, direct _score_of ValueError on bool/str/dict-bool/missing-key inputs and _binom_pmf(2000,1000) numerical range check.

- **ID:** DEV160-TA-BUDGET-EXHAUST-AND-STATE
- **File:** tests/test_dev160_pool_and_eval.py
- **Finding:** R7 budget test only made 6 malformed calls (<12 cap) so 6 wrongful charges would still pass; shared _MEM_COUNTER tag never cleaned; R9 relative budget test wrote into tracked repo artifacts/ and never asserted shared counter value; R4 provenance lacked positive sha equality.
- **Fix:** Expanded R7 malformed calls to 12x6=72 (>12 cap); addCleanup pops _MEM_COUNTER test tag; rewrote R9 relative-path test to monkeypatch eval_mod.ROOT to a temp dir (zero repo-tree writes) and asserts shared on-disk JSON counter == 2 after two allows from different CWDs; added R4 positive sha equality across identical deterministic splits with/without external test_624_items; added message assert on empty test path.

- **ID:** DEV160-R12-TRAIN-ID-RETAINED
- **File:** ops/dev160_pool.py
- **Finding:** build_pool dropped row['id'] from train rows and rebuilt ref_items with synthetic train-i IDs so train/dev shared ID with different prompt bypassed ID decontamination despite policy claiming ID disjointness.
- **Fix:** Accumulate train_ref_rows preserving original load_items id and build ref_items directly from them (fallback train-i only if empty id). Regression test plants dev and train sharing id 'shared-1' with disjoint token-bearing prompts and asserts PoolError 'decontamination failed'.

- **ID:** DEV160-R12-BOOL-THRESHOLD-LAUNDER
- **File:** ops/dev160_eval.py
- **Finding:** float(pr.get(...)) converted raw bool True->1.0 / False->0.0 before domain checks so dev_runaway_max_rate=True allowed 50% candidate runaway to pass promotion_gate (RED verified True on prior bytes).
- **Fix:** Build raw_thr mapping first and raise ValueError inside pre-branch try/except if any(isinstance(v, bool)) before float() conversion; returns pass=False with zero budget charge. Tests cover exact reviewer trigger plus True/False on all 6 keys 12x each (>12 cap) and subsequent valid call pass.

- **ID:** DEV160-R12-LOCK-DEADLINE-CAP
- **File:** ops/dev160_eval.py
- **Finding:** Lock retry loops slept full lock_poll_s (e.g. 60s for timeout 0.01s) and attempted lock acquisition at loop top without checking expired deadline, allowing post-deadline acquisition and stalling _THREAD_LOCK.
- **Fix:** _acquire_os_lock unified across Windows/POSIX: tracks `first` attempt (so timeout=0 allows one immediate nonblocking try), checks `if not first and time.monotonic() >= deadline: raise TimeoutError` BEFORE each acquisition, and sleeps `min(self.lock_poll_s, remaining)` on OSError. Tests fake msvcrt and fcntl contention on BOTH branches with poll=5.0, timeout=0.03 asserting <1s elapsed and exactly 1 lock attempt.

- **ID:** DEV160-R13-TRAIN-ALL-IDS-DECON
- **File:** ops/dev160_pool.py
- **Finding:** Prompt-unusable train rows were omitted from train ID references so dev sharing an ID with a prompt-less train row (alongside another valid train row) bypassed ID decontamination.
- **Fix:** Collect train_all_ids from EVERY loaded train row regardless of prompt usability and refuse build_pool with PoolError 'train/dev ID decontamination failed' when selected dev IDs intersect it (placed before shingle/TF-IDF/skeleton checks, keeping prompt-based vectors clean). Regression test reproduces exact mixed train file trigger.

- **ID:** DEV160-R13-CONTAINER-TYPE-GUARDS
- **File:** ops/dev160_pool.py
- **Finding:** test_624_items dict/str became keys/chars via list(); extra_ref_items dict/str similarly consumed; dev_items non-dict rows str()-ified; _normalize_ref(None) raised AttributeError; max_tfidf_cosine('abc') split chars.
- **Fix:** Added _item_sequence guard rejecting None/str/bytes/dict containers for test_624_items, dev_items, extra_ref_items and both max_tfidf_cosine prompt arguments (generators/lists still accepted). dev_items non-dict rows and _normalize_ref non-dict/non-str rows raise PoolError. Tests cover dict, string, [None], [42] triggers and assert ValueError (never AttributeError).

- **ID:** DEV160-R13-DECISION-THRESHOLD-DOMAINS
- **File:** ops/dev160_eval.py
- **Finding:** Negative selection_margin_pp (-1) selected tied non-empty prompt; infinite gate tolerances or calibration tolerances certified strictly worse/miscalibrated candidates; bool tolerances coerced.
- **Fix:** Raw-value _valid_nonneg checks BEFORE float() on selection_margin_pp (invalid -> conservative 'empty' prompt fallback), all four gate tolerances (invalid -> pass=False) and calibration tolerances (+ dict type guards) -> non-empty miscalibration_report and pass=False. Tests cover negative/inf/nan/bool margins and exact inf-tolerance gate/calibration triggers.

- **ID:** DEV160-R14-ZERO-QUOTA-POOL
- **File:** ops/dev160_pool.py
- **Finding:** Zero strata quotas + empty partition_counts yielded selected=[] and expected_dev=0 passing the size check and returning an empty dev pool manifest.
- **Fix:** Added common postcondition `if expected_dev <= 0 or not selected: raise PoolError` before size-equality check covering both separate-dev and combined-split modes. Unit tests assert refusal for zero quotas in both modes.

- **ID:** DEV160-R14-ANON-ROW-IDS
- **File:** ops/dev160_pool.py
- **Finding:** load_items fallback `row-{i}` was reused independently in each anonymous file so anonymous dev/train/test files collided on synthetic row-i identities causing false ID refusals.
- **Fix:** Fallback ID for ID-less rows in load_items is now self-identifying and file-path-scoped `__anon__:{resolved_path}#row-{i}` while explicit source item_id values stay verbatim; genuine explicit ID overlaps still refuse. Unit test verifies two anonymous JSONL dev/ref/train sets with same indices succeed and explicit shared ID still refuses.

- **ID:** DEV160-R14-FRACTIONAL-FAIL-COUNT
- **File:** ops/dev160_eval.py
- **Finding:** absolute_2pct_on_624 accepted fractional failure counts like 1.5 or 0.5 returning True.
- **Fix:** Tightened count check to `isinstance(fail_or_runaway_count, int) and not isinstance(..., bool)` plus existing 0..12 and n==624 bounds (also rejects 12.0 float and NaN without float conversion). Unit test covers 1.5, 0.5, 12.5, 12.0, bool and integer 12/13.

- **ID:** DEV160-R15-PAIRED-MCNEMAR-BINARY-ONLY
- **File:** ops/dev160_eval.py
- **Finding:** paired_mcnemar counted truthiness so [0.25]*20 vs [0.0]*20 fabricated b=20 binary wins (p=0.5**20); _is_binary_seq accepted bool True/False.
- **Fix:** Require _is_binary_seq(c_l) and _is_binary_seq(b_l) in paired_mcnemar (raises ValueError on fractional/string/bool/>1) and tightened _is_binary_seq to exclude bool; count with == 1/== 0. Unit tests cover 0.25, strings, booleans, 2 and confirm valid binary passes.

- **ID:** DEV160-R15-TID-NO-CHAR-SPLIT
- **File:** ops/dev160_pool.py
- **Finding:** train_template_ids/taskgen_template_ids/config forbidden_template_ids expanded via {str(x) for x in val}: scalar string 'fam-train' became {'f','a','m'...} chars bypassing firewall.
- **Fix:** Added _tid_coll guard raising PoolError on str/bytes/bytearray/dict containers while preserving list/iterable str() normalization; None -> empty set. Unit tests cover direct args and config string 'fam-train' matching dev template_id.

- **ID:** DEV160-R15-QUOTA-RAW-DOMAIN
- **File:** ops/dev160_pool.py
- **Finding:** quota=int(strata_cfg[s]) allowed A=-1 negative slicing pool_s[:-1]=24 items compensating B=16 so len(selected)==160 while stratum A quota=-1 (and float/bool quotas coerced).
- **Fix:** Validate every strata_cfg quota is raw non-bool int >=0 before selection loop (quota = strata_cfg[s] with no int() coercion) and partition_counts dev_160/test_464 raw non-bool ints. Unit test reproduces exact compensated A=-1,B=16 trigger plus 20.5, True, '20'.

- **ID:** DEV160-R15-SOURCE-SINGLE-READ-HASH
- **File:** ops/dev160_pool.py
- **Finding:** load_source_file called load_items(p) (read 1) then file_sha256(p) (read 2) so atomic replacement between reads emitted A's rows with B's hash.
- **Fix:** load_source_file reads p.read_bytes() ONCE into raw_bytes, parses items via shared _parse_items_text(raw_bytes.decode('utf-8'), str(p)) from same buffer and computes hashlib.sha256(raw_bytes) on that exact buffer. Unit test with UTF-8 multibyte + CRLF bytes verifies hash equals sha256(raw_bytes)==file_sha256.

- **ID:** DEV160-R16-PROMPT-STR-LAUNDER
- **File:** ops/dev160_pool.py
- **Finding:** item_prompt coerced truthy non-string prompt via str() so list ['alpha','beta'] became token-bearing text and passed non-vacuity checks.
- **Fix:** item_prompt raises PoolError on non-dict item or non-string non-None prompt value (no str() laundering); messages content parts also filter only string text values. Unit test covers list/int/bool/dict prompts through train files, dev_items and test_624_items.

- **ID:** DEV160-R17-NONFINITE-SIM-THRESHOLDS
- **File:** ops/dev160_pool.py
- **Finding:** shingle_jaccard_threshold or tfidf_max_cosine 'nan'/'inf' strings or NaN/inf floats passed float() making j>=NaN or max_cos>=inf always False and disabling decontamination/TF-IDF firewalls.
- **Fix:** _finite_threshold requires raw non-bool int/float with math.isfinite; build_pool validates both config thresholds AND positive integer shingle_ngram_tokens BEFORE check_decontamination, and check_decontamination independently validates its threshold argument. Unit tests cover 'nan','inf',nan,inf,-inf,True on both config keys and direct check_decontamination.

- **ID:** DEV160-R17-UNICODE-MULTILINGUAL-FEATURES
- **File:** ops/dev160_pool.py
- **Finding:** tokens() used ASCII-only [a-z0-9]+ and skeleton used [^a-z]+ so 'x '+CJK and 'y '+CJK became single-token 'x'/'y' items passing token guards with 0 Jaccard/0 TF-IDF/disjoint skeletons for a shared large CJK body.
- **Fix:** tokens() now matches Unicode word runs the Unicode-alphanumeric regex class (word characters excluding underscore) for all scripts PLUS overlapping character bigrams inside CJK runs (ideographs/kana/hangul) so CJK bodies produce shared vocabulary and 16-shingles overlap; skeleton retains Unicode letters the Unicode alphanumeric non-digit regex class instead of ASCII-only. Pure-ASCII token and skeleton output unchanged (verified inline on samples); existing all-English tests/selftests unchanged. Unit test runs exact 'x '+C vs 'y '+C trigger with differing prompt & skeleton hashes and asserts ValueError containing decontamination or TF-IDF, plus CJK-only prompt token-bearing.

- **ID:** DEV160-R18-NONBMP-CJK-BIGRAMS
- **File:** ops/dev160_pool.py
- **Finding:** CJK bigram regex ranges omitted supplementary CJK blocks (e.g. Ext-B U+20000) so a 100-char U+20000 run collapsed to one the Unicode-alphanumeric character class token with Jaccard 0 and TF-IDF ~0.336 for 'x '+C vs 'y '+C.
- **Fix:** Extended CJK run range to include codepoints U+20000 through U+2FA1F (Ext B-F and compatibility supplement) so supplementary CJK also emits overlapping character bigrams. Unit test exact chr(0x20000) repeated 100 times trigger asserts >50 tokens, TF-IDF cosine >0.75 and build_pool refusal.

- **ID:** DEV160-R18-PASSED-IS-TRUE
- **File:** ops/dev160_eval.py
- **Finding:** pass_at_1 and avg_at_k counted truthy r.get('passed') so string 'false' or int 1 counted as a pass, inflating pass1 and avg@k.
- **Fix:** Changed predicates to `r.get('passed') is True` (and x.get for avg_at_k) so ONLY boolean True counts as a pass. Unit tests verify 'false' and 1 give pass1 0.0 while True gives 1.0.

- **ID:** DEV160-R18-REPO-RELATIVE-CFG-PATHS
- **File:** config/dev160.json
- **Finding:** Shipped config dev160.json embedded machine-specific C:/Users/... and E:/sec-training/... absolute paths so default build_pool is non-functional on clean checkouts on other hosts/OSes.
- **Fix:** Set config source_battery_path/final_test_pool_path to repo-relative '../sec-battery/pools/test/items.json' and train_prompt_sources to existing '../sec-battery/pools/dev/items.json' (ROOT-resolved via new _resolve_cfg_path with env expansion at all three config-default consumption sites; explicit arg paths unchanged). Unit tests assert non-absolute config strings, existing resolved files and CWD-independence after chdir.

- **ID:** DEV160-R18-UNIFIED-ANSWER-EMPTY
- **File:** ops/dev160_eval.py
- **Finding:** is_runaway tested `ans is None or not str(ans).strip()` while track_metrics tested `not str(r.get('answer') or '').strip()` -> answer=0/[]/{} classified inconsistently (0.0 vs 1.0 runaway).
- **Fix:** Added single shared predicate _answer_is_empty(ans) (true for non-str or blank str) used by is_runaway, track_metrics empty_final_rate and track_metrics runaway_rate so compute_metrics and all tracks agree on every input. Unit tests verify identical runaway/empty rates on 0, [], {}, None, False, blank strings and non-empty on '0'.

- **ID:** DEV160-R19-SIM-THRESHOLD-INTERVAL
- **File:** ops/dev160_pool.py
- **Finding:** _finite_threshold accepted finite 1.1 (>1) so j>=1.1 and max_cos>=1.1 could never fire; tests themselves used 1.1 to disable shingle checks.
- **Fix:** Enforced closed interval [0.0, 1.0] in _finite_threshold (used by both build_pool and direct check_decontamination); updated isolation tests to use domain-max 1.0 (non-identical prompts have Jaccard/cosine <1.0) instead of 1.1. Tests cover 1.1/1.5/-0.1/'1.1' refused and 1.0 accepted.

- **ID:** DEV160-R19-GENERAL-RUN-BIGRAM-NOSHORT-TUPLE
- **File:** ops/dev160_pool.py
- **Finding:** tokens bigram-split only explicit CJK ranges so U+F900, Thai or long unbroken ASCII runs collapsed to one token; token_shingles len<n emitted one whole-sequence tuple giving Jaccard 0 for 'x '+body vs 'y '+body.
- **Fix:** tokens() now splits ANY run of >12 chars (any script or long ASCII run) plus all CJK/compat ranges into overlapping char bigrams; token_shingles for len<n emits unigrams+bigrams instead of one whole-sequence tuple. Tests cover U+F900, Thai U+0E01 and long ASCII 'z' bodies (tokens>50, TF-IDF>0.8, build_pool refusal) and short shingle non-empty overlap.

- **ID:** DEV160-R19-VETO-IS-TRUE
- **File:** ops/dev160_eval.py
- **Finding:** compute_metrics veto_failure counted truthy r.get('veto') so string 'false' or 1 counted as a veto, distorting gate_decision veto comparisons.
- **Fix:** Changed to r.get('veto') is True (strict boolean True, matching passed is True). Unit test covers True plus 'false','true',1,[1],dict and False.

- **ID:** DEV160-R19-MANIFEST-MD-JSON-EXACT-PARITY
- **File:** docs/REMEDIATION_MANIFEST.md
- **Finding:** Manual MD append for DEV160-R16 row used shortened Finding/Fix text differing from JSON fields (and risked same for R17/R18 rows).
- **Fix:** Regenerated the entire DEV160-* section of REMEDIATION_MANIFEST.md programmatically from remediation_manifest.json so every DEV160 row's - **Finding:** and - **Fix:** lines equal JSON finding/fix strings verbatim; added parity test asserting exact substring presence for all DEV160 rows.

- **ID:** DEV160-R20-NO-AUTO-BOILERPLATE-DELETION
- **File:** ops/dev160_pool.py
- **Finding:** max_tfidf_cosine auto-detected shared leading blocks and stripped them before scoring: a shared 15-word header plus unique 16th word left 1 residual token each giving TF-IDF cosine 0 while exact 16-token shingle tuple Jaccard was also 0.
- **Fix:** Removed auto-detection/stripping loop from max_tfidf_cosine: TF-IDF scores FULL prompts unless caller explicitly supplies boilerplate_prefixes (explicit prefix behavior and test_boilerplate explicit strip preserved; default test now asserts shared headers score >0.75 not stripped). Also token_shingles boundary changed len<n to len<=n so exactly-n-token sequences emit unigrams+bigrams instead of one whole-sequence tuple. Exact reviewer 15-word+unique-16th header test with shipped 0.6/0.75 thresholds asserts build_pool refusal and cos>0.85.

- **ID:** DEV160-R20-TWOWAY-MANIFEST-PARITY-TEST
- **File:** tests/test_dev160_pool_and_eval.py
- **Finding:** R19 parity test guarded assertions behind `if rid ... and rid in bmap` and built dict comprehension collapsing duplicate MD IDs -> missing/extra/orphan/duplicate MD blocks not caught.
- **Fix:** Rewrote test to assert no duplicate MD IDs and no duplicate JSON IDs, exact two-way set equality AND equal list lengths between MD and JSON DEV160 ID sets, bmap key set equality, and unconditional `self.assertIn(rid, bmap)` before verbatim Finding/Fix checks.

- **ID:** DEV160-R21-CHAR4-NO-CLIFF-IDEMPOTENT-LEX
- **File:** ops/dev160_pool.py
- **Finding:** Branching tokens() switching between atomic words and char bigrams at length 12 caused 12-char 'abcdefghijkl' vs 13-char 'abcdefghijklz' to share zero run-derived terms (Jaccard 0.037, cosine ~0.117); non-idempotent mixed bigram tokens also broke lexical round-trip.
- **Fix:** tokens() is clean join-idempotent lexical tokens (ASCII words whole; non-ASCII runs single chars); token_shingles and _tfidf_vectors add tagged character 4-gram features ('~c4~' prefix in disjoint namespace) computed directly from normalized text, so scoring is edit-sensitive across all scripts with no length branch in tokens and no lexical round-trip corruption. Reviewer 12/13-char trigger now J=0.80 (>0.6) and cos=0.80 (>0.75); pool selftest 17/17 and boilerplate cosine tests pass.

- **ID:** DEV160-R21-TEST-CONTRACT-THRESHOLDS
- **File:** tests/test_dev160_pool_and_eval.py
- **Finding:** Two prior tests coupled to tokenizer internals rather than contract: asserted len(tokens('x '+z*100))>50 (internal representation) and direct header cosine >0.85 (arbitrary above shipped 0.75 cap).
- **Fix:** Aligned tests to exact decontamination contracts: long-run test asserts non-empty tokens plus cos>0.8 and build_pool refusal; shared-header test asserts direct cosine > shipped tfidf_max_cosine cap (0.75). No production behavior weakened.

- **ID:** DEV160-R22-NFC-CANONICAL-NORMALIZE
- **File:** ops/dev160_pool.py
- **Finding:** Prompt normalization/tokens/char-ngrams/skeleton/template matching lowercased and whitespace-stripped without Unicode canonical NFC normalization, so canonically equivalent strings U+F900 and U+8C48 produced different hashes and disjoint features.
- **Fix:** Applied unicodedata.normalize('NFC', ...) consistently inside normalize_prompt (hence prompt_sha256), tokens, skeleton and _char_ngrams (via normalize_prompt) and NFC-normalized template literal at comparison in check_template_firewall. Pure-ASCII text unchanged (NFC identity on ASCII). Added reviewer exact U+F900/U+8C48 regression test covering hash, skeleton, tokens, Jaccard, TF-IDF, template firewall and full build_pool refusal.

- **ID:** DEV160-R23-HERMETIC-RELPATH-TEST
- **File:** tests/test_dev160_pool_and_eval.py
- **Finding:** test_r18_default_config_paths_repo_relative_and_root_resolved asserted is_file() on real sibling ../sec-battery paths, failing environmental false-failure on clean checkouts without sibling checkout.
- **Fix:** Rewrote test hermetically: checks config strings are non-absolute and then patches pool_mod.ROOT to a temporary fake sec-training repo with a temporary sibling ../sec-battery tree created by the test itself (paths verified confined under tmp_root), asserting resolution and CWD independence without touching real external repositories. (Prior R22 NFC production change unchanged.)

- **ID:** DEV160-R24-COMBINED-EXTERNAL-REF-CHECKED
- **File:** ops/dev160_pool.py
- **Finding:** In combined split mode, external test_624_items / test_624_path loaded earlier into test_ref were overwritten by remainder_items before overlap checks, silently discarding external held-out references.
- **Fix:** Preserve external_extra_refs before remainder overwrite and build deduplicated check_ref_list = partition remainder refs union external refs used for ID overlap, prompt SHA overlap AND shingle/TF-IDF ref_items decontamination, while partition summary fields (test_ref, test_624_sha256, test_464_ids) continue to describe the partition remainder. Unit test deterministically selects all 160 source rows and asserts both external ID-only overlap and prompt-only overlap refuse.

- **ID:** DEV160-R26-SCALAR-ID-GUARD
- **File:** ops/dev160_pool.py
- **Finding:** item_id and template_id str() coerced dict/list container IDs so equal mappings with different key insertion order produced non-matching strings, bypassing ID and template firewalls.
- **Fix:** Added _scalar_id_str rejecting dict/list/set/tuple/bytes containers with PoolError, used by item_id, all three row template_id assignments and _tid_coll inner elements. Unit tests cover dict id, dict template_id on dev row and dict in train_template_ids.

- **ID:** DEV160-R26-CHECKED-COUNTS-AND-R24-TEST-REAL-REACH
- **File:** ops/dev160_pool.py
- **Finding:** test_624_checked/test_partition_checked reported len(remainder test_ref) while decon checked larger check_ref_list; R24 test source had 160 rows (empty remainder) so it passed on generic empty-reference guard containing word 'overlap'.
- **Fix:** Both checked count fields now report len(check_ref_list) while test_464/test_464_ids describe partition remainder. R24 test rewritten with 200 source rows and quotas summing to 160 with A=25 (guarantees A rows selected AND remainder=40 non-empty), asserts exact branch messages 'dev IDs overlap' and 'prompt SHA-256 overlaps', and verifies disjoint 5 external refs yield test_464=40 and test_624_checked=45. Parity test uses b.rstrip() followed by splitlines() for newline-ending robustness.

- **ID:** DEV160-R28-EXTERNAL-AND-EXTRA-REF-PROMPT-GUARDS
- **File:** ops/dev160_pool.py
- **Finding:** Combined external_extra_refs and caller extra_ref_items were added to checked/decontamination reference lists without the non-blank token prompt guard applied to primary test_ref rows, so blank prompts inflated checked counts and added empty similarity features.
- **Fix:** Validate external_extra_refs before building check_ref_list and validate each normalized extra_ref_items row before appending to ref_items; raise PoolError on blank or non-string prompts. Regression test covers both blank external and blank extra references.

- **ID:** DEV160-R28-PROMOTION-NESTED-MAPPING-GUARD
- **File:** ops/dev160_eval.py
- **Finding:** promotion_gate dereferenced cfg promotion and bootstrap nested values with .get without verifying they are mappings, so promotion=None/list/True or bootstrap=True/list raised uncaught AttributeError instead of controlled fail-closed dict.
- **Fix:** Validate cfg and nested promotion/bootstrap types at function entry, returning {'pass': False, 'reasons': [...]} on non-mapping values; bind validated local pr and bs mappings and route every sibling bootstrap lookup through bs. Tests cover None, list, bool and string malformed values.

- **ID:** DEV160-R28-SHORT-SHINGLE-BIGRAM-CONTRACT
- **File:** ops/dev160_pool.py
- **Finding:** For token sequences of length <= n, token_shingles emitted only 1-token unigram tuples while manifest documentation stated unigrams+bigrams.
- **Fix:** Emit adjacent 2-token bigram tuples alongside unigrams in the short-sequence branch (single-token prompts still emit their unigram plus character 4-grams). Test asserts ('alpha', 'beta') bigram presence.

- **ID:** DEV160-R28-LOCK-SLEEP-EARLY-WAKE-GUARD
- **File:** ops/dev160_eval.py
- **Finding:** Single time.sleep(remaining) in budget lock retry could wake slightly before the monotonic deadline on coarse OS timers, allowing one extra acquisition attempt past the configured timeout (observed as intermittent TimeoutError-not-raised flake).
- **Fix:** Loop the sleep until monotonic clock reaches min(deadline, now+poll) so lock acquisition is never re-attempted at or past the deadline; preserves poll-interval cap and raises TimeoutError fail-closed.

- **ID:** DEV160-R29-NULL-NESTED-MAPPINGS-REJECTED
- **File:** ops/dev160_eval.py
- **Finding:** Explicit None values for promotion or bootstrap keys were exempted by the is not None check: promotion=None fell back to default thresholds and could return pass=True on a 20-0 trigger, and bootstrap=None passed entry validation then caused AttributeError at paired_bootstrap_ci bcfg.get.
- **Fix:** Reject any present promotion or bootstrap key whose value is not a dict (including None), bind pr/bs directly from validated mapping values, and make paired_bootstrap_ci coerce non-dict bootstrap config to an empty dict locally so direct calls never raise AttributeError.

- **ID:** DEV160-R29-UNCHAINED-UNITTEST-ASSERTIONS
- **File:** tests/test_dev160_pool_and_eval.py
- **Finding:** Chained statement self.assertIsInstance(res, dict) and self.assertFalse(res['pass']) never executed assertFalse because assertIsInstance returns None, making malformed-config pass=False checks vacuous.
- **Fix:** Split into two standalone assertion statements, expanded malformed cases to include None/bool/list/str for both promotion and bootstrap, added the exact 20-vs-0 promotion=None false-promotion trigger assertion, and swept the test file to confirm zero remaining 'and self.assert' patterns.

- **ID:** DEV160-R30-STRICT-SPLIT-OPTIN-BOOL
- **File:** ops/dev160_pool.py
- **Finding:** allow_split_from_624 was guarded only by truthiness (if not allow_split_from_624), so truthy non-boolean values such as the string 'False' or 'no' enabled combined-source splitting.
- **Fix:** Changed opt-in guard to strict identity check allow_split_from_624 is not True. Test refuses 'False', 'no', 1, 0 and None while boolean True continues to pass.

- **ID:** DEV160-R30-VALIDATE-POOL-QUOTA-SYMMETRY
- **File:** ops/dev160_pool.py
- **Finding:** validate_pool converted stratum quotas via int(want_raw) without checking raw type, laundering 20.5 or '20' or bool into 20/1 so validate_pool certified quota configs that build_pool rejects.
- **Fix:** Validate raw stratum quota as non-boolean int >= 0 inside validate_pool before use, appending an error entry for invalid raw values and comparing integer equality directly without int() coercion. Test covers float, string, bool and negative quotas.

- **ID:** DEV160-R31-DEGENERATE-BOOTSTRAP-CI-REJECTED
- **File:** ops/dev160_eval.py
- **Finding:** paired_bootstrap_ci accepted n_resamples=1 so lower and upper order-statistic indices collapsed to the same sole replicate (zero-width CI), letting a two-item 4pp delta pass the bootstrap CI lower-bound requirement via promotion_gate n_resamples=1.
- **Fix:** Require B >= 2, expected tail mass B*alpha/2 >= 1, and distinct lower/upper order-statistic indices in paired_bootstrap_ci (raises ValueError); wrap promotion_gate paired_bootstrap_ci call in try/except returning controlled pass=False on invalid resampling config. Unit tests cover reviewer seed=1 B=1 trigger, B=2 refusal and valid B=50.

- **ID:** DEV160-R31-GATE-AND-SELECTOR-CFG-GUARDS
- **File:** ops/dev160_eval.py
- **Finding:** gate_decision dereferenced cfg.get('gate') before checking cfg is a mapping, select_prompt dereferenced cfg.get('system_prompt_candidates') before its non-dict margin fallback, and select_system_prompt forwarded truthy non-mapping cfg via cfg or load_config(), causing AttributeError instead of controlled fail-closed/empty-prompt fallback.
- **Fix:** Guard non-dict cfg in gate_decision returning pass=False dict and in select_prompt returning selected='empty' fallback; in select_system_prompt load default config only when cfg is None and forward non-None values through select_prompt's mapping guard. Tests cover None, list and bool configs on all three entry points.

- **ID:** DEV160-R32-UTF8-BOM-AND-JSONL-POOLERROR
- **File:** ops/dev160_pool.py
- **Finding:** UTF-8 BOM at file start survived decode('utf-8') causing json.loads to fall through to unguarded JSONL json.loads and raise bare JSONDecodeError instead of documented PoolError.
- **Fix:** Decode text sources with utf-8-sig in load_items and load_source_file (provenance sha256 still computed over exact raw file bytes including BOM) and wrap JSONL line parsing so JSONDecodeError is re-raised as PoolError. Tests cover BOM JSON array, BOM JSONL, provenance hash over raw BOM bytes and malformed JSONL raising PoolError.
