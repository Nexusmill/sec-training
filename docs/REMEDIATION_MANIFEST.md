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
