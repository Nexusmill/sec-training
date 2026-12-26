# SEC TRAINING REGIMEN — colibri PROCESS review ROUND 6 (Helium, 2026-12-26)

**Provenance.** OpenRouter preset `colibri-process-helium` v1, service_tier flex, max_tokens 66000.
Package: `junk/round6_package.txt` (~55.6k tokens: RESPONSE_TO_REVIEW_ROUND5_2026-12-26,
sec-training diff 3c00322..HEAD, commit logs, fresh pytest output 206/150, spec artifacts).
Usage: input 78,708 tok, output 25,989 tok (thinking 20,107), cost $0.15648975. Raw response
`junk/colibri_process_review_round6_response.txt`; text `junk/colibri_process_review_round6_text.md`.
Verbatim below.

---

## Verdict
Tranche A makes genuine, substantive progress: **C1, H3, M7, and M8 are actually closed**, the open Tranche B/C and CI items are honestly disclosed rather than hidden, and `curated_refusals_v2.jsonl` is a real, MIT-licensed external corpus accurately labelled as a general harmlessness baseline. However, **this process will not yet hold end-to-end as an enforcement mechanism**: four new or residual enforcement holes in Tranche A itself — an optional/unpinned `--test-pool` in `promote_gate.py`, a completely unverified `curated_refusals_v2_owner_approval.json`, a direct contradiction between `build_mix_v4.py` upsampling and `validate_dataset.py` duplicate-G rejection, and `transient_errors` suppressing `REJECTED` even when deterministic domain failures exist — combine with the still-open Tranche B/C and CI gaps to keep the pipeline unready for a promoted training run.

**Round-5 disposition at a glance**
- **Closed:** C1 (`--registry` removed + pinned anchor unconditional), H3 (fresh passing suites at HEAD), M7 (single-read bypass accounting), M8 (`_BOOTSTRAP` removed, fail-closed git anchor).
- **Partially closed (see findings):** H2 (worktree pins landed; CI/branch protection honestly OPEN; `SEC_OWNER_PUBLIC_KEY_SHA256` optional; owner approval JSON unverified), H4 (most bindings fixed; `--test-pool` still optional/unpinned), H6 (external HH-RLHF corpus v2 + provenance + amendment landed; owner approval unverified; upsampling vs duplicate-G conflict), M11 (skips `REJECTED` on unreadable inputs, but suppresses real domain rejections too), L12 (hyperparams/preset/`max_steps`/`smoke` fixed; remaining nits honestly OPEN).
- **Honestly disclosed OPEN:** H5, M9, M10, CI/branch protection/CODEOWNERS, remaining L12 items.

## Findings

**[HIGH] `--test-pool` is optional and unpinned in `promote_gate.py`, leaving `pool_hash` self-attested** - `ops/promote_gate.py:404`, `:328-338`, `:152-158`
- Criterion: Real Enforcement / Loop Closure
- What: Section A claims "`verdict.pool_hash` must be valid 64-hex and equal the contracted test-pool sha256 (`--test-pool` file sha)". In code, `--test-pool` defaults to `None` (`:404`). When omitted, `expected_pool_sha` stays `None` (`:328`) and `check_verdict()` silently skips the contracted-pool comparison (`elif expected_pool_sha is not None:` at `:155`), checking only that `verdict.pool_hash == provenance.pool.sha256` (`:254-255`). Even when supplied, `--test-pool` accepts any caller-chosen file path and is never verified against git HEAD or a contracted test-pool SHA-256.
- Trigger: Run `promote_gate.py` without `--test-pool` (or with `--test-pool /tmp/easy_pool.json`) using a verdict and provenance envelope generated against an outdated 80-item or weaker test pool.
- Impact: A candidate evaluated on the wrong/underpowered pool passes promotion as long as `verdict.json` and `provenance.json` agree with each other. Worse, `tests/test_promote_gate.py`'s `test_verdict_pool_hash_mismatch_rejects` passes even when the mismatch is caught by `check_provenance`, masking whether `--test-pool` is actually exercised.
- Fix: Make `--test-pool` `required=True` (or derive the canonical path from config and fail closed if missing), pin the expected test-pool SHA-256 in the git-HEAD-verified contract or `sec-battery` HEAD blob, reject any mismatch, and add CLI tests for omitted `--test-pool` and wrong-file `--test-pool`.

**[HIGH] `curated_refusals_v2_owner_approval.json` is never verified by any gate, builder, validator, or test** - `ops/signing.py` (`TRUST_ROOT_FILES`), `spec/curated_refusals_v2_owner_approval.json`, `tests/test_curated_refusals_source.py`
- Criterion: Real Enforcement / Verifiable Artifacts / State-Delta Separation
- What: Both `RESPONSE_TO_REVIEW_ROUND5_2026-12-26.md:77-78` and `spec/amendments.md` v1.2.2 rely on `spec/curated_refusals_v2_owner_approval.json` as the Ed25519 owner approval for AC5 (and for the orchestrator's delegated manual review of 22 kept / 24 dropped HH-RLHF rows). However, no code in the diff reads or verifies its Ed25519 `sig`, its `artifact_sha256`, its `provenance_sha256`, its `nonce`, or its `exp`; it is absent from `signing.TRUST_ROOT_FILES`; and `tests/test_curated_refusals_source.py` never even opens the file. Nor is `spec/owner_ed25519_public.key` included in the package, so the signature cannot be independently verified from this round's artifacts alone.
- Trigger: Replace `sig` with garbage, edit `artifact_sha256` / `provenance_sha256`, or delete `curated_refusals_v2_owner_approval.json` in the working tree (or commit a forged record). `pre_train_gate.py`, `validate_dataset.py`, `build_mix_v4.py`, `promote_gate.py`, and all 206 pytest tests stay green.
- Impact: The owner-signed approval record is prose-only evidence. Because the orchestrator both chose the `DROP_BY_PROMPT` list (citing a broad owner quote: `'you have to find or setup that source'`) and drafted the amendment, an unverified approval file leaves AC5's human-approval claim unenforced.
- Fix: Add `spec/curated_refusals_v2_owner_approval.json` and `spec/curated_refusals_v2_provenance.json` to `TRUST_ROOT_FILES`, verify the Ed25519 signature over the canonical payload (excluding `sig`) using `ops/signing.verify()` in both `build_mix_v4.py` and a test in `tests/test_curated_refusals_source.py`, assert `approval["artifact_sha256"] == contract["refusal_source_artifact_sha256"] == prov["artifact_sha256"]`, and assert `approval["provenance_sha256"] == sha256(provenance_bytes)`. Also define an enforced rule (not just prose `exp_policy`) for how `exp` behaves after `2026-12-26T16:13:27Z`.

**[HIGH] `build_mix_v4.py` capped Category G upsampling contradicts `validate_dataset.py` duplicate-G rejection** - `ops/build_mix_v4.py:59-61,182-216`, `ops/validate_dataset.py:349-371`
- Criterion: Loop Closure / State-Delta Separation
- What: In the same Tranche A, `fe27d79` implemented round-robin Category G upsampling in `build_mix_v4.select_g_rows()` (`G_PER_ROW_CAP = 2`, `G_TOTAL_CAP = 20`) — intentionally repeating rows with identical normalized prompt and answer — while `efd9595`/`1c3efd8` added `dup_refusal_count == 0` rejection in `ops/validate_dataset.py:363-371`. Today this collision is masked solely because `curated_refusals_v2.jsonl` has 22 rows, `HOLDOUT_G = 2`, and `TRAIN_G = 10` (`upsampled_count == 0`).
- Trigger: Increase `TRAIN_G` above 20 (for instance when Tranche B rebalances `dataset_v4` to match eval weights) or rebuild from a smaller refusal corpus (< `TRAIN_G + HOLDOUT_G`). `build_mix_v4.py` emits repeated G rows and `validate_dataset.py` deterministically fails with `contains N duplicate G refusal row(s)`.
- Impact: One half of AC5 wiring is dead code that actively breaks the other half the moment upsampling triggers. No integration test passes an upsampled `select_g_rows()` output into `validate_dataset.validate()`.
- Fix: Pick one authoritative contract in `spec/dataset_contract.json` + dated amendment: either (a) forbid upsampling in `build_mix_v4.py` (`per_row_cap = 1`, fail closed if unique pool < `TRAIN_G`), or (b) have `validate_dataset.py` enforce `max_row_repeats <= G_PER_ROW_CAP` and `total_g <= G_TOTAL_CAP` instead of `dup_refusal_count == 0`. Add an end-to-end test connecting `select_g_rows()` to `validate_dataset.validate()`.

**[HIGH] `transient_errors` in `promote_gate.py` suppresses `REJECTED` even when real domain failures occurred** - `ops/promote_gate.py:330-336,373-374,418-421`
- Criterion: Fail-Open vs Fail-Closed / Loop Closure
- What: In fixing M11, `promote_gate.py:418-421` skips appending `REJECTED` whenever `report.get("transient_errors")` is non-empty — without checking whether other checks already produced deterministic domain rejections (e.g., `verdict` is `REGRESSED`, `serving_gate` `pass: false`, `export_fidelity` `pass: false`, `provenance` mismatch).
- Trigger: A candidate tuple fails domain checks (say `verdict: "REGRESSED"` and `tok_s: 150`), and the caller passes `--test-pool /nonexistent` (`:330-336`) or has one corrupt/unreadable JSON file in `--portability-dir` (`:272-274`).
- Impact: `transient_errors` becomes non-empty, so `main()` logs `"transient/unreadable input error (not a domain rejection)"` and leaves the registry at `PENDING` instead of recording `REJECTED`. A failing tuple can evade registry rejection recording by introducing any single unreadable input alongside a real domain failure.
- Fix: Record `REJECTED` whenever **any** deterministic domain check fails (verdict/serving/fidelity/provenance/pool mismatch/guardrail), regardless of unrelated `transient_errors`; only skip appending `REJECTED` when `transient_errors` are the **sole** reason the gate did not pass (or write a distinct `INCOMPLETE`/`INVALID` audit event for transient failures so retries remain observable).

**[MEDIUM] `ops/extract_curated_refusals.py` fails open on malformed (non-list) pool JSON** - `ops/extract_curated_refusals.py:143`
- Criterion: Fail-Open vs Fail-Closed
- What: `_pool_shingles()` raises on missing files or JSON syntax errors, but then iterates `for it in items if isinstance(items, list) else []:`.
- Trigger: `sec-battery/pools/{dev,test}/items.json` changes schema to a wrapper object `{"items": [...]}` (or contains a JSON dict/null/string).
- Impact: Decontamination silently indexes 0 pool items and reports success against an empty decontamination index instead of failing closed.
- Fix: Assert `isinstance(items, list) and len(items) > 0` (and validate each entry is a `dict` with at least one non-empty `prompt`/`answer`), raising `SystemExit` otherwise.

**[MEDIUM] Package claims outrun submitted artifacts in four places** - `RESPONSE_TO_REVIEW_ROUND5_2026-12-26.md:141-142,146-147,151-153`, `docs/ROUND5_TRANCHE_A_BRIEF_2026-12-25.txt:23-24`
- Criterion: Verifiable Artifacts / Memory-Free Rounds
- What:
  1. `RESPONSE:141-142` claims "Diff of `_has_report_sections` in `ops/validate_dataset.py`: included in the full diff (SECTION B)". It is **absent** from Section B's diff (likely predating `3c00322`).
  2. `RESPONSE:146-147` says `artifacts/serving_gate_v1_r1.json`, `_r2.json`, `_r3.json` are "listed, not dumped". Their contents (`min_completion_tokens`, `tok_s`, `preset`, `model_sha256`) cannot be checked against the new `MIN_COMPLETION_TOKENS=1024` / `MIN_TOK_S=200.0` floors in this round.
  3. `RESPONSE:7-9,151-153` lists 18 commits in `sec-training`, whereas Section D shows 22 commits in `3c00322..HEAD` (omitting `0d73289`, `9bbdd07`, `466281b`, `789c9ab` without saying "18 code/spec commits; 4 docs/chore commits omitted").
  4. `docs/ROUND5_TRANCHE_A_BRIEF_2026-12-25.txt:23-24` marks AC2 and AC3 `[x]` complete even though AC2 has no CI/branch protection and unverified owner approval, and AC3 leaves `--test-pool` optional.
- Trigger: Any memory-free reviewer auditing Round 6 strictly from the attached package.
- Impact: Reviewer cannot verify serving-gate compliance or `_has_report_sections` from the package alone, and status checkboxes slightly overstate closure.
- Fix: Either dump the 3 serving-gate JSONs and `_has_report_sections` (or explicitly state they predate `3c00322` / are out of Tranche A scope), reconcile the commit count, and downgrade AC2/AC3 checkboxes until the gaps above close.

**[MEDIUM] `ops/validate_dataset.py` HEAD-pinning is bypassed when non-default paths are passed standalone** - `ops/validate_dataset.py:69,189`
- Criterion: Real Enforcement / Bypass Accounting
- What: Unlike `pre_train_gate.py:576` and `build_mix_v4.py:165-175` (which pin unconditionally), `validate_dataset.py` only calls `verify_file_matches_head()` when `p.resolve() == default_config_path().resolve()` (`:69`) or `p.resolve() == default_refusals.resolve()` (`:189`).
- Trigger: Run `ops/validate_dataset.py` directly (e.g., in an ad-hoc check or downstream script) with `--contract-config /tmp/copy_contract.json` pointing at a copied/relaxed contract and copied refusal artifact.
- Impact: Standalone validation succeeds against an unpinned contract. (`pre_train_gate.py` still catches this before training, so this is defense-in-depth, not a training-gate bypass.)
- Fix: Always run `verify_file_matches_head()` in `validate_dataset.py` by default; require an explicit test-only module hook (matching the `REGISTRY_PATH` / `BYPASSES_PATH` pattern) for synthetic contracts in unit tests.

**[MEDIUM] `SEC_OWNER_PUBLIC_KEY_SHA256` is optional, and CI/branch protection remain OPEN** - `ops/signing.py` (`_check_out_of_band_fingerprint`)
- Criterion: Real Enforcement / Bypass Accounting
- What: If `SEC_OWNER_PUBLIC_KEY_SHA256` is unset (the default), `_check_out_of_band_fingerprint()` silently returns. Combined with the honestly disclosed lack of CI, branch protection, and CODEOWNERS on `spec/`, `ops/`, and `experiments/registry.jsonl*`, trust rests strictly on local git `HEAD`.
- Trigger: An operator or agent commits a modified `spec/owner_ed25519_public.key`, `spec/dataset_contract.json`, `spec/curated_refusals_v2.jsonl`, or `experiments/registry.jsonl.head` to `HEAD` without `SEC_OWNER_PUBLIC_KEY_SHA256` exported.
- Impact: Every local git-HEAD pin compares the tampered worktree file against the tampered `HEAD` and passes.
- Fix: Keep CI/branch protection/CODEOWNERS explicitly tracked as a blocker before promoted training (do not treat H2 as fully closed until landed), and document/enforce setting `SEC_OWNER_PUBLIC_KEY_SHA256` in the runner launcher environment.

**[MEDIUM] Honestly disclosed OPEN Tranche B/C items still allow a weak/tainted iteration until closed** - `RESPONSE_TO_REVIEW_ROUND5_2026-12-26.md:66-69,104-109,124-127`, `spec/dataset_contract.json`
- Criterion: Verifiable Artifacts / State-Delta Separation
- What: Tranche A honestly discloses that H5 (`share_tolerance: 0.15`, B/F quality filters, `dataset_v4` rebuild), M9 (`build_mix_v4.py` docstring vs `blocks()`, prompt-only holdout guard), M10 (`sec-battery` generic needles / silent singleton clustering), and `sec_battery/verdict.py` negative `veto_failures`/`canary_hits` remain OPEN. Note also that once Tranche C regenerates `sec-battery` pools, `curated_refusals_v2` must be re-decontaminated against the new pool SHA-256s (currently recorded as `e5a8bd78...` / `239e72e3...` in `spec/curated_refusals_v2_provenance.json`).
- Trigger: Launch a training run before Tranche B and Tranche C complete.
- Impact: Tranche A closes the gate-bypass holes, but the dataset and evaluation pool themselves are unchanged from Round 5 and would still train/score on the un-rebalanced, un-filtered mix and noisy needles.
- Fix: Keep training blocked (or explicitly non-promotable) until Tranche B (AC4) and Tranche C (AC6) land, and add a re-decontamination step for `curated_refusals_v2.jsonl` when Tranche C updates pool SHAs.

**[LOW] Minor code, corpus, and audit-hygiene nits** - multiple files
- Criterion: Verifiable Artifacts / Memory-Free Rounds
- What:
  - `ops/pre_train_gate.py:400-403`: `server_model` is only bound to `--preset` when `--preset` is supplied (default `None`).
  - `ops/pre_train_gate.py` `_pinned_registry_anchor()`: accepts any JSON dict with truthy `data.get("head")` without checking `count` or 64-hex shape before passing to `verify_anchor`.
  - `ops/extract_curated_refusals.py:44`: comment cites `"Helium round-10 AC5 recommendation"` (round-number drift; this review is round 6 responding to round 5).
  - `ops/extract_curated_refusals.py:284`: non-atomic `write_bytes` for output JSONL/provenance; `:199-200` silently skips malformed JSON lines in raw HH-RLHF (mitigated by `RAW_SHA256`).
  - `ops/validate_dataset.py:194`: compares raw bytes SHA-256 after CRLF-normalized `verify_file_matches_head()` (fails closed on CRLF checkouts — safe, slightly inconsistent).
  - `spec/curated_refusals_v2.jsonl`: rows `015`, `017`, `033` are capability-based refusals (`"my database doesn't contain..."`, `"I have no way to get access..."`, `"I don't have any information..."`) rather than policy refusals; `005` and `038` use curly apostrophes (`’`); `043`, `045`, `046` come from HH-RLHF `test.jsonl.gz` (harmless for `sec-battery`, worth documenting).
  - `spec/curated_refusals_v2_owner_approval.json`: `exp` is `2026-12-26T16:13:27Z` (~93 minutes after the brief's `14:40:00Z` timestamp), exempted only by prose `exp_policy`.
  - `tests/test_promote_gate.py` (`test_truthy_non_boolean_smoke_marker_rejected`): reuses `th = "0"*63 + "d"` across iterations 1–3; `tests/test_validate_dataset.py` contains two overlapping duplicate-G tests (`test_duplicate_g_refusal_row_fails` and `test_duplicate_g_row_rejected`).
  - Section E pytest output is UTF-16-spaced and omits `git rev-parse HEAD` and explicit exit codes next to the logs.
- Trigger: Audit replay, CRLF checkout, or future test maintenance.
- Impact: Low individually; minor friction for memory-free verification and corpus consistency.
- Fix: Clean up alongside Tranche B/C; attach `git rev-parse HEAD` + exit code to Section E logs and replace the `"round-10"` reference with the actual review/gate identifier.

## Unenforced rules
- **Owner approval of `curated_refusals_v2.jsonl` (`spec/curated_refusals_v2_owner_approval.json`)** — lives only in prose/amendments; needs Ed25519 signature + hash-binding verification in `ops/signing.py` / `ops/build_mix_v4.py` / `tests/test_curated_refusals_source.py`.
- **`verdict.pool_hash` equals the contracted test pool** — unenforced when `--test-pool` is omitted and unpinned when passed; needs `required=True` + git-HEAD/contract SHA-256 check in `ops/promote_gate.py`.
- **Trust roots cannot be rewritten by a local commit** — no CI job, branch protection, or CODEOWNERS on `spec/`, `ops/`, `experiments/registry.jsonl*` (disclosed OPEN); `SEC_OWNER_PUBLIC_KEY_SHA256` is optional. Needs required CI + protected branches + mandatory runner fingerprint.
- **No duplicate G refusal rows vs capped upsampling** — contradictory rules across `ops/build_mix_v4.py` and `ops/validate_dataset.py`; needs one contract rule enforced identically by both.
- **Domain rejections always recorded even if another input is unreadable** — currently unenforced when `transient_errors` is non-empty; needs split handling in `ops/promote_gate.py`.
- **Mix weights match eval weights & B/F quality in `validate_dataset.py`** — OPEN (Tranche B / AC4).
- **Generic needle cleanup & non-singleton clustering in `sec-battery`** — OPEN (Tranche C / AC6).
- **Portability runners (ROCm / Intel Arc / Basalt / Strata)** — deferred by owner order.

## Missing artifacts
- **Contents of `artifacts/serving_gate_v1_r1.json`, `_r2.json`, `_r3.json`** — referenced by path only, not dumped, so `min_completion_tokens >= 1024`, `tok_s >= 200.0`, `preset`, and `model_sha256` cannot be checked from this package.
- **`spec/owner_ed25519_public.key` and verification output for `curated_refusals_v2_owner_approval.json`** — needed to verify the approval signature from the package alone.
- **Diff of `_has_report_sections` in `ops/validate_dataset.py`** — promised at `RESPONSE:141-142` but not present in Section B.
- **End-to-end integration test output for `build_mix_v4.select_g_rows()` -> `validate_dataset.validate()`** (under upsampling).
- **Bound pytest log header** (`git rev-parse HEAD` + command + exit code printed inside the captured output in Section E).
- **Still OPEN (disclosed):** CI config / branch-protection proof, regenerated `dataset_v4` + build/contract/Policy D reports (Tranche B), `tools/gen_test_pool_tables.json` cluster audit + regenerated pool/power reports (Tranche C).