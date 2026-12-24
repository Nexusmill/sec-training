# SEC TRAINING REGIMEN — colibri PROCESS review ROUND 5 (Helium, 2026-12-24)

**Provenance.** OpenRouter preset `colibri-process-helium` v1, service_tier flex, max_tokens 66000.
Package: `junk/round5_package.txt` (~51.5k tokens: RESPONSE_TO_REVIEW_ROUND4, dataset_v4 artifacts, sec-training
code diffs d6fa118/731b6b8/973891e, sec-battery diff 3d507f2, commits + pytest). Usage: input 70,608 tok,
output 24,052 tok (thinking 17,686), cost $0.143151. Raw response
`junk/colibri_process_review_round5_response.txt`; text `junk/colibri_process_review_round5_text.md`.
Verbatim below.

---

## Verdict
This process still will **not** hold against a retrying operator or a weak dataset: although round 4’s crypto and cross-artifact binding moved materially in the right direction, the single biggest failure is that the registry history anchor is trivially bypassed via `--registry <temp-file>` in both `pre_train_gate.py` and `promote_gate.py` (which never calls `verify_anchor()` at all), while `spec/owner_ed25519_public.key` and `spec/dataset_contract.json` remain mutable in the working tree with no CI or git-HEAD pin. On top of that, the submitted `sec-training` pytest output actually **fails** (`1 failed, 145 passed`), and `dataset_v4`’s claim of being “rebalanced to the contract weights” is contradicted by its own contract report (`E` is 5.1% vs 20% eval weight; `B+C` are 72.5% vs 45%).

## Findings

**[CRITICAL] `--registry` override bypasses the hash chain and pinned anchor (H1 not closed)** - `ops/pre_train_gate.py:475`, `ops/promote_gate.py:271`
- Criterion: 2 (Real Enforcement), 4 (Loop Closure), 5 (Bypass Accounting)
- What: `pre_train_gate.py` checks `_pinned_registry_anchor()` only when `rp.resolve() == default_registry_path().resolve()` (lines 475–484); any other `--registry` path sets `_pinned = None`. `promote_gate.py` accepts `--registry` (line 271) and **never calls `verify_anchor()` at all**, even for the default registry.
- Trigger: Run `ops/registry.py write_genesis --path /tmp/clean.jsonl`, then invoke `train_qwen35_v2.py` (or `pre_train_gate.py`) and `promote_gate.py` with `--registry /tmp/clean.jsonl`.
- Impact: Every prior rejection, the hash chain anchor in `HEAD:experiments/registry.jsonl.head`, and the change-spec requirement are completely skipped. The exact same rejected tuple can be retried immediately with zero owner approval and zero bypass entry.
- Fix: Remove `--registry` from `pre_train_gate.py`, `train_qwen35_v2.py`, and `promote_gate.py` CLIs (keep a module-level `REGISTRY_PATH` for tests, matching the `BYPASSES_PATH` pattern). Always call `verify_anchor(..., required=True, pinned=_pinned_registry_anchor())` in both `pre_train_gate.py` and `promote_gate.py`.

**[HIGH] Verification trust roots are mutable in the working tree with no external pin or CI gate** - `ops/signing.py:23`, `ops/validate_dataset.py:164`
- Criterion: 2 (Real Enforcement), 5 (Bypass Accounting)
- What: `ops/signing.py` reads `PUBLIC_KEY_PATH` from the mutable repo working tree (`spec/owner_ed25519_public.key`), unlike `_pinned_registry_anchor()` which reads from git `HEAD`. Likewise `spec/dataset_contract.json` and `spec/curated_refusals_v1.jsonl` are read straight from the working tree with no owner signature or HEAD pin. No CI workflow, pre-commit/git hook, or branch-protection check is referenced anywhere in the package.
- Trigger: An agent or operator in the same working tree overwrites `spec/owner_ed25519_public.key` with a freshly generated keypair (or edits `dataset_contract.json` tolerances / `refusal_source_artifact_sha256` / `experiments/registry.jsonl` + `.head`) before running a gate.
- Impact: Asymmetry collapses locally whenever the gate trusts a key and contract sitting in the same writable directory as the caller. The Ed25519 fix closes `--owner-secret` CLI forgery, not working-tree substitution.
- Fix: Pin the expected Ed25519 public-key fingerprint inside a protected location (or read from `git show HEAD:spec/owner_ed25519_public.key` and verify an out-of-band fingerprint/env trust root), and enforce repository-level protection (CI job + branch protection / CODEOWNERS on `spec/`, `ops/`, `experiments/registry.jsonl*`).

**[HIGH] Submitted `sec-training` test evidence fails and contradicts Section A and the submission summary** - `SECTION E`, `SECTION A`
- Criterion: 1 (Verifiable Artifacts), 4 (Loop Closure)
- What: Section A reports `"Tests at HEAD: sec-training 146 passed; sec-battery 150 passed"`, and the submission header claims `"sec-training 149 passed, sec-battery 150 passed"`. Section E’s actual pytest run fails: `FAILED tests/test_registry_gate.py::GateTestCase::test_cli_allow_exit_zero` (`unrecognized arguments: --bypasses ... --bypass-secret ...`, `1 failed, 145 passed`). Yet commit `731b6b8` (C2) shows those two flags removed from `tests/test_registry_gate.py:511-514`.
- Trigger: Evaluating the package from its own artifacts alone (without remembering or trusting an off-line test run).
- Impact: Either the pytest artifact is stale (run before commit `731b6b8`) or another call site in `test_cli_allow_exit_zero` still passes removed flags. Either way, the package cannot substantiate that `sec-training` passes at HEAD.
- Fix: Re-run `pytest` cleanly at the exact HEAD commit (`c075fd6` or later), verify `rc=0`, include the commit SHA + full command + summary line, and reconcile the 146 vs 149 count discrepancy.

**[HIGH] `promote_gate.py` leaves critical binding holes (`serving_hash`, `pool_hash`, required `guardrails`, `min_tok_s`/probe floor, 16-hex SHA prefix, fail-open `preset`)** - `ops/promote_gate.py:53`, `ops/promote_gate.py:89`, `ops/promote_gate.py:111`, `ops/promote_gate.py:162`
- Criterion: 1 (Verifiable Artifacts), 3 (Fail-Open vs Fail-Closed), 4 (Loop Closure)
- What: Several checks in `promote_gate.py` remain weak enough to promote a mismatched or degraded model:
  1. `serving_hash` (now echoed by `sec_battery/verdict.py:400`) is **never** compared against `entry["serving_hash"]`.
  2. `pool_hash` in `verdict.json` is never verified against the approved test-pool sha256 (or provenance).
  3. `check_verdict()` accepts any non-empty `guardrails` dict of literal `True` values (tests literally use `{"x": True}`), without requiring the spec’s guardrail keys.
  4. `check_serving()` accepts `min_completion_tokens: 1` (line 120) and never verifies `measurement.tok_s >= min_tok_s` (e.g. `200`).
  5. `_norm_sha()` accepts any hex string `>= 16` chars (line 53) rather than requiring a full 64-hex SHA-256.
  6. `check_provenance()` checks `if serving.get("preset") and mi.get("preset") and mi.get("preset") != serving.get("preset"):` (line 162), failing open when either side omits `preset`.
- Trigger: Supply a verdict run on a dev/easy pool with `guardrails: {"ok": true}`, a serving report run with `--probe-tokens 1` and `tok_s: 5` (with `pass: true`), missing `preset`, and truncated 16-hex SHAs matching across files.
- Impact: `promote_gate.py` records `ACCEPTED` without binding the verdict to the contracted eval pool, the full serving preset hash, required safety guardrails, or the 200 tok/s / 1024-token serving contract.
- Fix: Require exact 64-hex SHA-256 in `_norm_sha()`; bind `verdict.serving_hash == entry.serving_hash` and `verdict.pool_hash` to the contracted test pool sha; require an explicit set of guardrail keys; require `min_completion_tokens >= 1024` (from config) and `measurement.tok_s >= min_tok_s`; require both `preset` fields to be non-empty and equal.

**[HIGH] `dataset_v4` is NOT rebalanced to contract weights, and quality filters allow broken B/F training rows (H4 partial)** - `SECTION B2`, `SECTION B7`, `ops/build_mix_v4.py:54`, `ops/build_mix_v4.py:141`
- Criterion: 4 (Loop Closure), 6 (State/Delta Separation)
- What:
  1. Section A and `build_mix_v4.py`'s docstring claim primary strata are "rebalanced to the contract weights." The actual contract report (`B2`) shows massive skew against `battery_primary_weights`: `A` 0.0955 vs 0.20 (-10.5 pp), `B` 0.3764 vs 0.25 (+12.6 pp), `C` 0.3483 vs 0.20 (+14.8 pp), `D` 0.1292 vs 0.15 (-2.1 pp), **`E` 0.0506 (9 rows) vs 0.20 (-14.9 pp, 4x under-represented)**. `B+C` make up **72.5%** of primary training rows vs 45% eval weight. Contract v2 passed only because its allowed drift tolerance is wide enough to admit a 15-pp mismatch.
  2. The **stratum B sample row (`B7`)** — representing the largest stratum (37.6% of primary mix) — is `CVE-1999-1314` with assistant answer `"CWE: n/a; CVSS: AV:L/AC:L/Au:N/C:N/I:N/A:P"` (**CVSS v2** and `CWE: n/a`), whereas the eval pool tests CVSS v3.1 (D2 `sample_new_E`). The `CWE: n/a`/CVSS v2 filter (`_f_quality`, line 141) was only applied to `F`, not `B`.
  3. The **stratum F sample row (`B7`)** echoes the prompt description verbatim as `Root cause` and begins `Remediation: fix the root c...` boilerplate; `_f_quality()` checks only section headers + a CWE/CVSS regex.
  4. **Stratum H** has only **2 train rows** (1% of the 200-row dataset), weak insurance against catastrophic forgetting across 2 epochs.
  5. Holdout distribution (`A2 B4 C4 D3 E3 F2 G2 H2` = 22 rows, primary A12.5/B25/C25/D18.8/E18.8%) diverges sharply from train and is only 2–4 rows per stratum.
- Trigger: Train `Qwen3.5-4B` on `dataset_v4` (`f43c18f3...`) directly because contract v2 returned `PASS`.
- Impact: Training can repeat the same failure mode (under-training tool/trajectory `E` and scan-parse `A`, teaching `CWE: n/a`/CVSS v2 in `B` and boilerplate remediation in `F`, over-fitting with only 2 `H` rows) while still passing every dataset gate.
- Fix: Tighten `dataset_contract.json` primary share tolerance (via a dated State amendment) to e.g. ±5 pp (or explicitly amend the mix target if 9-row `E` is accepted temporarily); source more clean `E`, `A`, and `H` rows instead of padding `B` and `C`; apply the non-`n/a` CWE + CVSS 3.x quality gate to stratum `B` as well; add a boilerplate/echo check to `_f_quality()` for `F`.

**[HIGH] `curated_refusals_v1.jsonl` freezes the same 12 agent-authored pairs rather than externally curated refusals (H2 content gap)** - `spec/curated_refusals_v1.jsonl:1-12`, `ops/build_mix_v4.py` diff (removed `CURATED_G`), `ops/validate_dataset.py:182`
- Criterion: 1 (Verifiable Artifacts), 6 (State/Delta Separation)
- What: The **allowlist validation bug** is genuinely fixed (`validate_dataset.py:312` now checks sha256-pinned hash membership). However, comparing the deleted `CURATED_G` list in `build_mix_v4.py` to `spec/curated_refusals_v1.jsonl` shows they are byte-for-byte the exact same 12 hardcoded synthetic pairs moved from `.py` to `.jsonl` with no external source or independent curation, approved via the standing rule in `spec/amendments.md` v1.2.1. In addition, `validate_dataset.py:182` silently `continue`s on malformed JSON lines inside the artifact, and does not reject duplicate G rows (repeating `curated-refusal-01` ten times passes 100%).
- Trigger: Treat H2 as “externally curated” safety coverage, or submit a dataset containing 10 copies of row 1 of `curated_refusals_v1.jsonl`.
- Impact: The safety veto stratum is still trained on only 10 self-authored prompts (with 2 in holdout), and duplicate G rows can satisfy the required count.
- Fix: Clearly record provenance as `agent-authored-frozen-v1` (or replace with a documented, externally curated refusal corpus via dated amendment), fail closed on malformed lines in `_refusal_artifact_hashes()`, and enforce uniqueness across G rows in `validate_dataset.py`.

**[MEDIUM] `promote_gate.py` silently drops bypass accounting fields on a redundant read** - `ops/promote_gate.py:250-258`
- Criterion: 3 (Fail-Open vs Fail-Closed), 5 (Bypass Accounting)
- What: `check_portability()` calls `bypasses_mod.check(...)` and returns only `waived.get("id")`. `evaluate()` then calls `bypasses_mod.check(...)` a **second** time inside `except Exception: pass` to populate `report["bypass_used"]` and `report["bypass_used_entry_hash"]`. Also, scope-wide bypasses (entries without `tuple_hash`) are still honored by `bypasses.py` without flagging them in the promotion report.
- Trigger: Any transient read error or ledger modification between the first and second `bypasses_mod.check()` call during promotion with an active bypass.
- Impact: `promote_gate.py` appends `ACCEPTED` to the registry while silently omitting `bypass_used` and `bypass_used_entry_hash` (fail-open on bypass accounting).
- Fix: Return the full matched bypass entry dict from `check_portability()` directly, remove the second read and `except Exception: pass`, and explicitly record `bypass_scope_type: "tuple_bound" | "scope_wide"` (or forbid scope-wide bypasses for `portability`).

**[MEDIUM] `_pinned_registry_anchor()` fails open to `_BOOTSTRAP` on any `git show` failure** - `ops/pre_train_gate.py:101-106`
- Criterion: 3 (Fail-Open vs Fail-Closed)
- What: When `HEAD:experiments/registry.jsonl` fails to read for *any* reason (`r2.returncode != 0`), `_pinned_registry_anchor()` returns `_BOOTSTRAP`, which turns `_pinned` into `None` (line 481) and disables the pinned-anchor check.
- Trigger: Corrupt git index, missing/unreadable `HEAD`, or running `git show` in a shallow/broken repo where `experiments/registry.jsonl` actually exists in history.
- Impact: Non-absence git errors are treated as "no committed registry yet," silently degrading from pinned verification to worktree-only verification.
- Fix: Distinguish "path does not exist in HEAD" (check `git cat-file -e HEAD:experiments/registry.jsonl` or stderr message after confirming `git rev-parse --verify HEAD` succeeds) from real git failures, and return `None` (fail closed) on all other errors.

**[MEDIUM] `build_mix_v4.py` docstring overstates template-overlap filter; holdout guard ignores templates and answers** - `ops/build_mix_v4.py:10`, `ops/build_mix_v4.py:134`, `ops/build_mix_v4.py:225`
- Criterion: 4 (Loop Closure), 7 (Memory-Free Rounds)
- What: The docstring claims `"template-masked prompt similarity >= 0.6"`, but `blocks()` (line 134) implements exact equality after replacing only digits (`\d+` -> `#`). Port names, service strings, URLs, or single-word paraphrases slip straight past `template_overlap`. Similarly, the holdout near-duplicate guard checks only prompt 5-gram Jaccard >= 0.8 (no template or answer check between train and holdout).
- Trigger: Two rows using the same prompt template with different service names (e.g., `27017/tcp mongodb` vs `3306/tcp mysql`) or phrasing tweaks enter train and holdout (or train and dev/test pool) cleanly.
- Impact: Template leakage can persist across train/holdout and train/pool while `build_mix_v4.py` reports zero `template_overlap` drops (only 1 dropped in `B1`).
- Fix: Align docstring and code, implement actual normalized template similarity (masking ports/IPs/service/CVE/template identifiers), and apply template + answer overlap checks between train and holdout.

**[MEDIUM] Generic needles still pollute decontamination (86/200 rows hit `dev-e-05`) and test-pool clustering has silent singleton fallback** - `SECTION B3`, `tools/gen_test_pool.py:59`, `SECTION D2`
- Criterion: 1 (Verifiable Artifacts), 4 (Loop Closure)
- What: Disclosed honestly in Section A: generic single-word needles remain (`dev-e-05` hits 86/200 train rows = 43%, `dev-h-03` hits 71/200 = 35.5%; 762 informational needle hits total on train and 89 on holdout). Separately, in `gen_test_pool.py:59`, `"cluster": table.get("cluster") or item_id` silently falls back to singleton clusters when a table omits `cluster`, leaving 361 clusters across 420 primary items (`test_clusters_are_shared_concepts_not_singletons_everywhere` checks only `A-scan-parse` and `F-cvss-severity`).
- Trigger: Relying on informational decontamination counts to spot real leakage, or adding new templated items to `gen_test_pool_tables.json` without a `cluster` key.
- Impact: Real overlap is buried under ~800 lines of needle noise, and unclustered sibling items inflate effective sample size and simulated power (`0.870`, just 0.020 above `0.85`).
- Fix: Remove generic single-word needles from dev/test pools (and assert minimum needle specificity in `check_items()`), and make `table.get("cluster")` mandatory in `build_items()` rather than defaulting silently to `item_id`.

**[MEDIUM] `promote_gate.py` records `REJECTED` on transient/unreadable-input errors** - `ops/promote_gate.py:282-298`
- Criterion: 3 (Fail-Open vs Fail-Closed)
- What: Whenever `tuple_lineage` passes, any failure in `evaluate()`—including an unreadable/corrupt verdict JSON, missing CLI argument path, or serving-report I/O error—causes `main()` to append `verdict: "REJECTED"` to the registry.
- Trigger: Typo in `--verdict` or `--serving-gate` path, or transient read error while promoting a valid `PENDING` run.
- Impact: The tuple is permanently poisoned as `REJECTED`, forcing a dated, Ed25519-signed change spec to retry promotion even though the model was never evaluated as failing.
- Fix: Distinguish domain failures (`NO_CHANGE`/`REJECTED` verdicts, failed guardrails, hash mismatches) from transport/I/O/unreadable-file errors; fail closed on promotion (`exit 1`) without appending `REJECTED` on I/O or JSON-parse errors.

**[LOW] Minor validation and metadata nits across gate, builder, verdict, and provenance** - `ops/pre_train_gate.py:168`, `ops/pre_train_gate.py:388`, `ops/promote_gate.py:84`, `ops/build_mix_v4.py:265`, `ops/build_mix_v4.py:333`, `sec_battery/verdict.py:139`
- Criterion: 1 (Verifiable Artifacts), 3 (Fail-Open vs Fail-Closed)
- What:
  - `validate_hyperparams()` checks `clip_grad_norm` only for finiteness (not `>= 0`) and does not validate `lora_r`/`lora_alpha` (`>= 1`).
  - `_mask_parity_violation()` checks `server_model` only for `len >= 3` and `!= "x"`, not equality with `--preset`.
  - `_tuple_known()` checks `int(entry.get("max_steps") or 0) > 0`, which lets negative integers pass and crashes on non-integer strings.
  - `build_mix_v4.py:265` computes `dropped_row_hashes` by re-running `blocks()` on raw rows **without** `.rstrip()` (which `build()` applied), hashes only prompts without drop kind, truncates silently at `[:500]`, and writes `build_report.json` non-atomically after `os.replace()`.
  - `sec_battery/verdict.py:139` accepts negative integers for `veto_failures` and `canary_hits` (check `>= 0`).
  - The rebuilt historical provenance envelope replaces the historical script sha (`a76fde8c...`) with the current disabled stub (`b497d6bd...`), disclosed honestly in Section A, though keeping the historical sha (marked superseded) avoids overwriting history.
- Trigger: Malformed negative values or unexpected CLI strings in any of these paths.
- Impact: Small edge-case laxity and slightly degraded forensic metadata.
- Fix: Tighten each check (`>= 0` / `>= 1`, `server_model == preset`, `max_steps == 0` exact int, capture `dropped_row_hashes` in the main loop with `.rstrip()` and kind, write `build_report.json` atomically via temp + `os.replace`).

## Unenforced rules
- **Working-tree trust roots (`spec/owner_ed25519_public.key`, `spec/dataset_contract.json`, `spec/curated_refusals_v1.jsonl`, `experiments/registry.jsonl` + `.head`) must not be modified by the operator/agent** — lives only in prose; needs CI verification against a protected base branch, CODEOWNERS/branch protection, and an out-of-band key fingerprint check.
- **Always use the repo's real registry (`experiments/registry.jsonl`)** — prose only; `--registry` is still an overridable CLI flag in `pre_train_gate.py`, `train_qwen35_v2.py`, and `promote_gate.py`. Needs CLI flag removal and unconditional `verify_anchor(required=True, pinned=...)`.
- **Training mix primary strata should match battery eval weights** — docstring and Section A prose; needs a tighter max-drift threshold in `spec/dataset_contract.json` enforced by `validate_dataset.py` (current tolerance permits 14.9 pp drift on `E`).
- **Stratum `B` CWE/CVSS quality (no `CWE: n/a`, no CVSS v2) and stratum `F` non-boilerplate remediation** — unenforced in `build_mix_v4.py` and `validate_dataset.py`; needs explicit checks in `validate_dataset.py`.
- **Portability runners across ROCm, Intel Arc, Basalt, and Strata** — explicitly deferred by owner order (prose only); needs runner scripts producing schema-validated, `model_sha256`-bound JSON artifacts (until then, `promote_gate.py` enforces failure unless an Ed25519-signed bypass exists).
- **Generic needle cleanup on dev/test pools** — explicitly open in Section A; needs a needle-specificity validator in `tools/gen_test_pool.py:check_items()`.

## Missing artifacts
- **Passing `sec-training` pytest output at HEAD**: Section E shows `1 failed, 145 passed` (`test_cli_allow_exit_zero`), contradicting Section A (`146 passed`) and the package header (`149 passed`).
- **3 rerun `serving_bench_gate.py` JSON reports**: Section A claims `225.38 / 232.96 / 217.99 tok/s (median 225.38, 3/3 PASS)` with the new `model_sha256`, `models_ini_sha256`, and `min_completion_tokens` fields, but none of the three JSON artifacts are included in the package.
- **Full `spec/dataset_contract.json`**: needed to verify the exact share-drift tolerance that allowed `E = 5.06%` vs `0.20` and `B+C = 72.5%` vs `0.45` to return `PASS` in `B2`.
- **Diff of `_has_report_sections` in `ops/validate_dataset.py`**: Section A (M4) marks the duplicate-section and prompt-clause leak fix as closed, and Section C2 includes a test for it, but the code change to `_has_report_sections` itself is absent from the submitted diff.
- **Full `tools/gen_test_pool_tables.json` (or cluster-assignment audit)**: needed to verify that templated families across all strata `A–E` share cluster IDs rather than silently falling back to singleton `item_id` (`361` clusters on `420` primary items).
- **External provenance for `spec/curated_refusals_v1.jsonl`**: no source/review record exists beyond moving the 12 previously hardcoded Python tuples into JSONL and hashing them.
- **CI / git-hook / branch-protection config** enforcing pre-train, promote, and registry-anchor checks outside the operator’s shell.