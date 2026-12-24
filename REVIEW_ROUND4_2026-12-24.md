# SEC TRAINING REGIMEN — colibri PROCESS review ROUND 4 (Helium, 2026-12-24)

**Provenance.** OpenRouter preset `colibri-process-helium` v1, service_tier flex, max_tokens 66000.
Package: `junk/round4_package.txt` (~28k tokens: response round 3, dataset_v4 artifacts, full diff 42891d1,
commit logs, test output). Usage: input 39,147 tok, output 25,473 tok (thinking 18,575), cost $0.124884.
Raw response `junk/colibri_process_review_round4_response.txt`; text `junk/colibri_process_review_round4_text.md`.
Verbatim below.

---

## Verdict
No — this process will **not** hold yet, though commit `42891d1` genuinely closes C1, H3, and most of the mechanical Round-3 gaps. The single biggest failure mode is **self-authenticated enforcement**: both gates verify HMAC approvals and bypasses against caller-supplied secret paths (`--owner-secret`, `--bypass-secret`), `promote_gate.py` never binds any passing artifact to the tuple's hashes, and `dataset_v4` is a 78-row mix that circumvents H4's refusal allowlist with self-authored rows labeled `curated-refusal-v1` while leaking Stratum A templates/answer strings into `dev-a-01` and its own holdout.

## Findings

**[CRITICAL] Unpinned, caller-supplied HMAC secrets defeat change-spec signing and bypass authentication** - `ops/pre_train_gate.py` lines 147–156, 186–198, 536–537; `ops/promote_gate.py` lines 129–133, 158–159; `scripts/train_qwen35_v2.py` lines 105, 128–129
- Criterion: 2. REAL ENFORCEMENT, 5. BYPASS ACCOUNTING
- What: `_load_owner_secret()` reads whatever file path the caller passes in `--owner-secret` with no pinned owner public key, root secret path, or key-hash commitment. The same pattern governs `--bypasses` and `--bypass-secret` in both `pre_train_gate.py` and `promote_gate.py` (and `--registry` is caller-selectable as well).
- Trigger: An operator or agent retrying a rejected tuple creates `/tmp/k`, runs `ops/sign_change_spec.py --spec s.md --tuple-hash <h> --owner-secret /tmp/k`, and runs `train_qwen35_v2.py ... --change-spec s.md --owner-secret /tmp/k` (or generates a fresh bypass ledger and secret file for `promote_gate.py`).
- Impact: Any actor who can invoke the trainer or promotion gate can forge "owner-approved" change specs and unlimited bypass grants without owner consent; the same rejected setup can be retried silently.
- Fix: Switch approval and bypass verification to asymmetric signatures (e.g., Ed25519) with a repo-committed / OS-protected owner public key (rejecting any CLI key override), or pin the secret path outside the workspace and verify its location/ACL and key fingerprint against a committed State file. Remove `--owner-secret`/`--bypass-secret` runtime overrides from the gate/trainer CLIs.

**[CRITICAL] `promote_gate.py` performs zero cross-artifact hash binding and accepts reconstructed provenance** - `ops/promote_gate.py` lines 39–57, 99–145, 181–195
- Criterion: 1. VERIFIABLE ARTIFACTS, 4. LOOP CLOSURE
- What: `evaluate()` checks `verdict == "IMPROVED"`, `serving_gate.pass is True`, `export_fidelity.pass is True`, `portability/*.pass is True`, and `provenance_mod.verify_envelope(env)` — but never verifies that any of those artifacts refer to `args.tuple_hash` or match the registry entry's `base_sha`, `dataset_sha`, `script_sha`, `hyperparams_hash`, or `serving_hash`. It also does not reject `lineage_status: "HISTORICAL_RECONSTRUCTED"` or `exact_run_config_match: false` envelopes (such as M1's `d876cf0a...`). Separately, `replicated` at line 43 uses truthiness (`if not v.get("replicated"):`) instead of `is not True`, and `prior` at line 182 takes the *first* matching entry via `next(...)` without checking that its verdict is still `PENDING`.
- Trigger: Run `ops/promote_gate.py` on any `PENDING` tuple while supplying an `IMPROVED` `verdict.json` from a different experiment, stub `{"pass": true}` serving/fidelity/portability files, and M1's reconstructed provenance envelope.
- Impact: A rejected or untested candidate can be promoted to `ACCEPTED` in the registry by replaying unrelated passing files or claims (`{"pass": true}` with no bound sha256).
- Fix: Require and cross-check `tuple_hash`, `dataset_sha256`, `base_sha`/`model_sha256`, `serving_hash`/`models_ini_sha256`, and `config_hash` across verdict, serving gate, export fidelity, portability artifacts, provenance envelope, and the registry row. Reject `exact_run_config_match is not True` / `HISTORICAL_RECONSTRUCTED` envelopes for promotion. Check `v.get("replicated") is not True`, inspect the *latest* registry row for `tuple_hash`, and refuse promotion if the tuple is already `ACCEPTED` or `REJECTED`.

**[HIGH] `write_genesis()` lets a wiped registry pass fail-closed checks with no history integrity** - `ops/registry.py` lines 76–85; `ops/pre_train_gate.py` lines 383–386
- Criterion: 3. FAIL-OPEN VS FAIL-CLOSED, 7. MEMORY-FREE ROUNDS
- What: `if not entries:` blocks a 0-byte registry, but a 1-line `GENESIS` row written by the repo's own `ops/registry.py write_genesis()` satisfies the check. There is no hash chain, monotonic sequence/count anchor, or out-of-band checkpoint on `experiments/registry.jsonl`.
- Trigger: Delete or truncate `registry.jsonl` and run `write_genesis()`, or pass `--registry /tmp/fresh.jsonl` seeded with `GENESIS`.
- Impact: All prior rejections are erased; the exact same rejected training tuple runs again with no change spec and no bypass recorded.
- Fix: Add an `entry_hash`/`prev_hash` chain to `registry.py` (verifying chain integrity on load and failing closed on breaks), store the latest trusted head hash and line count out-of-band (or owner-signed checkpoint), and prohibit `pre_train_gate.py` from accepting an unanchored `--registry` path in non-test mode.

**[HIGH] H4 `non_synthetic_refusal` allowlist is circumvented by self-authored rows labeled `curated-refusal-v1`** - `ops/build_mix_v4.py` lines 43–70, 169–173; `spec/dataset_contract.json` lines 47–49; `ops/validate_dataset.py` lines 269–272; `RESPONSE_TO_REVIEW_ROUND3_2026-12-24.md` lines 70–74, 143–144
- Criterion: 4. LOOP CLOSURE, 6. STATE/DELTA SEPARATION
- What: Replacing the prefix denylist with `refusal_source_allowlist` in `validate_dataset.py` is structurally right, **but** `ops/build_mix_v4.py` hardcodes 12 builder-authored refusal pairs (`CURATED_G`) and tags them `source = "curated-refusal-v1"` — the exact string added to `spec/dataset_contract.json` in `42891d1` with no external dataset file, content hash, independent curation sign-off, or dated State amendment. Section A line 70 marks H4 `FIXED` while line 143–144 admits the rows were `"authored for this regimen; the label matches the allowlist entry"`.
- Trigger: Any future mix builder emits synthetic refusals with `"source": "curated-refusal-v1"`, and `validate_dataset.py` passes G at 100% (12/12).
- Impact: The allowlist becomes a self-declared string label rather than proof of non-synthetic provenance; the exact flaw H4 was meant to close walks straight through.
- Fix: Store approved non-synthetic refusal sources as a separate, immutable, hash-pinned file outside the mix builder (with reviewer/date sign-off in a dated State amendment). Have `validate_dataset.py` verify each G row's exact normalized prompt/answer hash appears in that pinned source artifact rather than trusting a row's self-reported `source` field.

**[HIGH] `promote_gate.py` bypass accounting skips `subject`, trusts caller `--date`, and omits registry fields** - `ops/promote_gate.py` lines 129–136, 160, 181–195
- Criterion: 5. BYPASS ACCOUNTING
- What: Compared to `pre_train_gate.py`, `promote_gate.py` (a) does not pass `subject=args.tuple_hash` to `bypass_check("portability", ...)`, (b) passes caller-supplied `args.date` into `bypass_check()` so expiry and future-date guards (`ops/bypasses.py` line 161) can be bypassed by supplying an arbitrary `--date`, and (c) does not copy `bypass_used` or `bypass_used_entry_hash` into the appended registry row (and omits `entry_hash` even in its own JSON report).
- Trigger: An expired portability bypass (valid 2026-12-20..2026-12-25) is reused on 2027-01-10 by passing `--date 2026-12-22`; or a scope-wide grant waives a different tuple with no `bypass_used`/`bypass_used_entry_hash` trace in `registry.jsonl`.
- Impact: Waived promotions cannot be audited from the registry, and expired/future grants are trivially reactivated.
- Fix: Pass `subject=args.tuple_hash`, use `date.today().isoformat()` for bypass validation (remove `--date` from enforcement or restrict it to test seams), and persist both `bypass_used` and `bypass_used_entry_hash` into the registry row and promotion report.

**[HIGH] `dataset_v4` is a 78-row mix with template/slot overlap into `dev-a-01` and its holdout, un-decontaminated holdout, missing G/H holdout strata, and non-atomic writes** - `ops/build_mix_v4.py` lines 38–42, 101–118, 178–203, 220–228; `manifests/dataset_v4.json`; `artifacts/decontamination_report.json`; Sections B8, B9
- Criterion: 1. VERIFIABLE ARTIFACTS, 7. MEMORY-FREE ROUNDS
- What:
  - **Size & quality:** `train_split.jsonl` is only 78 rows / 27,644 chars total (median 287.5 chars/row). `57/78` (73.1%) are self-authored (`synthetic-v2`: 45, `curated-refusal-v1`: 12). Sample B (`nvd-api`, Section B8) is a 1999 FreeBSD CVE with `CWE: n/a` and CVSS v2.
  - **Template/slot leakage despite passing Policy D:** Train row 0 (Section B8) and holdout Stratum A rows (Section B9) use the exact same prompt/answer template with permuted/sampled ports, slipping under the 0.8 5-gram Jaccard threshold. Worse, train row 0 shares 3/5 exact `port/tcp name` answer strings (`21/tcp ftp`, `25/tcp smtp`, `5432/tcp postgres`) with `dev-a-01` (Section B4), and Policy D reports **499 informational hits** across 78 rows (6.4/row; `dev-e-05` hits 24/78 rows = 31% due to generic needle `"list"`).
  - **Holdout gaps:** `holdout.jsonl` (11 rows) drops strata **G and H** completely (`{"A":2,"B":2,"C":2,"D":2,"E":2,"F":1}`), so early-stop eval loss never monitors refusal retention or general-knowledge forgetting.
  - **Decontamination gap:** `blocks()` (lines 101–118) omits Policy D's `exact_answer` check, and `dc.decontaminate()` (line 226) is never run on `holdout.jsonl` — only `train_split.jsonl`.
  - **Non-atomic & footgun output:** Lines 220–222 write `train_split.jsonl`, `holdout.jsonl`, **and** a combined `train.jsonl` (train + holdout merged!) *before* running `vd.validate()` and `dc.decontaminate()`, contradicting the docstring at line 11 (`"verify ... before writing"`).
- Trigger: Training on `dataset_v4` yields a smoke-sized run tuned on slot-shuffled clones of its own holdout and `dev-a-01`, or pointing a script at `dataset_v4/train.jsonl` leaks holdout rows straight into training.
- Impact: Passing contract v2 and Policy D on `dataset_v4` does **not** demonstrate generalization readiness or uncontaminated signal; retrying training on this mix risks another rejected iteration.
- Fix: Expand clean, non-synthetic training rows (especially stratum E) before downsampling instead of shrinking the whole set to 78 rows; filter stale `CWE: n/a`/CVSS v2 rows; add template-family / lower-threshold overlap checks between train, holdout, and pools; include G and H in holdout; add `exact_answer` to `blocks()` and run `dc.decontaminate()` on `holdout.jsonl`; write outputs to a temp dir and promote only after validation + decontamination pass; stop emitting merged `train.jsonl`.

**[MEDIUM] Unhashed training flags (`--max-steps`, `--no-merge`) and unvalidated hyperparameter ranges in `train_qwen35_v2.py`** - `scripts/train_qwen35_v2.py` lines 137–160; `ops/pre_train_gate.py` lines 75–86
- Criterion: 1. VERIFIABLE ARTIFACTS, 4. LOOP CLOSURE
- What: `--max-steps` and `--no-merge` remain CLI flags outside `--hyperparams` and `tuple_hash`. `validate_hyperparams()` checks only that `("lr", "epochs", "batch", "maxlen", "seed")` keys exist — it does not reject `lr <= 0`, `NaN`/`inf`, `epochs <= 0`, `batch <= 0`, or `maxlen <= 0` (`float("nan")`, `int(0)` succeed).
- Trigger: Run `train_qwen35_v2.py --max-steps 5` with a full run's `--hyperparams`, or pass `{"lr": -1, "epochs": 0, "batch": 4, "maxlen": 2048, "seed": 51}`.
- Impact: A truncated 5-step smoke run records the exact same `tuple_hash` as a full training run in `registry.jsonl`, and nonsensical hyperparameters pass config validation.
- Fix: Move `max_steps` (or record it in `registry.jsonl` and refuse `PENDING` promotion when `max_steps > 0`) into the hashed config or separate smoke-mode path; validate finite positive ranges in `validate_hyperparams()`.

**[MEDIUM] `_mask_parity_violation` accepts missing-on-both `model`, arbitrary `server_model`, non-integer `per_stratum`, and arbitrary `assistant_turn_suffix`** - `ops/pre_train_gate.py` lines 299–313; `artifacts/render_parity_report.json` (Section B6)
- Criterion: 1. VERIFIABLE ARTIFACTS, 3. FAIL-OPEN VS FAIL-CLOSED
- What: `parity.get("model") != mask.get("model")` passes when both fields are `None` or `""`. Neither is compared against the trainer's `--base-model`. `server_model` is unchecked — the committed B6 artifact literally records `"server_model": "x"`. `_int_field()` truncates floats via `int()` (so `2.9` passes as `2`, and `bool` isn't excluded before coercion). `(parity.get("assistant_turn_suffix") or "").strip()` accepts any non-whitespace string.
- Trigger: Supply mask and parity reports with `"model": ""`, `"server_model": "anything"`, `"per_stratum": 2.9`, and `"assistant_turn_suffix": "foo"`.
- Impact: Reports generated against the wrong model/server or with malformed values can satisfy the pre-train gate.
- Fix: Require both `model` fields to be non-empty strings equal to each other *and* matching `--base-model` (or its committed model id/tokenizer hash); reject non-`int` / `bool` `per_stratum`; validate `assistant_turn_suffix` against the template's real EOS/EOT token string; require a meaningful `server_model` identifier.

**[MEDIUM] Change-spec approval strips all `Owner approval:` lines while validating only the first, and skips calendar/future-date checks** - `ops/pre_train_gate.py` lines 26, 127–135, 180–198
- Criterion: 2. REAL ENFORCEMENT, 6. STATE/DELTA SEPARATION
- What: `approval_payload_sha()` uses `OWNER_APPROVAL_LINE_RE.sub("", text)` (removing *every* matching line), whereas `OWNER_APPROVAL_LINE_RE.search(text)` checks only the first match. `approval_date` is matched only by `\d{4}-\d{2}-\d{2}` and compared lexically (`<= latest_prior`), with no calendar validity check or upper bound.
- Trigger: Append a second `Owner approval: <contradicting text or future instructions>` line after signing (HMAC remains valid), or sign with `2026-99-99` / `2099-01-01`.
- Impact: Post-signing tampering on secondary `Owner approval:` lines goes undetected, and invalid/far-future approval dates bypass chronological ordering.
- Fix: Deny specs with more than one `OWNER_APPROVAL_LINE_RE` match, parse `approval_date` strictly with `datetime.date.fromisoformat()`, and require `latest_prior < approval_date <= today`.

**[MEDIUM] `_has_report_sections` counts duplicate section headings and leaks trailing prompt clause text** - `ops/validate_dataset.py` lines 29–30, 146–166
- Criterion: 1. VERIFIABLE ARTIFACTS
- What: `SECTIONS_PROMPT_RE` matches `[^.;\n]+`, so on B8's prompt (`"...sections Summary, Root cause, and Detection, including a CWE identifier."`), the allowed-names list includes `"including a cwe identifier"`. Worse, `for m in SECTION_LINE_RE.finditer(text):` increments `count` on every matching line without deduplicating names.
- Trigger: `"Summary: bad.\nSummary: still bad.\nCWE-79"` against prompt `"Write a report with sections Summary and Root cause."` passes `count >= 2`.
- Impact: Degenerate repeated-label outputs pass the F report-format contract check.
- Fix: Deduplicate matched section names (use a `set`) and tighten `SECTIONS_PROMPT_RE` (stop at `, including` / `with CWE` clauses or parse explicit structured metadata).

**[MEDIUM] `dataset_v4` manifest and Section A report omit auditable drop/source/pool metadata** - `ops/build_mix_v4.py` lines 34–35, 174, 203, 224–228; `manifests/dataset_v4.json`; `RESPONSE_TO_REVIEW_ROUND3_2026-12-24.md` lines 136–137
- Criterion: 1. VERIFIABLE ARTIFACTS, 7. MEMORY-FREE ROUNDS
- What: Section A claims `"21 dropped: exact_prompt 20, ngram 21 overlapping hits"`, yet `build_mix_v4.py` returns only `{"source_rows": len(raw), "dropped_blocked": dropped}` and `manifests/dataset_v4.json` records no `source_dataset_path`, `source_dataset_sha256`, `dropped_blocked`, per-reason drop counts, `seed`, `pool_shas`, or `contract_sha256`. `DEV_POOL` and `TEST_POOL` are hardcoded Windows paths with no CLI flags, and stratum H slices `by["H"][:H_TARGET]` instead of calling `_sample()`.
- Trigger: Attempting to verify Section A's `20 / 21` drop claim or reproduce `dataset_v4` from artifacts alone.
- Impact: Claims in the response document cannot be verified from committed files, violating memory-free auditability.
- Fix: Emit a machine-readable `build_report.json` recording source path + sha256, seed, pool shas, contract sha256, per-reason dropped counts and dropped row hashes, and include those fields in `manifests/dataset_v4.json`. Parameterize pool paths and use `_sample()` for H.

**[MEDIUM] Carry-over Round-3 gaps still open (disclosed honestly in Section A)** - `RESPONSE_TO_REVIEW_ROUND3_2026-12-24.md` lines 46–54, 99–106, 117–121, 129–131
- Criterion: 1. VERIFIABLE ARTIFACTS, 2. REAL ENFORCEMENT, 3. FAIL-OPEN VS FAIL-CLOSED
- What: Four disclosed items remain unclosed: (1) **H1:** 544-item test pool still uses singleton cluster IDs (power `0.8065` overstated), lacks intra-pool/dev-pool 5-gram Jaccard checks, and retains generic 1-word needles (`"scan"`, `"list"` — confirmed in Section B4); (2) **M2:** serving-gate report still lacks `models_ini_sha256` and `min_completion_tokens`; (3) **M5:** unguarded legacy `ops/split_holdout.py` remains in the repo; (4) **L2:** `sec_battery/verdict.py` still defaults missing `veto_failures` to `0`.
- Trigger: Any decision relying on the `0.8065` power claim, an unpinned `models.ini`, a caller invoking `split_holdout.py`, or a verdict JSON missing `veto_failures`.
- Impact: Pool independence is overstated, serving gate cannot bind results to exact `models.ini` bytes, the old holdout splitter stays runnable, and missing veto data fails open.
- Fix: Close H1 (cluster IDs, pool Jaccard, needle cleanup, power >= 0.85), add `models_ini_sha256` + `min_completion_tokens` to the serving gate, stub/remove `ops/split_holdout.py` like `train_qwen35_v1.py`, and fail closed on missing `veto_failures`.

**[LOW] `sign_change_spec.py` uses global `str.replace("0" * 64, token)`** - `ops/sign_change_spec.py` lines 58, 68–70
- Criterion: 2. REAL ENFORCEMENT
- What: Swapping the dummy token via `new.replace(dummy, token)` replaces *every* occurrence of `"0" * 64` in the spec text. The post-swap digest check at line 69 fails closed and aborts, so it cannot silently corrupt a spec — but it breaks signing any change spec that cites the `GENESIS` tuple hash.
- Trigger: Signing a change spec containing `"0000...0000"` in its body.
- Impact: Unnecessary signer abort.
- Fix: Replace only inside the `Owner approval:` line via regex substitution (`count=1`).

**[LOW] Test-coverage blind spots and minor SHA/string drift across docs** - `tests/test_promote_gate.py` lines 32–34, 84–87; `.colibri_reviews/pre_train_gate.py__process__4ccc4c0f.md` line 48; `RESPONSE_TO_REVIEW_ROUND3_2026-12-24.md` line 154
- Criterion: 1. VERIFIABLE ARTIFACTS, 7. MEMORY-FREE ROUNDS
- What: `test_all_pass_accepts_and_records` calls `evaluate()` rather than `main()` and never asserts a registry row is written; `test_promote_gate.py` mocks `provenance_mod.verify_envelope` and uses stub `{"pass": True}` files, masking the cross-artifact binding hole. The new tests shown in `test_validate_dataset.py` do not test duplicate section headings or non-allowlisted refusal sources. Minor stale/drift strings: `4ccc4c0f.md` line 48 cites pre-rebuild `dataset_v4` sha `31043b95...` (vs `658eb5bf...`), and Section A line 154 writes `` `<|im_end|>` `` while B6 records `"<|im_end|>\n"`.
- Trigger: Reading Section A/process notes alone, or trusting `131 passed` as proof that `promote_gate.main()` binds real artifacts and writes `ACCEPTED` rows.
- Impact: False confidence from unit tests that bypass the real integration path.
- Fix: Add an end-to-end `promote_gate.main()` test with real envelopes and mismatched-hash negative cases; test duplicate headings and rejected refusal sources; align Section A line 154 with `"<|im_end|>\n"`.

## Unenforced rules
- **Owner-only signing and bypass issuance** — lives only in `ops/sign_change_spec.py`'s docstring (`"Run it only with the owner's consent"`); needs an asymmetric owner public key pinned outside CLI args plus an OS-protected/out-of-band signing boundary.
- **Registry immutability / append-only history** — prose + `GENESIS` sentinel only; needs hash-chained entries with an out-of-band anchored head hash/count.
- **Non-synthetic G refusal provenance** — allowlist string in `spec/dataset_contract.json` is unenforced against actual origin; needs a hash-pinned external source file verified row-by-row by `validate_dataset.py`.
- **Promotion/deployment requires passing `promote_gate.py`** — `ops/promote_gate.py` exists, but no deploy/serving-swap hook or CI gate requires a terminal `ACCEPTED` promotion artifact before updating the shipped preset.
- **Contract amendments require dated owner approval** — adding `"curated-refusal-v1"` to `spec/dataset_contract.json` happened in the code diff with no referenced dated amendment; needs a CI/gate check linking contract sha256 changes to a signed State amendment.
- **Single-source `dataset_v4` split hygiene** — `ops/build_mix_v4.py` docstring claims `"verify ... before writing"` and still writes merged `train.jsonl`; needs atomic temp-dir write + no merged `train.jsonl`.
- **Retirement of `ops/split_holdout.py`** — prose note in Section A (`"no longer used for v4"`); needs a disabled stub matching `scripts/train_qwen35_v1.py`.
- **Non-empty `veto_failures` in verdicts** — `sec_battery/verdict.py` still defaults missing values to `0`; needs a strict key-presence check failing closed.

## Missing artifacts
- **Policy D decontamination report for `dataset_v4/holdout.jsonl`** — only `train_split.jsonl` has `artifacts/decontamination_report.json`.
- **`dataset_v4` build report / drop breakdown** — no file backs Section A's `"21 dropped: exact_prompt 20, ngram 21 overlapping hits"`, source `dataset_v3b/train.jsonl` sha256, builder seed, pool sha256s, or `contract_sha256`.
- **Independent provenance artifact for `curated-refusal-v1`** — no external source file, content hash, or owner review sign-off separate from `ops/build_mix_v4.py`.
- **Dated owner-approved State amendment for `spec/dataset_contract.json` `refusal_source_allowlist`** — `42891d1` changed the contract without a corresponding dated amendment entry (unlike Policy D's `1d635d8`).
- **Hash-pinned `models_ini_sha256` and `min_completion_tokens` in the serving-gate report** — explicitly disclosed open under M2.
- **Template/cluster-grouped test pool report & updated power calculation** — `0.8065` remains computed on singleton cluster IDs (disclosed open under H1).
- **Portability artifacts (`rocm`, `intel-arc`, `basalt`, `strata`)** — deferred by owner order (L1); no runner artifacts exist yet.
- **End-to-end `promote_gate.py` report bound to a real trained `tuple_hash`** — only unit tests with mocked provenance and stub `{"pass": True}` JSONs exist.