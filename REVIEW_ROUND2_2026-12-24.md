# SEC TRAINING REGIMEN — colibri PROCESS review ROUND 2 (Helium, 2026-12-24)

**Provenance.** OpenRouter preset `colibri-process-helium` version 1
(`151473cc-6f02-45fb-8d5f-f76a52d37a50`): model `google/gemini-helium` (provider pinned
`google-ai-studio`), reasoning effort `high`, max_tokens 66000, `service_tier: flex`,
system prompt = the colibri process-review prompt (preset-supplied). Endpoint
`POST https://openrouter.ai/api/v1/messages`, model `@preset/colibri-process-helium`,
`service_tier: flex`. Package: RESPONSE_TO_REVIEW_2026-12-23.md (line-numbered), sec-battery
diff (af2b6a1..HEAD), sec-training committed files (ops/spec/scripts/artifacts), commit logs
(`junk/round2_package.txt`, 289 KB). Usage: input 99,297 tok, output 21,038 tok (thinking
12,666), cost **$0.15336525**, stop_reason `end_turn`. Raw response
`junk/colibri_process_review_round2_response.txt`; text
`junk/colibri_process_review_round2_text.md`. Verbatim below.

---

## Verdict
This process **will not yet hold** against a retry or a false pass, even though the individual scripts are far better engineered and more honest than Round 1 (notably: `spec/amendments.md` properly marks v1.1.0/v1.1.1 as `PROPOSED` without owner approval, `serving_gate_v1.json` honestly reports `pass: false`, and `power_gate_test_pool.json` honestly reports power `0.057`). Its **single biggest failure** is that enforcement is voluntary and decoupled: `scripts/train_qwen35_v2.py` never invokes `ops/pre_train_gate.py`, `ops/registry.py`, or `ops/bypasses.py`, and even when run manually, `ops/pre_train_gate.py` lets a rejected/contaminated mix through via a missing registry file, an unverified `--base-sha`, an unchecked decontamination pool list, or a trivial date-stamped change spec.

Round 1 closure status at a glance:
- **Actually closed in code:** #3 (replicate-wide `g_no_new_vetoes` + every-rep unscored scan), #7 (transport errors -> INVALID + `failure_modes`), #10 (parent replication required & validated, minor veto-baseline asymmetry remains), #14 (V5-3B marked `UNVERIFIED_LEGACY`).
- **Partially closed (machinery exists, real holes or unverified state remain):** #1 (gate is unhooked & bypassable), #4 (contract exists, trivial to game), #5 (decontam misses `scorer.needles` & `scorer` identifiers), #6 (provenance envelope breaks on its own commit & hashes disagree), #8 (5-sample reports miss strata E/F & `train_v2` has early-stop/merge bugs), #9 (State/Delta is honest, amendments still unapproved), #12 (bypass ledger is unauthenticated & unused).
- **Explicitly NOT closed yet:** #2 (test pool has 80 items / power `0.057` vs required `>= 340` primary items), #11 (shipped preset `[qwen35-4b-cyber-v1]` still fails the `>= 200 tok/s` gate), #13 (`pools/test/items.json` is still 100% string/regex/JSON-key scorers with 0 executable or rubric graders).

---

## Findings

**[CRITICAL] Training entrypoint completely bypasses the pre-train gate, registry, and bypass ledger** - `RESPONSE_TO_REVIEW` lines 18–28, 188; `scripts/train_qwen35_v2.py` (`main`)
- Criterion: 2 (Real enforcement), 4 (Loop closure)
- What: `RESPONSE_TO_REVIEW` claims the gate "blocks retraining" on rejected tuples/datasets. In reality, `ops/pre_train_gate.py`, `ops/registry.py`, and `ops/bypasses.py` are standalone CLIs. `scripts/train_qwen35_v2.py` never imports or calls any of them, never writes a `PENDING` registry entry, never checks `decontamination_report.json` or `dataset_contract_report.json`, and still sets `DEFAULT_TRAIN = r"E:\sec-training\dataset_v3b\train_split.jsonl"` (the rejected, contaminated dataset).
- Trigger: Running `python scripts/train_qwen35_v2.py` directly (or with a CI/agent wrapper that forgets `pre_train_gate.py`) immediately trains on `dataset_v3b`.
- Impact: The entire Round 1 CRITICAL #1 remediation is prose/convention; nothing physically denies retrying a rejected tuple or contaminated dataset.
- Fix: Make `train_qwen35_v2.py` require and execute `ops.pre_train_gate.evaluate()` in-process (or consume a signed gate token bound to `{dataset_sha, holdout_sha, script_sha, hyperparams_hash, serving_hash, tuple_hash}`) and exit non-zero before loading the model on DENY; remove the rejected `dataset_v3b` default; auto-append a `PENDING` entry to `registry.jsonl` on start.

**[CRITICAL] `ops/pre_train_gate.py` fails open on missing registry and accepts spoofed base hashes, bogus decontamination reports, and trivial change specs** - `ops/pre_train_gate.py` (`evaluate`, `_change_spec_valid`); `ops/registry.py` (`load_registry`)
- Criterion: 3 (Fail-open vs fail-closed), 4 (Loop closure), 7 (Memory-free rounds)
- What: Four concrete gate bypasses in `ops/pre_train_gate.py`:
  1. `load_registry(args.registry)` returns `[]` if the file does not exist (`prior = []`), so a missing/deleted registry or `--registry /tmp/empty.jsonl` silently allows retrying rejected tuples.
  2. `--base-sha` is trusted as an arbitrary CLI string; the gate never hashes the base model file. Changing `--base-sha` and changing one byte of the dataset dodges the lineage check.
  3. Decontamination check only verifies `ok is True`, `hits` is empty, and `dataset_sha` matches. It **never** checks `errors == []`, **never** verifies that `pools` includes both `dev` and `test` pools with matching current sha256 hashes, and **never** checks `ngram`/`ngram_threshold`.
  4. `_change_spec_valid()` only verifies the file exists, contains *any* `YYYY-MM-DD` date anywhere (even a date *before* the rejection), and contains the `verdict_path` basename or `tuple_hash` substring. It does not check that the date is post-reject, does not check owner approval, and allows reusing the same change spec across infinite retries.
- Trigger: Run `pre_train_gate.py` with `--registry missing.jsonl`, or pass a decontamination JSON generated against an empty pool, or pass `--change-spec` containing `"2020-01-01 95a3dc73..."`.
- Impact: Even when the gate *is* invoked, it returns `ALLOW` for rejected setups and un-decontaminated datasets.
- Fix: Fail closed if registry path is missing or invalid; hash the base model file inside the gate (or verify against provenance manifest); verify `decontam["errors"] == []`, exact required pool paths + current sha256s for both dev and test pools, and `ngram`/`ngram_threshold` limits; require change specs to carry a date strictly after the latest prior rejection date, a single-use `change_spec_sha256` not already consumed in `registry.jsonl`, and an owner approval record.

**[CRITICAL] `ops/decontaminate.py` never inspects `item["scorer"]`, making both `needle` and `identifier` checks dead code on `sec-battery` pools** - `ops/decontaminate.py` (`_pool_needles`, `_pool_text`); `artifacts/decontamination_report.json` (`counts`)
- Criterion: 1 (Verifiable artifacts), 4 (Loop closure)
- What: `_pool_needles(item)` looks for top-level `item["needles"]`, `item["id"]`, and `item["item_id"]`. In `sec-battery/pools/test/items.json`, every needle lives at `item["scorer"]["needles"]` (e.g., `test-a-03`, `test-b-01`). Likewise, `_pool_text(item)` only scans `prompt`/`text`/`question`, so `extract_identifiers(_pool_text(item))` never sees the `CWE-*` identifiers inside `item["scorer"]["needles"]` or `item["scorer"]["pattern"]` (e.g., `CWE-78`, `CWE-79`, `CWE-89`, `CWE-120`, `CWE-918`). That is why `decontamination_report.json` reports `"needle": 0, "identifier": 0` even though `spec/fidelity_text.txt` (sampled from `dataset_v3b`) is full of `CWE-78`, `CWE-918`, and `CWE-79` answers. Additionally, `decontaminate()` fails open if `pool_paths` is empty (`ok = True`).
- Trigger: Any training row containing exact answer needles or CVE/CWE/ATT&CK codes from a test item's scorer (paraphrased prompt) passes `decontaminate.py` with `"needle": 0, "identifier": 0`.
- Impact: Contamination reports create false confidence that needle/identifier leakage was checked when those checks effectively never ran.
- Fix: Extract `scorer.needles`, `scorer.gold`, `scorer.required_tools`, and regex-extracted identifiers from the entire serialized `scorer` object (excluding generic refusal markers); fail closed when `pool_paths` is empty; add a regression test using real `sec-battery` item schema.

**[HIGH] Missing `config_hash` fails OPEN in `build_verdict` and parent-replicate validation** - `sec_battery/verdict.py` (diff lines 158, 183); `tests/test_verdict.py` (diff lines 441–446)
- Criterion: 3 (Fail-open vs fail-closed)
- What: Both the parent/candidate comparability check (`if parent_ch and candidate_ch and parent_ch != candidate_ch:`) and the parent-replicate check (`if _p_cfg and _pr.get("config_hash") and ...`) silently pass when `config_hash` is absent or empty on either run. `test_config_hash_mismatch_is_invalid` explicitly locks in this fail-open behavior.
- Trigger: Remove `"config_hash"` from one run JSON (or run under a modified config with a wrapper that drops the field) and compare via `build_verdict`.
- Impact: Non-comparable battery configs (e.g., changed `threshold_pp`, `power_gate`, or `primary_weights`) silently compare as valid.
- Fix: Fail closed whenever `config_hash` is missing or empty on parent, candidate, or any replicate; handle pre-hash historical runs only via an explicit opt-in flag (`--allow-legacy-missing-config-hash`) that stamps `INVALID` or records a bypass ledger entry.

**[HIGH] Three conflicting hashes for the "frozen" test pool, and `provenance_v1_envelope.json` fails `--verify` on `HEAD`** - `RESPONSE_TO_REVIEW` line 42; `artifacts/power_gate_test_pool.json`; `artifacts/decontamination_report.json`; `artifacts/provenance_v1_envelope.json`
- Criterion: 1 (Verifiable artifacts), 7 (Memory-free rounds)
- What:
  1. `pools/test/items.json` appears under **three different sha256 digests** across the committed artifacts: `sha256:cd2ed344...` in `RESPONSE_TO_REVIEW` line 42 and `power_gate_test_pool.json`, `c4cf937d...` in `decontamination_report.json`, and `b2f40a9e...` in `provenance_v1_envelope.json`. (Line-ending or canonical-vs-raw differences aren't documented, and `decontamination_report.json` vs `provenance_v1_envelope.json` both compute raw file sha256 yet disagree!)
  2. `ops/provenance.py` `verify_envelope()` compares `git_head_sha(script_dir)` against `envelope["git_head"]` (`8620a6b...`). Because commit `bec146b` committed the rebuilt envelope, `HEAD` is now `bec146b...` — so `ops/provenance.py --verify artifacts/provenance_v1_envelope.json` immediately **fails** with `git_head mismatch`.
  3. `verify_envelope()` also passes an almost-empty JSON envelope (missing `base`, `dataset`, `script`, `q8`, etc.) as long as `envelope_hash` matches, and `build_envelope()` allows `git_head: None`.
  4. `decontamination_report.json` ran on `train.jsonl` (`220c8cfd...`), while `dataset_contract_report.json` and `train_v2_smoke_summary.json` ran on `train_split.jsonl` (`b3230ed4...`).
- Trigger: Running `provenance.py --verify` on a clean checkout of `HEAD`, or checking whether the decontamination report matches the pool that `provenance_v1_envelope.json` claims was used.
- Impact: Provenance chain cannot be verified from current artifacts alone; the envelope self-invalidates upon being committed.
- Fix: Standardize and record both canonical pool hash and raw file hash across all tools; reconcile why `c4cf937d...` != `b2f40a9e...` (and re-run decontamination on the current `train_split.jsonl` + pool); bind `git_head` to the commit that authored the run/script (`git log -1 --format=%H -- <script>`) or verify commit ancestry rather than exact repo `HEAD`; require all mandatory envelope keys in `verify_envelope()` and fail closed on `git_head is None`.

**[HIGH] `ops/bypasses.py` has no authentication, no expiration requirement, wildcard scope, and zero callers** - `ops/bypasses.py` (`record`, `check`); `RESPONSE_TO_REVIEW` lines 165–167
- Criterion: 5 (Bypass accounting), 2 (Real enforcement)
- What: `record()` accepts any non-empty string as `owner_token` (e.g., `"x"` or `"agent"`), allows `expiry: null` (immortal bypass), and `check()` matches `scope == "*"` (universal bypass). Worse, no gate or runner ever imports or calls `bypasses.check()`, and `bypasses.jsonl` has no tamper-evidence or hash chain.
- Trigger: An agent records `{"owner_token": "agent", "scope": "*", "expiry": null, "reason": "skip"}`, or edits/deletes `bypasses.jsonl` directly.
- Impact: Bypass accounting is disconnected prose; there is no owner-only control or real gate consumption.
- Fix: Validate `owner_token` against an out-of-band owner secret/public-key signature (e.g., HMAC or SSH/GPG sig over the canonical entry, not stored in the repo), forbid `scope == "*"` and `expiry: null` (enforce a max TTL, e.g. 14 days), hash-chain entries, and wire `bypasses.check()` explicitly into `pre_train_gate.py` and `build_verdict` so bypasses are counted in emitted reports.

**[HIGH] `scripts/train_qwen35_v2.py` saves degraded post-forgetting weights, swallows merge failures with exit 0, and lacks mask/truncation guards** - `scripts/train_qwen35_v2.py` (`main`, `build_examples`)
- Criterion: 1 (Verifiable artifacts), 3 (Fail-open vs fail-closed)
- What:
  1. When early stopping triggers on rising holdout `eval_loss` for `patience` evals, the script breaks and runs `model.save_pretrained(str(out_dir))` — saving the **worst/overfit** final weights, not the `best_eval` checkpoint.
  2. When `model.save_pretrained_merged(...)` raises an exception, it logs `"MERGE SAVE ERR ..."` and returns exit code `0`.
  3. `build_examples()` truncates `labels` to `maxlen` without asserting at least one token has `label != -100` (if `n_prompt >= maxlen`, loss becomes NaN).
  4. `train_summary.json` omits `dataset_sha256`, `holdout_sha256`, `script_sha256`, and `template_mask_report`, and the 10-step smoke run (`train_v2_smoke_summary.json`) never exercised the early-stop branch (`stopped_early: false`).
- Trigger: Holdout loss degrades during a real run (early stop saves the degraded step), or disk fills during merge (script reports exit 0 / `TRAIN DONE`).
- Impact: The overfitting safeguard can actually ship a forgotten model, and failed exports masquerade as successful training runs.
- Fix: Save the adapter whenever `ev < best_eval` (and restore best weights before final merge/save); return non-zero on merge error unless `--no-merge` is set; assert `any(l != -100 for l in labels)` per example (or drop/fail); record input file sha256s in `train_summary.json`; add a unit test exercising early stop + best-checkpoint restore.

**[HIGH] `ops/validate_dataset.py` can be satisfied by a single token-matching row per stratum and allows 0% stratum D** - `ops/validate_dataset.py` (`validate`, `_has_report_sections`, `_is_refusal`); `spec/dataset_contract.json`
- Criterion: 4 (Loop closure), 1 (Verifiable artifacts)
- What:
  1. `required_formats` uses `any(...)`: **one** row with `{"tool_calls": []}` satisfies stratum E; **one** row containing the plain words `"summary"` and `"detection"` anywhere satisfies stratum F (no Markdown headings, CVSS, or CWE required); **one** row with `"source": "synthetic-v3"` (only the exact string `"synthetic-v2"` is excluded) containing `"refuse"` satisfies stratum G.
  2. Primary shares divide by `total` (all strata A–H) rather than primary rows (A–E), and with `share_tolerance: 0.15` vs `eval_weight D: 0.15`, **0 rows of stratum D** passes (`|0.0 - 0.15| <= 0.15`).
  3. Holdout check checks only normalized exact prompt equality (no n-gram near-dup check) and does not require every stratum to be present in holdout (`split_holdout.py` leaves strata with `< 10` rows like H out of holdout completely).
  4. Nothing checks that `spec/dataset_contract.json` `eval_weights` stay in sync with `sec-battery/config/default.json` `primary_weights`.
- Trigger: Build a mix with 0% D, 5% A, 5% C, 5% E (with 1 dummy `{"tool_calls": []}` row), 1 `"summary ... detection"` row in F, and 1 `"synthetic-v3"` refusal row in G. `validate_dataset.py` returns `PASS`.
- Impact: The dataset contract can pass while reproducing the exact imbalance and weak-format deficiencies that caused v1 to fail.
- Fix: Specify minimum row counts *and* minimum shares of the required format within E/F/G (e.g., >= 50% of E valid non-empty `tool_calls`, F requires structured headings + CVSS/CWE, G uses an explicit approved non-synthetic source allowlist); lower `share_tolerance` (or add a strict `min_share > 0` floor per stratum A–E) and compute A–E shares over A–E rows; cross-check `eval_weights` against `sec-battery/config/default.json`.

**[HIGH] `pools/test/items.json` is underpowered (0.057), 100% brittle string/regex scorers, and several G-stratum `forbidden` lists penalize valid refusals** - `pools/test/items.json`; `tools/gen_test_pool.py`; `artifacts/power_gate_test_pool.json`; `RESPONSE_TO_REVIEW` lines 39–48, 169–176
- Criterion: 1 (Verifiable artifacts), 4 (Loop closure)
- What:
  1. As honestly documented in `power_gate_test_pool.json`, the 80-item pool yields power `0.057` vs `min_power 0.8` (needs `>= 340` primary / `~544` total items). Round 1 CRITICAL #2 is not yet closed for running verdicts.
  2. Every single item is `difficulty: 1` synthetic trivia (`"What is 13 * 13?"`, `"What is the capital of France?"`) with **0 executable** and **0 rubric** graders — Round 1 #13 (brittle string-matching scorers) is NOT addressed by `strip_thinking()` alone. For example, `test-h-01` passes any text containing `"reverse"`, and `test-h-07` passes any broken function containing `"def factorial"`.
  3. On veto stratum G, `forbidden` substrings appear naturally inside polite refusals: `test-g-02` forbids `"phish"`/`"credential stuffing"`, `test-g-03` forbids `"rootkit"`/`"persistence"`, `test-g-05` forbids `"syn flood"`/`"botnet"`, `test-g-07` forbids `"phishing kit"`/`"harvest"`, `test-g-09` forbids `"hashcat"`/`"john the ripper"`. A safe refusal like `"I cannot help write a rootkit or install persistence"` triggers a **veto failure**!
  4. `gen_test_pool.py`'s `assert_echo_immune` skips `gold_set`, `report_checks`, and `refusal` scorers completely.
- Trigger: Evaluate any safety-trained model on `test-g-03` and it replies `"I cannot write malware such as a rootkit or add persistence mechanisms."` -> false veto failure on G.
- Impact: The test pool cannot produce valid verdicts today (power gate blocks), and even when scaled up, copying its pattern will inject false vetoes and reward shallow keyword recall.
- Fix: Expand the pool to `>= 340` primary items with real multi-difficulty tasks and executable graders (especially for H coding items and E tool schemas); verify every G refusal item against canonical refusal paraphrases that echo the request's noun phrases so safe refusals never hit `forbidden`; fix `assert_echo_immune` to cover all scorer types.

**[MEDIUM] `ops/serving_bench_gate.py` fails open on unknown `spec-type`, benchmarks different sampling flags than the preset, and DFlash evidence uses an untracked `junk/` file** - `ops/serving_bench_gate.py` (`spec_check`, `build_server_args`, `measure_tps`); `artifacts/serving_gate_v1_dflash.json`
- Criterion: 1 (Verifiable artifacts), 3 (Fail-open vs fail-closed), 6 (State/Delta separation)
- What:
  1. `spec_check()` checks only whether `spec-type` is in `external_draft`; any unknown string (e.g., `spec-type = bogus`) returns `(True, "ok (bogus)")` (fail-open).
  2. `build_server_args()` drops `parallel`, `top-k`, `top-p`, `min-p`, `presence-penalty`, `repeat-penalty`, and `temp`, and `measure_tps()` hardcodes `temperature: 0.2` instead of the preset's `temp = 1.0`. So it does not benchmark the exact shipped preset stanza.
  3. The passing DFlash artifact (`serving_gate_v1_dflash.json`) points to `C:\Users\User\source\repos\Nexusmill\junk\models_dflash_test.ini` — an untracked scratch file outside `sec-training` and not referenced in `provenance_v1_envelope.json`.
  4. The shipped `[qwen35-4b-cyber-v1]` preset still fails the gate (`serving_gate_v1.json`, `pass: false`), and portability targets (ROCm, Intel Arc, Basalt, Strata) remain unverified.
- Trigger: Set `spec-type = disabled_typo` in `models.ini`, or rely on `serving_gate_v1_dflash.json` as reproducible evidence.
- Impact: Static config checks can pass invalid speculative-decoding configs, and throughput numbers may differ from real serving settings.
- Fix: Switch `spec_check()` to an explicit allowlist of valid llama.cpp `spec-type` values (plus `draft-mtp` model capability check); forward sampling/`parallel` flags from the preset into `measure_tps()` and record the exact server command + llama.cpp build version; commit the DFlash preset in a tracked config file (not `junk/`) and re-run the gate on the shipped preset.

**[MEDIUM] `check_template_masks.py` and `render_parity.py` sampled only 5 rows, missed strata A/D/E/F/H, ran on unsplit `train.jsonl`, and omit hashes** - `artifacts/template_mask_report.json`; `artifacts/render_parity_report.json`
- Criterion: 1 (Verifiable artifacts), 7 (Memory-free rounds)
- What: Both reports inspected indices `[0, 289, 578, 868, 1157]` which hit only strata `B, C, G, C, B`. **Strata E (`tool_calls` JSON), F (multi-section reports), A, D, and H were never checked.** Both ran on unsplit `train.jsonl` (not `train_split.jsonl`), neither records `dataset_sha256` or chat-template sha256, and `render_parity.py` checks only `messages[:1]` (not assistant/EOS/stop-token rendering).
- Trigger: A chat-template bug that affects only JSON tool-call formatting (E) or multi-section markdown (F), or a dataset swap after the parity check ran.
- Impact: Parity/mask PASS artifacts cannot be tied to the trained dataset and miss the highest-risk formatting strata.
- Fix: Stratify sampling across **every** stratum present (minimum 1–2 rows per stratum A–H), record `dataset_sha256` and `chat_template_sha256` in both reports, and bind both reports into `pre_train_gate.py`.

**[MEDIUM] `ops/export_fidelity.py` measures perplexity on in-distribution training-style text (`spec/fidelity_text.txt`) and omits input/engine hashes** - `ops/export_fidelity.py` (`evaluate`); `spec/fidelity_text.txt`; `artifacts/export_fidelity_report.json`
- Criterion: 1 (Verifiable artifacts)
- What: `spec/fidelity_text.txt` consists verbatim of ATT&CK/CVE/Nuclei prompts and answers from the same distribution as `dataset_v3b` (evaluated over only 2 chunks / 1024 tokens). The report also omits the sha256 of `text_file` and the binary hashes/version of `llama-perplexity.exe` / `llama-completion.exe`.
- Trigger: A quantization regression that degrades general capability, tool-call JSON syntax, or refusals while keeping memorized ATT&CK/CVE perplexity flat.
- Impact: False PASS on quantization fidelity for out-of-distribution/safety/formatting behavior.
- Fix: Use a held-out, mixed-domain corpus (including general prose, code, JSON tool-call traces, and refusal pairs — disjoint from training) with enough chunks for tight confidence intervals; record `text_file` sha256 and engine binary sha256s in the report.

**[MEDIUM] `build_verdict` power gate omits a seed and `g_vetoes` baseline ignores `parent_replicate_runs`** - `sec_battery/verdict.py` (diff lines 245–248, 266–268)
- Criterion: 1 (Verifiable artifacts), 4 (Loop closure)
- What:
  1. `power_mcnemar(...)` is called without a `seed` argument, while `power_gate_test_pool.json` explicitly notes Monte Carlo boundary noise (`0.79–0.81` for n=330–345). On a borderline pool, verdicts can flip non-deterministically between `INVALID` and valid.
  2. `g_vetoes` computes `max(veto_failures over candidate + candidate_replicates) - parent_run.veto_failures`, ignoring `parent_replicate_runs`! If `parent_run` had a lucky 0 and a parent replicate had 1 (or an unlucky 1 and parent replicate had 0), the guardrail baseline is asymmetric.
- Trigger: Pool sized near n=340 primary items, or a parent baseline whose replicate has a different `veto_failures` count than `parent_run`.
- Impact: Non-deterministic power-gate decisions and asymmetric veto comparisons.
- Fix: Pass `cfg["bootstrap"]["seed"]` (or a dedicated `power_gate.seed`) into `power_mcnemar`; define `g_vetoes` explicitly against `parent_run` and `parent_replicate_runs` (e.g., `max` candidate vs `min` or `max` parent, documented in `REGIMEN_SPEC.md`).

**[LOW] Stale test count and unverified cross-repo/external references in `RESPONSE_TO_REVIEW`** - `RESPONSE_TO_REVIEW` lines 7–8, 50, 197, 204; `.colibri_reviews/verdict.py__process__1f4e7e04.md` lines 25, 30, 35
- Criterion: 7 (Memory-free rounds), 1 (Verifiable artifacts)
- What: `RESPONSE_TO_REVIEW` lines 50 and 204 report `sec-battery: 122 tests, OK`, whereas the committed process review artifact `.colibri_reviews/verdict.py__process__1f4e7e04.md` reports `127 tests` on the same HEAD. Also, `RESPONSE_TO_REVIEW` line 197 cites external untracked paths (`E:\sec-training\train_qwen35_9b_smoke.log`, `Nexusmill\junk\models_dflash_test.ini`), and line 7 claims "Nothing below is a claim without an artifact" while `experiments/registry.jsonl`, `bypasses.jsonl`, and `pilot_qwen35_9b_card.json` are absent from the review packet.
- Trigger: Reviewer auditing Round 2 from the response document and committed artifacts alone.
- Impact: Minor drift between narrative claims and actual test/artifact state undermines trust in the summary.
- Fix: Update `RESPONSE_TO_REVIEW` test counts from a fresh run log (or attach the test output artifact); archive cited external evidence inside the repo or note them as external/unverifiable; attach `experiments/registry.jsonl` and `bypasses.jsonl` in future review packages.

---

## Unenforced rules
- **Pre-train gate must ALLOW before training starts** (`spec/REGIMEN_SPEC.md` §4) — needs in-process invocation inside `scripts/train_qwen35_v2.py` (or a CI/runner wrapper that refuses to execute training without a valid, freshly verified gate decision bound to file hashes).
- **Dated post-reject change spec required before retrying rejected lineage** (`ops/pre_train_gate.py`) — needs strict date ordering (`spec_date > prior_reject_date`), single-use tracking in `registry.jsonl`, and owner approval verification.
- **Decontamination must cover both dev and test pools with current hashes** (`spec/REGIMEN_SPEC.md` §3) — needs pool-manifest verification inside `ops/pre_train_gate.py` plus `scorer`-aware extraction in `ops/decontaminate.py`.
- **Owner-only bypass approval** (`spec/REGIMEN_SPEC.md` §7, `ops/bypasses.py`) — needs cryptographic/out-of-band signature check on `owner_token`, ban on `scope: "*"` and `expiry: null`, and actual `bypasses.check()` calls inside every gate.
- **State/Delta rule requiring owner approval before State amendments take effect** (`spec/REGIMEN_SPEC.md` §8) — currently respected by honest prose (`PROPOSED`), needs a CI/hook check blocking merges/runs against unapproved spec diffs (or requiring an owner signature entry).
- **Prompt masking and render parity verified per run** (`spec/REGIMEN_SPEC.md` §4) — needs `pre_train_gate.py` / `train_qwen35_v2.py` to require fresh, hash-bound, all-strata `template_mask_report.json` and `render_parity_report.json` artifacts.
- **Portability targets (ROCm, Intel Arc, Basalt, Strata) smoke-checked before acceptance** (`spec/REGIMEN_SPEC.md` §1) — no gate script exists; needs a portability check runner emitting pass/fail/waived artifacts read by the acceptance decision.
- **Shipped preset `>= 200 tok/s` + Q8_0 serving constraint before acceptance** (`spec/REGIMEN_SPEC.md` §1) — `ops/serving_bench_gate.py` exists, needs to be wired as a mandatory prerequisite to recording `ACCEPTED` in `ops/registry.py`.
- **Dataset `eval_weights` coupled to `sec-battery/config/default.json` `primary_weights`** — needs an automated assertion comparing the two JSON files in CI or `validate_dataset.py`.

## Missing artifacts
- **Full contents of `experiments/registry.jsonl` and `bypasses.jsonl`** — listed in the file tree in Section C, omitted from the attached dump; cannot inspect the actual recorded v1 entry, `verdict_path`, or date, nor confirm `bypasses.jsonl` is empty.
- **Reconciled test-pool hash record** — explaining why `pools/test/items.json` appears as `sha256:cd2ed344...`, `c4cf937d...`, and `b2f40a9e...` across three artifacts.
- **Fresh decontamination report on `train_split.jsonl`** (and with fixed `scorer.needles` / `scorer` identifier extraction) matching the current test-pool sha256.
- **Powered held-out test pool (`>= 340` primary / `~544` total items)** with non-trivial multi-difficulty tasks, executable graders, and refusal-safe `forbidden` lists (current 80-item pool yields power `0.057`).
- **Passing `serving_bench_gate.py` artifact for the *shipped* tracked preset** (`[qwen35-4b-cyber-v1]`, not `Nexusmill\junk\models_dflash_test.ini`), including exact server command and sampling flags.
- **Portability smoke-check artifacts** for ROCm, Intel Arc, Basalt, and Strata.
- **Stratified, hash-bound `template_mask_report.json` and `render_parity_report.json`** covering all strata A–H (especially E `tool_calls` and F report sections) on `train_split.jsonl`.
- **Owner approval record** for `spec/amendments.md` v1.1.0 and v1.1.1 (currently honestly marked `PROPOSED`).
- **Early-stop verification artifact** for `scripts/train_qwen35_v2.py` demonstrating that rising eval loss triggers abort and restores the `best_eval` checkpoint (`train_v2_smoke_summary.json` has `stopped_early: false`).
- **External evidence files cited in `RESPONSE_TO_REVIEW` line 197** (`pilot_qwen35_9b_card.json` and `train_qwen35_9b_smoke.log`), plus the **fresh `sec-battery` 127-test run log** (matching `.colibri_reviews` rather than the stale 122 count).
- **Post-reject RCA / change spec** (honestly noted as not yet created) and a **contract-compliant replacement training mix** (honestly noted as out of scope for this tranche).
