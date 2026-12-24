# SEC TRAINING REGIMEN — colibri PROCESS review ROUND 3 (Helium, 2026-12-24)

**Provenance.** OpenRouter preset `colibri-process-helium` version 1
(`151473cc-6f02-45fb-8d5f-f76a52d37a50`): model `google/gemini-helium` (provider pinned
`google-ai-studio`), reasoning effort `high`, max_tokens 66000, `service_tier: flex`,
system prompt = the colibri process-review prompt (preset-supplied). Endpoint
`POST https://openrouter.ai/api/v1/messages`, model `@preset/colibri-process-helium`,
`service_tier: flex`. Package: `RESPONSE_TO_REVIEW_ROUND2_2026-12-24.md` (line-numbered),
sec-battery committed diff (c2f5ba7..4c07b05) + the uncommitted pool work, sec-training
committed files (ops/spec/scripts/artifacts/configs), commit logs
(`junk/round3_package.txt`, 397 KB). Usage: input 130,728 tok, output 30,472 tok (thinking
22,704), cost **$0.212316**, stop_reason `end_turn`. Raw response
`junk/colibri_process_review_round3_response.txt`; text
`junk/colibri_process_review_round3_text.md`. Verbatim below.

---

## Verdict
This round is markedly more honest than round 2 — `dataset_v3b` now honestly fails both contract and decontamination (catching 4 verbatim test-pool prompt copies), serving speed honestly fails (192.7 tok/s median, 0/4 pass), `bypasses.py` HMAC signing is real, `verdict.py` fixes (`config_hash` fail-closed, `power_gate.seed`, `g_vetoes` parent-replicate min baseline) are solid, and `amendments.md` properly marks v1.1.0–v1.2.0 `PROPOSED` — **yet the process still will not hold**: the single biggest failure is that `train_qwen35_v2.py` does not train with the `--hyperparams`, `--base-model`, or `--script` values that `pre_train_gate.py` hashes into `tuple_hash`, letting the exact same failing setup run under a spoofed tuple (while ungated `train_qwen35_v1.py`, an empty-file `--registry` bypass, and an `Owner approval:` regex that accepts `NOT YET GIVEN` leave multiple other doors open).

## Findings

**[CRITICAL] `train_qwen35_v2.py` decouples gate-hashed inputs from what actually trains** - `line 35` (`RESPONSE_TO_REVIEW_ROUND2` lines 52-60; `scripts/train_qwen35_v2.py` `main()`)
- Criterion: 2 (Real enforcement), 4 (Loop closure), 1 (Verifiable artifacts)
- What: Three arguments hashed into `tuple_hash` by `pre_train_gate.evaluate()` are not bound to execution:
  1. `--hyperparams` is required and hashed into `tuple_hash` and `registry.jsonl`, **never read** by the trainer; training uses `--lr`, `--epochs`, `--batch`, `--maxlen`, `--seed`, `--min-lr-ratio`, `--eval-every`, `--patience`, and hardcoded `r=16, lora_alpha=32, lora_dropout=0.05`.
  2. `--base-model` is hashed by the gate into `base_sha`, **never loaded** by the trainer; `FastLanguageModel.from_pretrained(model_name=args.model, ...)` loads the unchecked `--model` HF string (default `"unsloth/Qwen3.5-4B"`).
  3. `--script` is caller-overridable; the gate hashes `args.script`, whereas `train_summary.json` hashes `__file__`.
- Trigger: After a rejection, invoke `train_qwen35_v2.py` with `--hyperparams '{"seed": 999}'` (or a different local file for `--base-model`, or a dummy file for `--script`) while keeping `--lr 1e-4 --seed 51 --model unsloth/Qwen3.5-4B`. The gate computes a brand-new `tuple_hash`, prints `ALLOW`, and runs the exact rejected setup.
- Impact: Tuple-hash deduplication and lineage tracking are defeated by a single flag change, and `registry.jsonl` records fabricated hyperparameters/base/script hashes that do not describe the run.
- Fix: Parse all training hyperparameters exclusively from `--hyperparams` (remove competing CLI flags or fail closed on any disagreement), remove `--script` override and always hash `__file__`, and load model weights strictly from the local `--base-model` path hashed by the gate.

**[CRITICAL] `pre_train_gate.py` accepts `Owner approval: NOT YET GIVEN` / empty approval, and accepts an empty `--registry` file** - `line 36` (`RESPONSE_TO_REVIEW_ROUND2` lines 64-65, 70-72; `ops/pre_train_gate.py` `_change_spec_violation`, `evaluate`)
- Criterion: 2 (Real enforcement), 3 (Fail-open vs fail-closed), 4 (Loop closure), 5 (Bypass accounting)
- What:
  1. `OWNER_APPROVAL_RE = re.compile(r"(?im)^\s*[\*_#>\-]*\s*owner approval\s*[\*_]*\s*:")` checks only the label prefix, not its value. `Owner approval: NOT YET GIVEN`, `Owner approval: PROPOSED`, `Owner approval: DENIED`, and bare `Owner approval:` all PASS (including `spec/amendments.md`'s own unapproved header lines).
  2. `DATE_RE.findall(text)` accepts any `YYYY-MM-DD` anywhere in the file (e.g., `2099-01-01` in prose), disconnected from any approval line and unchecked against today's date.
  3. **Claim-vs-code mismatch:** Response lines 64–65 claim "`--registry` cannot be an empty/missing file to bypass lineage." `evaluate()` only checks `if not rp.is_file():` — a 0-byte file (`touch empty.jsonl`) passes `is_file()`, `load_registry()` returns `[]`, and `prior` is empty, bypassing all lineage checks.
- Trigger: (a) Pass `--registry /tmp/empty.jsonl` (0 bytes) to retry a rejected tuple without a change spec — gate returns `ALLOW`. (b) Pass a markdown file containing `2026-12-25`, the prior `tuple_hash`, and `Owner approval: NOT YET GIVEN` — gate accepts it as owner-approved.
- Impact: Both the retry lock and the owner-approval requirement can be satisfied by empty or negated claims.
- Fix: Fail closed on 0-byte/empty registries (require either the tracked repo registry path or a non-empty registry with a verified genesis entry); authenticate change-spec owner approvals via HMAC signature over `(change_spec_sha256, tuple_hash, date)` using the out-of-band `--owner-secret` (at minimum reject empty/`NOT YET GIVEN`/`PROPOSED`/`DENIED` values and bind the date to the signed approval record).

**[HIGH] 544-item test pool is uncommitted (breaking reproducibility) and inflates effective power with templated trivia in singleton clusters** - `line 43` (`RESPONSE_TO_REVIEW_ROUND2` lines 16-18, 104-107, 146-154, 229-238; `tools/gen_test_pool.py`; `artifacts/power_gate_test_pool.json`)
- Criterion: 1 (Verifiable artifacts), 7 (Memory-Free Rounds), 2 (Real enforcement)
- What:
  1. `pools/test/items.json`, `tools/gen_test_pool.py`, and `tests/test_gen_test_pool.py` are NOT committed in `sec-battery` (blocked by the commit gate's diff-scaled substance floor; honestly disclosed in lines 229–238), yet `power_gate_test_pool.json`, `decontamination_report.json`, and `provenance_v1_envelope.json` all pin sha256 `d4a9c6d0…`. A clean checkout cannot verify or reproduce any of those three artifacts.
  2. Every item gets a singleton cluster (`"cluster": "test-<s>-<nn>"`), masking heavy duplication/templating: `_c_items()` creates **14 templated copies of the same IDOR prompt** and **8 copies of the same mass-assignment prompt** (22/68 = 32% of stratum C from 2 templates), plus paired near-duplicates (SSRF, upload, MD5, brute-force, CORS, stack traces, open redirect); `_b_items()` repeats ~14 CWEs 2–4× (forward + inverse + snippet); `_d_items()` repeats timeout/dedupe/dictionary/new-coverage questions and uses generic 1-word needles (`"input"`, `"bytes"`, `"parse"`, `"stop"`, `"loop"`, `"next"`, `"crash"`, `"save"`, `"report"`). Achieved power 0.8065 (`n_sim=2000`, MC SE ≈ 0.009) sits <1σ above 0.80 even assuming independence that the pool violates.
  3. `check_items()` checks only exact lowercase prompt equality (no intra-pool or dev-pool near-duplicate check); `CODING_TASKS` mostly assert 1–2 fixed inputs (`is_prime(7) and not is_prime(9)`); `tests/test_gen_test_pool.py` exercises only 4 of the 30 executable graders.
- Trigger: Clone `sec-battery` at `4c07b05` and verify `provenance_v1_envelope.json` or run `pre_train_gate.py` -> missing/stale pool hash. On the pool itself, a candidate learning 2 C templates sweeps 22 items at once.
- Impact: Artifacts referencing the pool are non-reproducible from git, and the 0.8065 power claim overstates true sensitivity.
- Fix: Commit the pool (via an owner-approved gate rule for generated data files or generator + sha manifest); assign real shared `cluster` IDs by template/concept so power accounts for correlation; add intra-pool and dev-pool 5-gram Jaccard checks to `check_items()`; replace generic 1-word needles; strengthen and test all 30 executable graders; target a safer power margin (e.g. ≥ 0.85–0.90).

**[HIGH] Claim-vs-code mismatch in `ops/decontaminate.py`: scorer needles cover only 3 keys and drop 3-char needles** - `line 37` (`RESPONSE_TO_REVIEW_ROUND2` lines 82-85; `spec/REGIMEN_SPEC.md` §3; `ops/decontaminate.py` `_ANSWER_KEYS`, `_scorer_answer_strings`, `_pool_needles`)
- Criterion: 6 (State/Delta separation), 1 (Verifiable artifacts), 2 (Real enforcement)
- What: Response lines 83–85, `REGIMEN_SPEC.md` §3, and `amendments.md` v1.2.0 claim `_scorer_strings()` walks *every* string in `item["scorer"]` (including `forbidden`, `compliance_markers`, `required_sections`, `pattern`) except `refusal_markers`, with needles `>= 3` chars. The code does not:
  1. `_pool_needles()` calls `_scorer_answer_strings()`, which ONLY reads `_ANSWER_KEYS = ("needles", "gold", "required_tools")`; `forbidden`, `compliance_markers`, `required_sections`, and regex `pattern` are NOT checked as needles (`_scorer_strings` is only scanned for CVE/CWE/T-codes).
  2. `_pool_needles()` filters `len(n.strip()) >= 4`, not `>= 3`, silently dropping 3-character needles (`xss`, `rst`, `sql`, `401`, `403`, `404`, `429`, `ssh`, `dns`, etc.).
  3. `pre_train_gate.py` `_decontam_violation()` checks `report.get("hits")` is empty, without checking `report.get("hits_total") == 0` and all `counts == 0`.
- Trigger: Leak a scorer `forbidden` artifact (e.g., `hashcat -m 1000`), a regex `pattern` target, or a 3-char answer needle (`xss`, `403`) into training rows. `decontaminate.py` reports 0 needle hits for them despite State claiming they are blocked.
- Impact: State/Response overstate what the decontamination gate actually checks, and 3-char security terms pass silently.
- Fix: Either amend State §3 and Response (with owner approval) to document `_ANSWER_KEYS` + `>= 4` chars honestly, or update `_pool_needles()` to match State; also require `hits_total == 0` and `sum(counts.values()) == 0` in `_decontam_violation()`.

**[HIGH] Legacy ungated trainer `scripts/train_qwen35_v1.py` remains live with rejected `dataset_v3b` hardcoded** - `line 56` (`scripts/train_qwen35_v1.py`)
- Criterion: 2 (Real enforcement), 8 (Fast/Full integrity), 5 (Bypass accounting)
- What: Despite removing the `dataset_v3b` default from `train_qwen35_v2.py`, `scripts/train_qwen35_v1.py` remains committed and executable with `DATA = r"E:\sec-training\dataset_v3b\train.jsonl"`, zero gate check, zero registry entry, no early-stop restore, and swallowed merge errors.
- Trigger: Run `python scripts/train_qwen35_v1.py` — it immediately trains on the rejected, contaminated mix with no denial or record.
- Impact: A full-bypass path to the exact rejected v1 pipeline sits beside the gated v2 trainer.
- Fix: Archive or disable `scripts/train_qwen35_v1.py` (immediate non-zero exit pointing to `train_qwen35_v2.py`, preserving original bytes in git history).

**[HIGH] Claim-vs-code mismatch in `validate_dataset.py`: G `non_synthetic_refusal` is a prefix denylist, not an allowlist** - `line 137` (`spec/REGIMEN_SPEC.md` §2; `ops/validate_dataset.py` `validate()`)
- Criterion: 2 (Real enforcement), 6 (State/Delta separation), 4 (Loop closure)
- What: Both the Response (line 137) and `REGIMEN_SPEC.md` §2 claim G requires a `source` *"on the approved non-synthetic allowlist."* No allowlist exists in `spec/dataset_contract.json` or `ops/validate_dataset.py`; the code only checks `not src.startswith("synthetic")`.
- Trigger: Set `"source": "generated-refusals"` or `"source": "lab-v4"` on synthetic refusal rows. `validate_dataset.py` marks them valid `non_synthetic_refusal`.
- Impact: The non-synthetic refusal requirement is defeated by renaming `source`.
- Fix: Add an explicit `approved_refusal_sources` allowlist in `spec/dataset_contract.json` and check `src in approved_sources` (fail closed if missing or empty).

**[HIGH] Bypass accounting holes: bypass use omitted from `registry.jsonl`, tampered ledgers swallowed, CLI lacks `tuple_hash`, future-dated grants active immediately** - `line 40` (`RESPONSE_TO_REVIEW_ROUND2` lines 73-74, 118-124; `ops/pre_train_gate.py` `_active_bypass`, `evaluate`; `scripts/train_qwen35_v2.py`; `ops/bypasses.py`)
- Criterion: 5 (Bypass accounting), 3 (Fail-open vs fail-closed), 4 (Loop closure)
- What:
  1. When a bypass grants `ALLOW`, `train_qwen35_v2.py` does NOT persist `bypass_used` / `active_bypasses` into the `PENDING` entry in `registry.jsonl`.
  2. `_active_bypass()` catches every `Exception` and returns `[]` without recording any error in `report["checks"]`, silently hiding a corrupted/tampered ledger or invalid signature.
  3. `ops/bypasses.py record` CLI has no `--tuple-hash` flag, so CLI grants are always scope-wide and reusable across unlimited rejected tuples for up to 14 days (no single-use consumption).
  4. `ops/bypasses.py check` CLI accepts no `--subject`/`--tuple-hash`, so it silently skips tuple-bound entries.
  5. `check()` checks `expiry >= now` without checking `date <= now` — a future-dated entry is active immediately for longer than `max_ttl_days`.
- Trigger: Issue one CLI bypass for `pre_train_gate`, run 5 rejected tuples; all 5 pass with zero bypass mention in `registry.jsonl`. Or corrupt `bypasses.jsonl` and run the gate; no warning appears in the report.
- Impact: Bypass usage cannot be audited from the registry, scope-wide grants can be reused silently, and ledger tampering goes unreported.
- Fix: Record `bypass_used` (id + `entry_hash`) in `registry.jsonl`; surface ledger verification errors in `report["checks"]["bypass_ledger_error"]`; add `--tuple-hash` to `record` and `--subject` to `check` (preferring tuple-bound single-use grants for `pre_train_gate`); enforce `start <= now <= expiry` in `check()`.

**[HIGH] No post-training promotion gate closes the loop from serving/fidelity/provenance/verdict back to `registry.jsonl`** - `line 190` (`RESPONSE_TO_REVIEW_ROUND2` lines 190-215)
- Criterion: 4 (Loop closure), 2 (Real enforcement), 1 (Verifiable artifacts)
- What: `serving_bench_gate.py`, `export_fidelity.py`, `provenance.py --verify`, and `sec-battery compare` are standalone scripts. `train_qwen35_v2.py` writes `PENDING` on start and never updates `registry.jsonl` on completion/failure, and no gate enforces that `ACCEPTED` requires passing serving speed (currently FAIL), export fidelity, provenance, portability checks, and a non-legacy `IMPROVED` verdict.
- Trigger: A run finishes training and can be promoted/served in prose despite `serving_gate_v1.json` returning `pass: false` and zero portability checks existing.
- Impact: Only the pre-train half of the loop is enforced in code; the post-train half remains prose.
- Fix: Add `ops/promote_gate.py` that verifies `serving_bench_gate`, `export_fidelity`, `provenance --verify`, `verdict.json` (`IMPROVED`, `legacy_missing_config_hash: false`), and portability artifacts (or signed bypass), and appends the terminal `ACCEPTED`/`REJECTED`/`NO_CHANGE` record to `registry.jsonl`.

**[MEDIUM] Hybrid `provenance_v1_envelope.json` passes `--verify`, and doc/artifact hashes contradict each other** - `line 80` (`RESPONSE_TO_REVIEW_ROUND2` lines 40, 80, 105, 112, 124, 183, 229; `spec/amendments.md` v1.2.0; `artifacts/provenance_v1_envelope.json`)
- Criterion: 1 (Verifiable artifacts), 7 (Memory-Free Rounds), 6 (State/Delta separation)
- What:
  1. `provenance_v1_envelope.json` binds historical v1 training artifacts (`adapter`/`merged`/`bf16`/`q8`/`train.jsonl`/`train_qwen35_v1.py`) to *current* `models_ini` (DFlash `9647870a…`), *current* uncommitted 544-item `pool` (`d4a9c6d0…`), and *current* `battery_config` (`50ab6ac4…`). Honestly noted in `note`, but `VERIFY OK` seals a combination that never ran together.
  2. Internal mismatches across the response, spec, and artifacts:
     - Response line 80 cites v1 retry `tuple 7f0b730a…`; `artifacts/pre_train_gate_v1_retry_report.json` records `95a3dc730c45a05bfbe19139e1fca16081613d3bd5678d7477a3bc17a578c6ba`.
     - `spec/amendments.md` v1.2.0 §6 cites `envelope_hash 2ff2aa7d…`; `artifacts/provenance_v1_envelope.json` and Response line 112 record `6e989b3e…`.
     - `spec/amendments.md` v1.2.0 cites `spec/fidelity_text.txt (3,067 tokens, 4 chunks)`; Response lines 46 & 183 cite `2,204 tokens, 4 chunks`.
     - Response line 40 says `10 tests` in `tests/test_bypasses.py`; line 124 says `12 tests`.
     - Response line 105 says `pools/test/items.json` is `338,045 bytes`; line 229 & Section B2 say `338,047 bytes`.
- Trigger: A memory-free reviewer cross-checks cited hashes/counts in the response and `amendments.md` against the artifacts and hits immediate discrepancies.
- Impact: Erodes auditability from current artifacts alone.
- Fix: Add a machine-readable `"envelope_kind": "retrospective_partial"` field (or pin historical `a2b1bd96…` stanza and the committed 80-item pool revision) and fix every stale hash/count in `RESPONSE_TO_REVIEW_ROUND2` and `spec/amendments.md` (better: verify cited hashes via a test).

**[MEDIUM] Serving gate remains FAIL (median 192.7 tok/s) and its report omits model/`models.ini` sha256 and minimum completion tokens** - `line 164` (`ops/serving_bench_gate.py`; `artifacts/serving_gate_v1_repeats.json`; `configs/models_dflash.ini`)
- Criterion: 1 (Verifiable artifacts), 2 (Real enforcement), 6 (State/Delta separation)
- What: The >= 200 tok/s constraint is honestly recorded as FAIL (0/4 runs pass at `temp=1.0`). However, `serving_bench_gate.py` records file *paths* and `preset_config` without `model_sha256`, `models_ini_sha256`, or `stanza_sha256`; enforces no minimum `completion_tokens` (`serving_gate_v1_r2.json` stopped early at 257 tokens vs 1024 on other runs); and `configs/models_dflash.ini` uses preset name `[qwen35-4b-cyber-v1-dflash]` while the shipped `models.ini` uses `[qwen35-4b-cyber-v1]`.
- Trigger: Replace the GGUF file at the same path and reuse an old report, or accept a noisy tok/s measurement from a short early-EOS completion.
- Impact: Serving benchmark artifacts are not cryptographically bound to the artifact measured.
- Fix: Record `model_sha256`, `models_ini_sha256`, and `stanza_sha256`; enforce a minimum completion length (or `ignore_eos` during timing probe); align the preset name in `configs/models_dflash.ini`.

**[MEDIUM] `--allow-legacy-missing-config-hash` is unauthenticated, uncounted, and allows mixed hashed/unhashed comparisons** - `line 99` (`sec_battery/verdict.py` `@@ -178,12 +179,33 @@`; `sec_battery/cli.py`)
- Criterion: 5 (Bypass accounting), 3 (Fail-open vs fail-closed)
- What: Any caller can pass `--allow-legacy-missing-config-hash` with no owner auth, no reason, and no bypass ledger entry. When `parent` has a `config_hash` and `candidate` omits it, `_seen_ch` contains only 1 hash, so no mismatch fires and the mixed comparison is permitted (`rc=0`, can emit `IMPROVED`).
- Trigger: Run `sec-battery compare --parent modern.json --candidate unhashed.json --allow-legacy-missing-config-hash`.
- Impact: Opens an uncounted escape hatch around config-hash comparability.
- Fix: Forbid mixed hashed/unhashed comparisons under the flag (only allow when *every* run lacks `config_hash`), and block `IMPROVED` whenever `legacy_missing_config_hash` is true unless accompanied by a signed bypass.

**[MEDIUM] `_mask_parity_violation` omits model/server binding and minimum `per_stratum`** - `line 75` (`ops/pre_train_gate.py` `_mask_parity_violation`, `_dataset_strata`; `artifacts/render_parity_report.json`)
- Criterion: 1 (Verifiable artifacts), 4 (Loop closure)
- What: `_mask_parity_violation()` never checks `mask["model"] == parity["model"]`, `per_stratum >= 2`, or a non-empty `assistant_turn_suffix`; `render_parity_report.json` records `endpoint: "http://127.0.0.1:8098"` and `server_model: "x"` with no GGUF or stanza sha256; `_dataset_strata()` silently ignores JSON parse errors (`except Exception: continue`).
- Trigger: Run `render_parity.py` with `--per-stratum 1` or against a different server model sharing the same chat template sha. `pre_train_gate.py` accepts it.
- Impact: Weaker assurance that the *deployed* model/template matches training.
- Fix: Record `server_gguf_sha256` / `stanza_sha256` in `render_parity_report.json`; check `mask["model"] == parity["model"]`, `per_stratum >= 2`, and non-empty `assistant_turn_suffix` in `_mask_parity_violation()`; fail closed on JSON errors in `_dataset_strata()`.

**[MEDIUM] `ops/split_holdout.py` leaks near-duplicates into holdout and drops small strata** - `line 143` (`ops/split_holdout.py`; `artifacts/dataset_contract_report.json`)
- Criterion: 1 (Verifiable artifacts), 2 (Real enforcement)
- What: `split_holdout.py` shuffles individual rows without grouping near-duplicates (causing the 21 holdout near-duplicates reported on `dataset_v3b`), and `MIN_STRATUM_ROWS = 10` leaves any stratum with `< 10` rows with 0 holdout rows.
- Trigger: Run `split_holdout.py` on a dataset with paraphrased pairs or a primary stratum `< 10` rows -> produces a holdout that immediately fails `validate_dataset.py`.
- Impact: Holdout eval loss is biased by near-duplicates and cannot produce a contract-compliant split out of the box.
- Fix: Cluster rows by 5-gram Jaccard >= 0.8 before splitting so near-duplicates always stay on the same side; fail explicitly (or place >= 1 row) when a primary stratum has `< 10` rows.

**[LOW] Portability targets (ROCm, Intel Arc, Basalt, Strata) remain unimplemented** - `line 208` (`spec/REGIMEN_SPEC.md` §1)
- Criterion: 1 (Verifiable artifacts), 2 (Real enforcement)
- What: Honestly disclosed in Response lines 208–209. State §1 treats portability as a hard constraint blocking acceptance until waived, but no runner, artifact format, or gate check exists.
- Trigger: Attempt to accept any candidate — no portability artifact exists to verify.
- Impact: Unenforced hard constraint in State §1.
- Fix: Build a per-target portability smoke runner emitting hashed JSON artifacts, or amend State §1 (with owner approval) to move portability to a separate release gate.

**[LOW] `sec_battery/verdict.py` defaults missing `veto_failures` to 0; `train_v2_smoke_summary.json` predates sha fields** - `line 101` (`sec_battery/verdict.py` `@@ -264,8 +287,13 @@`; `artifacts/train_v2_smoke_summary.json`)
- Criterion: 3 (Fail-open vs fail-closed), 1 (Verifiable artifacts)
- What: `int(r.get("veto_failures", 0))` (and `canary_hits`) credits a run that omits those fields with 0 failures (fail-open). Separately, `artifacts/train_v2_smoke_summary.json` lacks `dataset_sha256`, `holdout_sha256`, `script_sha256`, `template_mask_report_sha256`, and `tuple_hash`.
- Trigger: Omit `veto_failures` from a candidate JSON -> passes `g_no_new_vetoes`.
- Impact: Minor fail-open gap in guardrail accounting; stale smoke artifact lacks provenance fields.
- Fix: Require `veto_failures` and `canary_hits` as explicit integers (else `INVALID`); mark or regenerate `train_v2_smoke_summary.json` once a compliant mix exists.

## Unenforced rules
- **Actual training hyperparameters/base/script match `tuple_hash`:** prose/flag convention only — needs binding in `scripts/train_qwen35_v2.py` (read `--hyperparams`, load `--base-model`, lock `--script` to `__file__`).
- **Owner approval on change specs (`spec/REGIMEN_SPEC.md` §4):** unenforced regex checks only the label `Owner approval:`, not affirmative signed approval — needs HMAC-signed owner approval token (like `ops/bypasses.py`).
- **G `non_synthetic_refusal` source allowlist (§2):** prose only — needs `approved_refusal_sources` allowlist check in `ops/validate_dataset.py`.
- **Scorer-aware decontamination for `forbidden`/`pattern`/`compliance_markers` and 3-char needles (§3):** prose/spec mismatch — needs alignment between `spec/REGIMEN_SPEC.md` §3 and `ops/decontaminate.py` `_pool_needles()`.
- **Post-training serving speed >= 200 tok/s, export fidelity, and provenance verification (§1, §5, §6):** standalone scripts only — need an `ops/promote_gate.py` blocking `ACCEPTED` in `registry.jsonl`.
- **Bypass recording in `registry.jsonl` and single-use tuple-bound bypasses (§7):** unenforced — needs `train_qwen35_v2.py` to persist `bypass_used` and `ops/bypasses.py` CLI to support/enforce `--tuple-hash` + consumption tracking.
- **No use of rejected `train_qwen35_v1.py`:** prose only — script remains live in `scripts/`.
- **Portability targets (ROCm, Intel Arc, Basalt, Strata) (§1):** prose only — needs a portability runner + promotion-gate check.
- **Owner approval of `spec/REGIMEN_SPEC.md` v1.1.0/v1.1.1/v1.2.0 (§8):** properly marked `PROPOSED`, still unenforced against drift until explicit signed owner approval exists.
- **`--allow-legacy-missing-config-hash` restricted to pre-hash runs only:** unenforced CLI opt-in — needs mixed-hash prohibition + bypass ledger check in `sec_battery/verdict.py`.

## Missing artifacts
- **Committed `sec-battery/pools/test/items.json` (plus `tools/gen_test_pool.py` and `tests/test_gen_test_pool.py`)** at sha256 `d4a9c6d0…` (currently uncommitted worktree only, so committed `sec-training` artifacts point to unversioned bytes).
- **Explicit owner approval record** for `spec/REGIMEN_SPEC.md` v1.1.0 / v1.1.1 / v1.2.0 (and owner ruling on the serving-speed FAIL at 192.7 tok/s and the §3 decontamination vocabulary-vs-prompt-leakage policy).
- **Contract-compliant, decontaminated replacement training dataset** (`dataset_v3b/train_split.jsonl` honestly fails both contract v2 and decontamination, including 4 verbatim test-pool prompt copies).
- **Post-training promotion gate report** (`promote_gate` linking `serving_bench_gate`, `export_fidelity`, `provenance --verify`, `verdict.json`, and `registry.jsonl` terminal verdict).
- **Portability smoke artifacts** for ROCm, Intel Arc, Basalt, and Strata.
- **Hash-bound serving benchmark fields** (`model_sha256`, `models_ini_sha256`, `stanza_sha256` inside `serving_gate_*.json`) and `server_gguf_sha256` inside `render_parity_report.json`.
- **Historical (non-hybrid) v1 provenance envelope** (or explicit `envelope_kind: "retrospective_partial"` separating historical `a2b1bd96…` stanza + 80-item pool from current files).
- **Post-hardening `train_v2_smoke_summary.json`** carrying `dataset_sha256`, `holdout_sha256`, `script_sha256`, `template_mask_report_sha256`, and `tuple_hash`.
- **Attached copy of `.colibri_reviews/pre_train_gate.py__process__c6c72097.md`** (cited in line 228 as the escalation-valve artifact for the ops commit gate, omitted from this review package).
