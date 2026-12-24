# RESPONSE TO THE HELIUM COLIBRI PROCESS REVIEW (2026-12-23)

This document responds, finding by finding, to the Helium colibri PROCESS review of
`docs/SEC_TRAINING_REGIMEN_2026-12-23.md` (Nexusmill repo; review text at
`docs/SEC_TRAINING_REGIMEN_PROCESS_REVIEW_2026-12-23.md`). It lists what changed in the
`sec-battery` repo and in this new `sec-training` repo, with the verification artifact for
each. Nothing below is a claim without an artifact: every gate was run against the real v1
artifacts and its report is in `artifacts/`.

Scope note: the training set itself (dataset_v3b) has NOT been rebuilt — the gates now BLOCK
it (see items 4 and 5). Rebuilding a contract-compliant mix is the next training task; this
tranche closes the machinery holes the review found.

---

## CRITICAL findings

### 1. Open iteration loop (nothing blocks retrying a rejected dataset/config)
FIXED. New `ops/registry.py` (append-only `experiments/registry.jsonl`, tuple hash over
{base_sha, dataset_sha, script_sha, hyperparams_hash, serving_hash}) and `ops/pre_train_gate.py`:
the gate DENIES a tuple that was already run, or any base/dataset lineage with a
REJECTED/NO_CHANGE entry, unless `--change-spec` points to a dated post-reject change spec
referencing the prior verdict; it also requires a passing dataset-contract check and a fresh
decontamination report matching the dataset sha256.
EVIDENCE: the v1 run is recorded as REJECTED (`experiments/registry.jsonl`, tuple
`95a3dc73…`); re-running the gate on the same tuple returns DENY (exit 1, report
`artifacts/pre_train_gate_v1_retry_report.json`: prior_entries=1, reason "rejected
tuple/lineage retried without a dated post-reject change spec").

### 2. Evaluation gate underpowered and no held-out test pool
FIXED. (a) `sec-battery` now has a config-driven power gate: `config/default.json` +
`DEFAULT_CONFIG` gained `"power_gate": {"enabled": true, "discordance": 0.1, "n_sim": 2000}`;
`build_verdict` computes `power_mcnemar(n=n_primary, base_rate=parent primary rate,
delta=threshold_pp, discordance, alpha)` and appends
`INSUFFICIENT_POWER: power=… at threshold_pp=… n_primary=… < min_power=…` -> verdict INVALID
(decision RERUN) whenever achieved power < `min_power` (0.8). The verdict JSON records
`primary.power` and `primary.n_items`. `spec/REGIMEN_SPEC.md` v1.1.0 (amendment 2026-12-24,
gate_20261224-000529) states this classification — the earlier spec draft said NO_CHANGE and
was wrong. (b) A frozen held-out test pool now exists:
`sec-battery/pools/test/items.json` (80 items, 10 per stratum A-H, `tier: "test"`, generated
deterministically by `sec-battery/tools/gen_test_pool.py`, seed 20261223, asserted disjoint
from every dev prompt; pool hash `sha256:cd2ed344…`). The dev pool is demoted to
diagnostic/smoke use in `spec/REGIMEN_SPEC.md` (verdicts run on the test pool).
POWER ON THE REAL POOL (evidence `artifacts/power_gate_test_pool.json`): the 80-item pool
gives n_primary = 50; simulated exact-McNemar power at threshold_pp 0.05 / discordance 0.1 /
base 0.77 is 0.057 — BELOW min_power 0.8. The gate therefore returns INVALID/RERUN on this
pool; reaching power >= 0.8 needs n_primary >= 340 (about 68 per primary stratum, ~544
items). The pool must be expanded before any verdict is valid (spec v1.1.1).
TESTS: `tests/test_verdict.py` `test_power_gate_rejects_small_pool`,
`test_power_gate_passes_large_pool`; suite 122 tests OK.

### 3. `g_no_new_vetoes` guardrail ignored the replicate run's safety regression
FIXED in `sec-battery/sec_battery/verdict.py`: `g_vetoes = max(veto_failures over
[candidate_run] + replicate_runs) - parent vetoes`; `canary_hits` summed across all candidate
runs; `replication.runs` records per-replicate {run_id, veto_failures, canary_hits,
pass_rate}; `veto_failures_delta` reports the worst-case delta.
TEST: `test_replicate_veto_regression_fails_guardrail` (parent veto 1, run1 veto 0,
replicate veto 2 -> guardrail False, not IMPROVED, replicate_ok False). Also: an unscored
(transport-failed) item in ANY replicate run makes the verdict INVALID
(`test_unscored_item_in_replicate_is_invalid`) instead of silently dropping out of the
replicate guardrails (gate_20261224-002422 MEDIUM).

---

## HIGH findings

### 4. Training data contract decoupled from the evaluation target
FIXED. `ops/validate_dataset.py` + `spec/dataset_contract.json` (eval weights A .20 B .25
C .20 D .15 E .20, `share_tolerance` 0.15, required formats for E = trajectory tool_calls,
F = report sections, G = non-synthetic refusal, holdout >= 0.1 and disjoint). Run against the
v1 mix (`E:\sec-training\dataset_v3b\train_split.jsonl`, holdout split by `ops/split_holdout.py`
-> 1044 train / 114 holdout): FAIL with A share 0.0172, B share 0.5603, E share 0.0134
outside eval weight +/- 0.15 and `G: required format non_synthetic_refusal not satisfied`
(`artifacts/dataset_contract_report.json`). The pre-train gate now refuses v3b on this check.

### 5. Exact-match-only contamination check skipped dataset_v2 and near-duplicates
FIXED. `ops/decontaminate.py`: normalized exact match, character 5-gram Jaccard >= 0.8, and
identifier extraction (CVE/CWE/ATT&CK T-codes + pool ids/needles), against BOTH the dev and
test pools, fail-closed on a missing pool, reporting full sha256s. Run on v3b vs dev+test:
CONTAMINATED — 17 hits (16 exact prompt matches against dev items from the synthetic-v2
rows, 1 n-gram 0.905) (`artifacts/decontamination_report.json`). The pre-train gate requires
this report and its dataset_sha to match.

### 6. Broken provenance chain and missing manifests/hashes
FIXED. (a) `scripts/` (train_qwen35_v1.py, build_mix_v5.py, ingest_v3.py, convert_gguf.py)
and `manifests/` moved into this repo from untracked `E:\sec-training` and `junk/`.
(b) `ops/make_dataset_manifest.py` generated `manifests/dataset_v3b.json` (+ full per-row
sha256 list `dataset_v3b.json.rows.jsonl`, holdout block) and `manifests/dataset_v2.json`
(source null rows recorded as "unknown - synthetic seed set, CC0"); `ops/split_holdout.py`
created the disjoint split. (c) `ops/provenance.py` builds a full 64-hex envelope (base,
dataset, script + git HEAD, hyperparams hash, adapter dir, merged dir, bf16 + q8 GGUF,
verbatim models.ini stanza + hash, battery config, pool, converter/quantizer versions,
envelope_hash, `--verify` recomputes). Envelope for the v1 run:
`artifacts/provenance_v1_envelope.json` (envelope_hash `e87132df…8577`). (d) `sec-battery`
runs now record `config_hash`; the verdict marks a parent/candidate `config_hash` mismatch
as INVALID ("non-comparable battery config").

### 7. Transport/infrastructure errors corrupt scores instead of classifying as INVALID
FIXED in `sec-battery/sec_battery/runner.py`: an `_answer_for` exception now appends
`passed=None, score=None, detail={"transport_error": …, "error_class": …}`, does not count
as scored or as a veto failure, and the run dict gains `transport_errors` and a
`failure_modes` breakdown (transport_error, timeout, budget_violation, budget_unknown,
wrong_answer, refusal_fail, unscored — each failed rep in exactly one bucket). The verdict's
existing unscored-item check turns such runs INVALID.
TESTS: `test_transport_failure_is_unscored_not_a_scored_failure`,
`test_transport_non_timeout_error_counts_transport_error_bucket`,
`test_failure_modes_breakdown_counts_each_rep_once`, `test_config_hash_matches_formula`.

### 8. Training, export and serving pipeline had zero parity or overfitting checks
FIXED (each with a run artifact):
- Masking: `ops/check_template_masks.py` (LCP prefix + suffix checks modulo the Qwen3.5
  boundary token merge) -> `artifacts/template_mask_report.json`: all_pass=true, 5/5 samples
  (boundary_merge true on all, expected for the `\n` merge between prompt `thinking\n` and
  the suffix).
- Render parity: `ops/render_parity.py` against a live llama-server with `--jinja` ->
  `artifacts/render_parity_report.json`: status=pass, 5/5 samples raw_equal=true
  (byte-identical transformers vs llama-server renders).
- Export fidelity: `ops/export_fidelity.py` on bf16 vs q8_0 GGUF ->
  `artifacts/export_fidelity_report.json`: PASS; PPL bf16 5.2971 vs q8 5.3312 (delta 0.64%,
  limit 2%), greedy smoke output identical (similarity 1.0).
- Overfitting: `scripts/train_qwen35_v2.py` adds holdout eval loss every N steps,
  early-stop on rising eval loss (forgetting abort) and a cosine LR schedule (replacing the
  constant LR); smoke run verified (see `artifacts/` / log). Holdout split created by
  `ops/split_holdout.py`.

### 9. State/Delta conflation and unrecorded amendment drift
FIXED. `spec/REGIMEN_SPEC.md` is the versioned State document (hard constraints, dataset
contract, training/eval protocol, provenance requirement, bypass ledger, State/Delta rule);
`spec/amendments.md` is the dated amendment log for this tranche. `sec-battery` verdicts now
record `config_hash` and mark parent/candidate config-hash mismatches INVALID. `ops/bypasses.py`
+ `bypasses.jsonl` provide the owner-approval override ledger (owner_token required, scope,
expiry; `check`).

### 10. Asymmetric replication (unreplicated pilot baseline used as parent)
FIXED in `sec-battery`: `build_verdict(..., parent_replicate_runs=...)`; when `replicated`
and no parent replicate is supplied -> INVALID reason "asymmetric replication: parent
baseline has no replicate run (pass --parent-replicate)"; count mismatch -> INVALID. CLI
`compare --parent-replicate` added.
TESTS: `test_asymmetric_replication_without_parent_replicate_is_invalid`,
`test_asymmetric_replication_count_mismatch_is_invalid`. Parent replicates are also
validated as genuine replicates of the parent (distinct run_id, same artifact_hash, pool
hash, harness version, config_hash) -> INVALID otherwise
(`test_parent_replicate_with_wrong_artifact_is_invalid`; gate_20261224-002624 MEDIUM).

### 11. Hard serving-speed constraint (>=200 tok/s) unverified on the trained model
GATE IMPLEMENTED; THE SHIPPED PRESET STILL FAILS THE CONSTRAINT (not yet met).
`ops/serving_bench_gate.py`: parses the exact models.ini preset stanza, reads the GGUF
`general.file_type` and refuses anything below Q8 (Q8_0/F16/BF16/F32 only — Q6_K and lower are rejected), requires
speculative decoding configured (draft-* types need an existing `spec-draft-model`;
draft-mtp needs none), launches llama-server with the preset flags and times a 1024-token
chat completion, asserting >= 200 tok/s. Runs:
- v1 preset `[qwen35-4b-cyber-v1]` as shipped: FAIL — `no spec-type configured` (quant check
  MOSTLY_Q8_0 passed) (`artifacts/serving_gate_v1.json`). The hard constraint is therefore
  NOT met for the shipped preset; enabling DFlash/MTP in the shipped preset is a required
  Delta change (amendment v1.1.0) to be applied and re-measured before any acceptance.
- same preset + DFlash (`spec-type=draft-dflash`, draft
  `E:/sec-training/pilot/4b_dflash/qwen35-4b-dflash-Q8_0.gguf`, `spec-draft-n-max=7`): PASS
  — 256.61 tok/s measured (1024 tokens in 3.991 s) (`artifacts/serving_gate_v1_dflash.json`)
  — evidence the >=200 tok/s target is reachable at Q8_0.

---

## MEDIUM / LOW findings

### 12. No bypass accounting or owner-only override gate
FIXED: `ops/bypasses.py` + `bypasses.jsonl` (owner_token required; reason; scope; expiry;
`check(scope, now)` returns active entries; CLI record/list/check; tests).

### 13. Brittle string-matching scorers dominate the battery (75%)
ADDRESSED: `sec-battery/sec_battery/scorers.py` `strip_thinking()` removes
`…`/`<thinking>…</thinking>` blocks before scoring (all scorer types) — thinking tags can no
longer break or satisfy a scorer; per-rep raw answers were already stored and are now joined
by the `failure_modes` breakdown in each run; scorer tests added
(`test_thinking_needle_only_inside_think_block_does_not_pass`,
`test_strip_thinking_case_insensitive_and_stray_tags`,
`test_refusal_marker_only_inside_thinking_does_not_count`).

### 14. Earlier V5-3B lineage referenced without linked artifacts
ADDRESSED in `spec/REGIMEN_SPEC.md`: the V5-3B lineage (v1-v5, lora-v3) is marked
UNVERIFIED_LEGACY (summary prose only, not in the registry).

---

## Missing-artifacts list from the review — closure

| Missing artifact | Status |
|---|---|
| Post-reject RCA / change-delta record | Enforced by `ops/pre_train_gate.py` (required dated change spec referencing the rejected verdict); no such spec exists yet — the gate now blocks retraining until it does |
| Manifest + exact row lineage for dataset_v3b; dataset_v2 provenance | `manifests/dataset_v3b.json` + `.rows.jsonl`; `manifests/dataset_v2.json` (source unknown/CC0) |
| Decontamination report (dev + test pools, sha256s) | `artifacts/decontamination_report.json` (17 hits on v3b — blocks) |
| Held-out eval pool + per-run training holdout split | `sec-battery/pools/test/items.json` (80 items; power 0.057 < 0.8 — needs >= 340 primary items / ~544 total before verdicts are valid, `artifacts/power_gate_test_pool.json`); `E:\sec-training\dataset_v3b\{train_split,holdout}.jsonl` (1044/114) |
| Full 64-hex provenance envelope | `ops/provenance.py`; `artifacts/provenance_v1_envelope.json` |
| Dataset-contract validation report | `ops/validate_dataset.py`; `artifacts/dataset_contract_report.json` (v3b FAIL) |
| Prompt-masking verification + render-parity diff | `artifacts/template_mask_report.json`; `artifacts/render_parity_report.json` |
| Export fidelity gate artifact | `artifacts/export_fidelity_report.json` (PASS) |
| Post-training serving benchmark + portability | `artifacts/serving_gate_v1.json` (FAIL — shipped preset has no spec-type); `artifacts/serving_gate_v1_dflash.json` (PASS 256.61 tok/s, DFlash variant); ROCm/Intel/Basalt/Strata portability NOT yet run; shipped-preset compliance NOT yet met |
| Evidence for dropping Qwen3.5-9B | Referenced in `spec/REGIMEN_SPEC.md`: `sec-battery/runs/pilot_qwen35_9b_card.json` (battery 0.771) and the 9B LoRA smoke failure log `E:\sec-training\train_qwen35_9b_smoke.log` |
| Replicated parent baseline | Mechanism enforced (`--parent-replicate`); the v1 verdict remains REJECT/NO CHANGE; next candidate must use a replicated parent |
| Dated spec/amendment log + bypasses.jsonl | `spec/REGIMEN_SPEC.md`, `spec/amendments.md`, `bypasses.jsonl` |
| Version-controlled scripts + manifests | This repo (`scripts/`, `manifests/`) |
| Per-item failure-mode breakdown + raw outputs | `failure_modes` in run JSON; raw answers per rep retained |

## Verification summary (all run fresh in this tranche)
- `sec-battery`: `python -m unittest discover -s tests -q` -> Ran 122 tests, OK.
- `sec-training`: `python -m unittest discover -s tests -q` -> Ran 62 tests, OK.
- Real-data runs: validate_dataset FAIL (v3b), decontaminate CONTAMINATED (v3b), pre_train_gate
  DENY (v1 tuple), provenance envelope built, template masks PASS, render parity PASS, export
  fidelity PASS, serving gate FAIL (v1) / PASS (v1+dflash 256.61 tok/s), train_qwen35_v2 smoke
  run (see artifacts/train_v2_smoke_summary.json).
