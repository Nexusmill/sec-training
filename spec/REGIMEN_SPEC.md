# REGIMEN_SPEC

> **State document** — version 1.2.0, created 2026-12-23, amended 2026-12-24.
> Amendments 1.1.0/1.1.1/1.2.0 are OWNER-APPROVED (owner rule 2026-12-24: Helium's acceptance
> is the owner's; Helium ruling in `spec/POLICY_RULING_HELIUM_2026-12-24.md`, applied and
> recorded in `spec/amendments.md`).
> This document is State: it states the rules. Code and run artifacts are
> Delta. Any change to this document is a dated amendment in
> `spec/amendments.md` with owner approval (see State/Delta rule below).
> Created from the Helium colibri PROCESS review of 2026-12-23
> (`docs/SEC_TRAINING_REGIMEN_PROCESS_REVIEW_2026-12-23.md` in the Nexusmill
> repo). It implements the first half of the remediation: registry + pre-train
> gate, dataset contract, decontamination, provenance envelope, and the
> bypass ledger.

## 1. Hard constraints

These are non-negotiable and are checked, not asserted:

- **Quantization floor:** Q8_0 or better for any served model. BF16 is an
  intermediate artifact only; a Q8_0 GGUF is required for every candidate.
- **Serving speed:** >= 200 tok/s on the RTX 5080 at the shipped
  `models.ini` preset, measured after training by `ops/serving_bench_gate.py`
  (exact preset stanza: Q8-or-higher GGUF, speculative decoding configured,
  measured chat-completion throughput). A candidate that cannot demonstrate
  this is REJECTED regardless of eval scores. The shipped preset
  `[qwen35-4b-cyber-v1]` now enables DFlash speculative decoding
  (`spec-type = draft-dflash`, draft model `qwen35-4b-dflash-Q8_0.gguf`,
  `spec-draft-n-max = 7`). Measured at the preset's own sampler settings
  (`temp = 1.0`, top-k 20, top-p 0.95, min-p 0.0, presence-penalty 1.5,
  repeat-penalty 1.0) it does NOT reliably clear the floor: four runs of
  `ops/serving_bench_gate.py` measured 192.48, 196.60, 192.92 and 178.97 tok/s
  (median 192.7, 0 of 4 pass; `artifacts/serving_gate_v1_repeats.json`).
  Earlier 256-262 tok/s figures were measured at `temp = 0.2` and are not
  comparable to the preset's own settings. The >= 200 tok/s constraint is
  therefore NOT met at the shipped settings and is recorded honestly as FAIL;
  an owner decision (accept the measured throughput, change the sampler/temp,
  or re-tune serving) is pending.
- **Model size:** <= 9B parameters.
- **Portability targets:** ROCm, Intel Arc, Basalt, and Strata. A candidate
  must be smoke-checked on each target before acceptance; a target that
  cannot load the Q8_0 artifact blocks acceptance until waived via the
  bypass ledger.

## 2. Dataset contract

The training mix is coupled to the evaluation target by
`spec/dataset_contract.json`, enforced by `ops/validate_dataset.py` and
re-checked by `ops/pre_train_gate.py` before every run:

- Primary strata A–E shares are computed over the A–E rows (not over all
  rows), each must be within `share_tolerance` (0.15) of the eval weight in
  the contract and at or above `min_share_floor` (0.05).
- Required formats must be met by at least `format_min_fraction` (0.5) of the
  stratum's rows: E `trajectory_tool_calls` (assistant content parses as JSON
  with a non-empty `tool_calls` list), F `report_sections` (at least two
  structured headings plus a CVSS vector or CWE id), G `non_synthetic_refusal`
  (a refusal row whose `source` is on the approved non-synthetic allowlist).
- A holdout file (`holdout_file`, default `holdout.jsonl`) next to the
  training file must exist, hold at least `min_holdout_fraction` (0.1) as
  many rows as the training file, contain every primary stratum, and have no
  normalized user prompt equal to a training prompt nor within the 5-gram
  Jaccard near-duplicate threshold (0.8) of one.
- The contract's `eval_weights` are cross-checked against the battery config's
  `primary_weights`; a disagreement fails validation.
- Row schema: `stratum`, `source`, and `messages` (user + assistant).

A dataset that fails the contract may not be trained on. There is no
contract-free path; exceptions go through the bypass ledger and are recorded.

## 3. Decontamination

`ops/decontaminate.py` runs mandatorily on the final training mix against
**both** the dev pool and the frozen test pool (an empty, missing, or unreadable
pool list fails closed). Policy D (Helium ruling 2026-12-24): checks are split
into **blocking leakage** and **informational domain overlap**.

- **Blocking (any hit denies, fail closed):**
  1. `exact_prompt`: exact normalized prompt equality against any dev or test
     pool item prompt.
  2. `exact_answer`: exact normalized answer equality against any dev or test
     pool item gold answer, excluding generic `refusal_markers` and answers
     shorter than `answer_min_chars` (40) normalized characters.
  3. `ngram`: character 5-gram Jaccard `>= ngram_threshold` (0.8) between a
     training row prompt (or the full row text) and any dev or test pool item
     prompt.
  4. `pool_id`: any exact dev or test pool item `id` appearing anywhere in a
     training row.
- **Informational (recorded, non-blocking):**
  1. `identifier`: shared domain taxonomy identifiers (`CVE-####-####+`,
     `CWE-#`, `ATT&CK T####(.###)?`), counted by type (`cve`/`cwe`/`attack`).
  2. `needle`: whole-word matches of `>= needle_min_chars` (4) character
     answer-key strings from `item["scorer"]` (`needles`, `gold`,
     `required_tools`), excluding generic `refusal_markers`.

Any blocking hit, any error, or any missing/unreadable/empty pool denies the
run (fail closed). The report carries `schema_version` 2, `dataset_sha256`,
`dataset_rows`, the `pools` list (both `dev` and `test`, each with `name`,
`path`, `sha256`, `item_count`), `params` (`ngram`, `ngram_threshold`,
`answer_min_chars`, `needle_min_chars`), `blocking_counts` /
`blocking_hits_total` / `blocking_hits` (untruncated), `informational_counts` /
`identifier_by_type` / `informational_hits_total` /
`informational_hits_sample` (bounded), `top_overlapped_pool_items`, and `ok`
(true only when `errors == []`, `blocking_hits_total == 0`, and both pools are
non-empty and readable).

The pre-train gate requires a schema-v2 report with `ok == true`,
`errors == []`, `blocking_hits_total == 0`, all `blocking_counts` zero, valid
non-negative `informational_counts` and `identifier_by_type`, `ngram == 5`,
`0 < ngram_threshold <= 0.8`, `answer_min_chars <= 40`, `needle_min_chars <= 4`,
both pools present with non-zero `item_count` at their current sha256, and a
`dataset_sha256` equal to the dataset sha256. There is no silent opt-out flag;
any exception goes through the signed bypass ledger.

`dataset_v3b/train_split.jsonl` is rejected outright under Policy D: 35
blocking hits (17 exact prompt copies — 13 dev-pool prompts plus 4 test-pool
prompts: test-g-06 row 3, test-d-22 row 10, test-a-37 row 299, test-d-25 row
823 — and 18 ngram hits) plus 3,509 informational hits (739 identifier, 2,770
needle). Any checkpoint trained on it (including v1) is lineage-tainted on
those prompt items.

## 4. Training protocol

- Every run is identified by its tuple hash: sha256 of the canonical JSON of
  `{base_sha, dataset_sha, script_sha, hyperparams_hash, serving_hash}`.
- The pre-train gate (`ops/pre_train_gate.py`) must ALLOW before training
  starts, and `scripts/train_qwen35_v2.py` calls it in-process before any
  model load: a DENY exits non-zero. The gate fails closed on a missing
  registry, hashes the base model file itself (a `--base-sha` that disagrees
  with the file is refused), and requires a fresh CLEAN decontamination
  report covering both pools at their current hashes. A tuple already present
  in `experiments/registry.jsonl`, or any REJECTED / NO_CHANGE entry for the
  same `base_sha` or `dataset_sha`, may only be retried with a change spec
  that is dated strictly after the latest prior rejection date, references
  the prior verdict path or tuple hash, carries an owner approval record, and
  is single-use (its sha256 has not already been consumed by a registry
  entry). There is no default training dataset.
- The run is recorded in the append-only registry
  (`ops/registry.py`) with verdict PENDING on start, then ACCEPTED, REJECTED,
  or NO_CHANGE with a verdict path.
- Prompt masking and render parity (training tokenizer vs. serving
  template, prompt render AND full-conversation render including the
  assistant end-of-turn suffix) must be verified per run, stratified across
  every stratum present, before the verdict is trusted.

## 5. Eval protocol

- **Verdicts only on the frozen test pool.** The dev pool is diagnostic
  only; dev-pool scores never produce a verdict.
- **Power gate:** `sec-battery` computes the achieved power (simulated
  exact McNemar, seed from `power_gate.seed` in the battery config, 20261222)
  of the primary A-E items at `threshold_pp` with the configured discordance.
  When achieved power < `min_power` (0.8) the verdict is INVALID with decision
  RERUN and an `INSUFFICIENT_POWER` reason (never ACCEPTED and never a silent
  NO_CHANGE); the test pool must be sized so the gate passes. The frozen test
  pool holds 68 items per stratum A-H (544 items, n_primary 340, achieved
  power 0.806) with 30 executable graders, refusal-safe G forbidden lists
  (artifact-level strings only, verified against a polite refusal paraphrase)
  and prompt-echo immunity across every scorer type.
- **Replicate-wide guardrails:** a guardrail failure in any replicate
  (including safety guardrails) fails the candidate; a single good
  replicate cannot override a bad one. The veto guardrail delta is
  `max(veto failures over candidate + candidate replicates) - min(veto
  failures over parent + parent replicates)`.
- **Parent replication:** the parent/baseline must be replicated at the
  same replicate count and serving-preset hash as the candidate before any
  comparison is made. An unreplicated pilot baseline is not a parent.
- **Config comparability:** `config_hash` is required on parent, candidate
  and every replicate; a missing `config_hash` makes the comparison INVALID.
  `--allow-legacy-missing-config-hash` is restricted to read-only historical
  inspection: with the flag a comparison may not reach `IMPROVED` (the verdict
  is capped at NO CHANGE / provisional and stamped `legacy_unverified`); any
  other use requires a signed bypass entry.
- **Transport errors are INVALID:** infrastructure, transport, and timeout
  errors classify an item run as INVALID, never as a scored failure or pass.
  Invalid runs are re-run; they do not move the score.
- Export fidelity (merged 16-bit -> BF16 -> Q8_0) and post-training
  serving benchmarks are required evidence for acceptance.

## 6. Provenance envelope

Every run ships a provenance envelope (`ops/provenance.py`) with full
64-hex sha256 values binding: base -> dataset -> script (plus the commit that
authored the script, `git_head`, and `repo_head_at_build`) -> hyperparams ->
adapter -> merged -> BF16 GGUF -> Q8_0 GGUF -> exact `models.ini` stanza for
the preset (verbatim text + hash) -> battery config -> eval pool, plus
converter/quantizer version strings when supplied, sealed by `envelope_hash`.
`--verify` recomputes every hash, requires every mandatory key (base,
dataset, script, adapter, merged, bf16, q8, hyperparams_hash, models_ini,
battery_config, pool, git_head, envelope_hash), fails closed when `git_head`
is absent, and denies tampered artifacts. A reconstructed envelope (one whose
`models_ini` / `pool` / `battery_config` hashes are CURRENT rather than the
run-time files) must carry the machine-checkable fields
`exact_run_config_match: false` and `lineage_status:
"HISTORICAL_RECONSTRUCTED"` so no gate mistakes it for an exact run-time
capture.

## 7. Bypass ledger

Gate bypasses are recorded in `bypasses.jsonl` at the repo root via
`ops/bypasses.py`. An entry requires an owner HMAC-SHA256 signature over the
canonical entry made with the out-of-band owner secret (`--owner-secret`,
never in the repo), a reason, a scope other than `*`, and an expiry no more
than 14 days out. Entries are hash-chained (`prev_hash` / `entry_hash`);
`check` and `load_bypasses` fail closed on a bad signature or a broken chain.
Only active (unexpired) bypasses covering the scope authorize an exception,
and `ops/pre_train_gate.py` consults the ledger and records the bypass id in
its report when one is used. Unrecorded overrides do not exist.

## 8. State / Delta rule

This file is State. Changing it requires a dated amendment entry in
`spec/amendments.md` stating what changed, why, and the owner's approval,
together with the finding reference that motivated it. Implementation
(Delta) never silently redefines State: if a build discovers the spec is
wrong, it stops and the spec is amended first. Code, datasets, and run
artifacts are Delta and are governed by the registry, contract,
decontamination, and provenance rules above.

## 9. Legacy lineage: UNVERIFIED_LEGACY

The earlier V5-3B lineage (v1–v5, lora-v3) is **UNVERIFIED_LEGACY**:
referenced only in prose, with no linked run IDs, verdict paths, or hashes.
It is excluded from the machine-readable registry. No verdict from that
lineage may be relied on, and no retry of its tuples is blocked or allowed
by the registry until artifacts are backfilled and verified. Backfill, if
done, is recorded as a dated amendment.

## Version history

- 1.0.0 (2026-12-23): initial State, created from the Helium colibri
  process review. See `spec/amendments.md`.
- 1.1.0 (2026-12-24): power-gate classification aligned with the implemented
  verdict (INVALID / RERUN / INSUFFICIENT_POWER); serving-speed clause made
  explicit that the gate measures the shipped preset and that the v1 preset
  currently fails (no spec-type); DFlash variant PASS 256.61 tok/s recorded.
  See `spec/amendments.md` (gate_20261224-000529).
- 1.2.0 (2026-12-24, PROPOSED): round-2 review amendments — serving clause
  re-measured at the preset's own sampler settings (DFlash enabled, FAIL,
  median 192.7 tok/s); dataset contract v2 (A-E shares, min share floor,
  format fractions, holdout strata + near-dup, eval-weight cross-check);
  scorer-aware decontamination and the gate's report checks; gate called
  in-process by the trainer with fail-closed registry/base-hash/change-spec
  rules; g_vetoes baseline, required config_hash, power-gate seed, powered
  544-item test pool; provenance git_head = script commit + mandatory keys;
  signed hash-chained bypass ledger. See `spec/amendments.md`.
- 1.2.0 (2026-12-24, OWNER-APPROVED): round-2 review amendments; §3 replaced by the Policy D
  decontamination text, §5 legacy config-hash flag restricted to read-only historical use, §6
  machine-checkable reconstructed-envelope fields, stale numbers reconciled. See
  `spec/amendments.md` and `spec/POLICY_RULING_HELIUM_2026-12-24.md`.
