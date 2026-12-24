# REGIMEN_SPEC

> **State document** — version 1.2.0, created 2026-12-23, amended 2026-12-24.
> Amendments 1.1.0/1.1.1/1.2.0 are PROPOSED pending explicit owner approval (see
> `spec/amendments.md`); v1.0.0 remains the last owner-approved text.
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
**both** the dev pool and the test pool (an empty pool list fails closed). It
checks exact normalized prompt/answer equality, character 5-gram Jaccard
near-duplicates (>= 0.8), shared identifiers (CVE-####-####+, CWE-#, ATT&CK
T####(.###)?, pool ids), and shared needles extracted from the whole scorer
object of every pool item (every string in `item["scorer"]` except the generic
`refusal_markers`, needles of at least 3 characters). Any hit, or a
missing/unreadable pool, denies the run (fail closed). The pre-train gate
requires a decontamination report with `ok == true`, `errors == []`, no hits,
`ngram == 5`, `ngram_threshold >= 0.8`, both pools listed with their current
sha256, and a `dataset_sha` equal to the dataset sha256, so a stale report
cannot authorize a new mix.

> Policy note (PROPOSED, see `spec/amendments.md` v1.2.0): with scorer-aware
> extraction the "any shared identifier or needle hit denies" rule fires on
> domain vocabulary shared by any domain-matched synthetic mix (for
> `dataset_v3b/train_split.jsonl` against the dev and 544-item test pools:
> exact 17 (13 dev-pool prompt copies + 4 test-pool prompts: test-g-06 row 3,
> test-d-22 row 10, test-a-37 row 299, test-d-25 row 823), ngram 1,
> identifier 739, needle 4,677). The rule is implemented as written; an
> owner ruling is pending on whether shared vocabulary stays
> blocking or becomes informational while prompt-level leakage (exact and
> near-duplicate) stays blocking.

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
  and every replicate; a missing `config_hash` makes the comparison INVALID
  (an explicit `--allow-legacy-missing-config-hash` opt-in exists only for
  pre-hash historical runs).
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
is absent, and denies tampered artifacts.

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
