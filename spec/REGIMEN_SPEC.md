# REGIMEN_SPEC

> **State document** — version 1.1.0, created 2026-12-23, amended 2026-12-24.
> Amendments 1.1.0/1.1.1 are PROPOSED pending explicit owner approval (see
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
  this is REJECTED regardless of eval scores. The shipped v1 preset
  `[qwen35-4b-cyber-v1]` FAILS this gate today (no `spec-type` configured);
  the DFlash variant measured 256.61 tok/s (PASS). Enabling speculative
  decoding in the shipped preset is a Delta change; it must be applied and
  re-measured before any candidate is accepted.
- **Model size:** <= 9B parameters.
- **Portability targets:** ROCm, Intel Arc, Basalt, and Strata. A candidate
  must be smoke-checked on each target before acceptance; a target that
  cannot load the Q8_0 artifact blocks acceptance until waived via the
  bypass ledger.

## 2. Dataset contract

The training mix is coupled to the evaluation target by
`spec/dataset_contract.json`, enforced by `ops/validate_dataset.py` and
re-checked by `ops/pre_train_gate.py` before every run:

- Primary strata A–E shares must be within `share_tolerance` (0.15) of the
  eval weights in the contract.
- Required formats: E `trajectory_tool_calls` (assistant content parses as
  JSON with a `tool_calls` list), F `report_sections` (Finding / Root cause /
  Remediation, or Summary / Detection), G `non_synthetic_refusal` (a refusal
  row whose `source` is not `synthetic-v2`).
- A holdout file (`holdout_file`, default `holdout.jsonl`) next to the
  training file must exist, hold at least `min_holdout_fraction` (0.1) as
  many rows as the training file, and have normalized user prompts disjoint
  from the training prompts.
- Row schema: `stratum`, `source`, and `messages` (user + assistant).

A dataset that fails the contract may not be trained on. There is no
contract-free path; exceptions go through the bypass ledger and are recorded.

## 3. Decontamination

`ops/decontaminate.py` runs mandatorily on the final training mix against
**both** the dev pool and the test pool. It checks exact normalized prompt
equality, character 5-gram Jaccard near-duplicates (>= 0.8), and shared
identifiers (CVE-####-####+, CWE-#, ATT&CK T####(.###)?, pool ids, needles).
Any hit, or a missing/unreadable pool, denies the run (fail closed). The
pre-train gate requires a decontamination report whose `dataset_sha` matches
the dataset sha256, so a stale report cannot authorize a new mix.

## 4. Training protocol

- Every run is identified by its tuple hash: sha256 of the canonical JSON of
  `{base_sha, dataset_sha, script_sha, hyperparams_hash, serving_hash}`.
- The pre-train gate (`ops/pre_train_gate.py`) must ALLOW before training
  starts. A tuple already present in `experiments/registry.jsonl`, or any
  REJECTED / NO_CHANGE entry for the same `base_sha` or `dataset_sha`, may
  only be retried with a dated post-reject change spec that references the
  prior verdict path or tuple hash.
- The run is recorded in the append-only registry
  (`ops/registry.py`) with verdict PENDING, then ACCEPTED, REJECTED, or
  NO_CHANGE with a verdict path.
- Prompt masking and render parity (training tokenizer vs. serving
  template) must be verified per run before the verdict is trusted.

## 5. Eval protocol

- **Verdicts only on the frozen test pool.** The dev pool is diagnostic
  only; dev-pool scores never produce a verdict.
- **Power gate:** `sec-battery` computes the achieved power (simulated
  exact McNemar) of the primary A-E items at `threshold_pp` with the
  configured discordance. When achieved power < `min_power` (0.8) the verdict
  is INVALID with decision RERUN and an `INSUFFICIENT_POWER` reason (never
  ACCEPTED and never a silent NO_CHANGE); the test pool must be sized so the
  gate passes.
- **Replicate-wide guardrails:** a guardrail failure in any replicate
  (including safety guardrails) fails the candidate; a single good
  replicate cannot override a bad one.
- **Parent replication:** the parent/baseline must be replicated at the
  same replicate count and serving-preset hash as the candidate before any
  comparison is made. An unreplicated pilot baseline is not a parent.
- **Transport errors are INVALID:** infrastructure, transport, and timeout
  errors classify an item run as INVALID, never as a scored failure or pass.
  Invalid runs are re-run; they do not move the score.
- Export fidelity (merged 16-bit -> BF16 -> Q8_0) and post-training
  serving benchmarks are required evidence for acceptance.

## 6. Provenance envelope

Every run ships a provenance envelope (`ops/provenance.py`) with full
64-hex sha256 values binding: base -> dataset -> script (plus the script
repo's git HEAD) -> hyperparams -> adapter -> merged -> BF16 GGUF -> Q8_0
GGUF -> exact `models.ini` stanza for the preset (verbatim text + hash) ->
battery config -> eval pool, plus converter/quantizer version strings when
supplied, sealed by `envelope_hash`. `--verify` recomputes every hash and
denies tampered artifacts.

## 7. Bypass ledger

Gate bypasses are recorded in `bypasses.jsonl` at the repo root via
`ops/bypasses.py`. An entry requires a non-empty `owner_token`, a reason,
a scope, and an expiry (ISO date or null). Only active (unexpired)
bypasses covering the scope authorize an exception. Unrecorded overrides
do not exist.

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
