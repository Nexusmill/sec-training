# Amendments

Dated log of every change to `spec/REGIMEN_SPEC.md` (State). An entry states
what changed, why, the finding reference, and owner approval. Implementation
changes that do not touch State belong in the commit message, not here.

## 2026-12-23 — Initial spec created

- **Change:** Created `spec/REGIMEN_SPEC.md` v1.0.0 and
  `spec/dataset_contract.json`; introduced the registry + pre-train gate
  (`ops/registry.py`, `ops/pre_train_gate.py`), dataset contract validator
  (`ops/validate_dataset.py`), decontamination (`ops/decontaminate.py`),
  provenance envelope (`ops/provenance.py`), and bypass ledger
  (`ops/bypasses.py`); created empty `experiments/registry.jsonl` and
  `bypasses.jsonl`.
- **Source:** Helium colibri PROCESS review, 2026-12-23
  (`Nexusmill/docs/SEC_TRAINING_REGIMEN_PROCESS_REVIEW_2026-12-23.md`).
- **Finding references:**
  - CRITICAL "Open iteration loop" — registry + pre-train gate with
    dated post-reject change-spec requirement.
  - HIGH "Training data contract is decoupled from the evaluation target"
    — `dataset_contract.json` + `validate_dataset.py` + gate check.
  - HIGH "Exact-match-only contamination check" — `decontaminate.py`
    (exact + 5-gram Jaccard + identifier checks, dev AND test pools).
  - HIGH "Broken provenance chain" — `provenance.py` full 64-hex envelope.
  - MEDIUM "No bypass accounting" — `bypasses.py` ledger.
  - HIGH "State/Delta conflation" — this spec + amendments log and the
    State/Delta rule (spec section 8).
  - Also addressed in the spec body: CRITICAL "underpowered gate / no
    held-out test pool" (frozen test pool, dev demoted to diagnostic,
    power gate), CRITICAL "replicate-wide guardrail" (any replicate
    failure fails), HIGH "transport errors corrupt scores" (transport
    errors are INVALID), HIGH "asymmetric replication" (parent replication
    required), HIGH "serving-speed unverified" (>= 200 tok/s gate),
    LOW "V5-3B lineage" (marked UNVERIFIED_LEGACY).
- **Owner approval:** Owner order 2026-12-23 to build the first half of
  the new training-operations machinery in the new `sec-training` repo
  in response to this review.

## 2026-12-24 — v1.1.0 (amendment after gate review gate_20261224-000529)

**Owner approval:** NOT YET GIVEN — this entry is a PROPOSED State amendment. The owner's 2026-12-24 order directed the remediation and its submission for review; it did not explicitly approve this State text (written by the agent). Per the State/Delta rule the amendment is recorded as PROPOSED pending the owner's explicit approval; the review reply is where approval or rejection is recorded. (gate_20261224-002734 MEDIUM: an agent-written State rewrite must not be recorded as owner-approved on the strength of a broader instruction.)

Motivated by the adversarial gate BLOCK on the first sec-training docs tranche
(two MEDIUM findings: the response and the spec disagreed on the power-gate
outcome, and the response called the serving-speed constraint FIXED while the
shipped preset fails the gate).

- **Power gate classification:** the implemented verdict emits INVALID /
  RERUN with reason `INSUFFICIENT_POWER` when achieved power < min_power
  (0.8). Spec section 5 now states that (it previously said NO_CHANGE).
  No code change; the State text was wrong.
- **Serving speed:** the constraint is measured by `ops/serving_bench_gate.py`
  on the exact shipped `models.ini` preset. The shipped `[qwen35-4b-cyber-v1]`
  preset FAILS today (no `spec-type`); a DFlash variant PASSED at 256.61
  tok/s. Compliance for the shipped preset is NOT yet met; enabling
  speculative decoding in the shipped preset is a Delta change to be applied
  and re-measured.
- **README layout:** added `make_dataset_manifest.py` and `split_holdout.py`
  to the ops list (documentation drift noted by the reviewer).

## 2026-12-24 — v1.1.1 (test-pool power evidence; gate_20261224-001950 LOW)

- **Achieved power on the frozen test pool measured:** 80 items (10/stratum) ->
  n_primary = 50 (A-E); with threshold_pp 0.05, discordance 0.1, base rate 0.77
  the simulated exact-McNemar power is 0.057 (< min_power 0.8). The power gate
  therefore returns INVALID / RERUN on this pool until it is expanded; required
  n_primary for power >= 0.8 is 340 (about 68 per primary stratum; ~544 items at
  68 per stratum across A-H; the simulated power is noisy around the boundary — 340
  measures 0.807 and is the conservative target). Evidence: `artifacts/power_gate_test_pool.json`.
- **Owner approval:** PROPOSED — NOT YET GIVEN (evidence-only amendment; no State rule
  changed; same pending explicit owner approval as v1.1.0. The owner's 2026-12-24 order
  directed the remediation and its review submission but did not explicitly approve this
  State text; gate_20261224-003629 MEDIUM).
