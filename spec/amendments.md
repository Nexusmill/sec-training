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

## 2026-12-24 — v1.2.0 (round-2 review fixes; PROPOSED State text)

**Owner approval:** NOT YET GIVEN — this entry is a PROPOSED State amendment.
The owner's 2026-12-24 order ("do as you have said and then submit all your
changes to helium for review") directed the round-2 remediation and its
review submission; it did not explicitly approve this State text, which was
written by the agent. Per the State/Delta rule v1.0.0 remains the last
owner-approved text and this entry is recorded as PROPOSED pending the
owner's explicit approval.

Motivated by the Helium colibri PROCESS review ROUND 2 (2026-12-24,
`REVIEW_ROUND2_2026-12-24.md`): 3 CRITICAL, 5 HIGH, 5 MEDIUM, 1 LOW.

- **§1 Serving speed (re-measured at the preset's own settings).** The
  shipped preset `[qwen35-4b-cyber-v1]` now enables DFlash speculative
  decoding (`spec-type = draft-dflash`, draft model
  `E:/sec-training/pilot/4b_dflash/qwen35-4b-dflash-Q8_0.gguf`,
  `spec-draft-n-max = 7`); the tracked copy is `configs/models_dflash.ini`.
  Four `ops/serving_bench_gate.py` runs at the preset's own sampler settings
  (`temp = 1.0`) measured 192.48, 196.60, 192.92 and 178.97 tok/s (median
  192.7; 0 of 4 pass). Earlier 256-262 tok/s figures were at `temp = 0.2`
  and are not comparable. The >= 200 tok/s constraint is NOT met at the
  shipped settings: recorded honestly as FAIL (`artifacts/serving_gate_v1.json`
  and `artifacts/serving_gate_v1_repeats.json`); an owner decision is pending.
- **§2 Dataset contract v2** (`spec/dataset_contract.json`,
  `ops/validate_dataset.py`): A-E shares computed over A-E rows with
  `min_share_floor` 0.05; format fractions with a 0.5 floor (E non-empty
  `tool_calls`; F >= 2 structured headings plus CVSS or CWE; G refusal from a
  non-synthetic source allowlist); holdout must contain every primary stratum
  and is checked for 5-gram Jaccard near-duplicates; `eval_weights` are
  cross-checked against `sec-battery/config/default.json` `primary_weights`.
  On `dataset_v3b/train_split.jsonl` the validator now returns FAIL (A/B/E
  shares, D/E below the floor, F and G format fractions 0.0, 21 holdout
  near-duplicates) — the mix that produced v1 does not satisfy the contract.
- **§3 Decontamination.** Extraction is scorer-aware: every string inside
  `item["scorer"]` except the generic `refusal_markers` is a needle
  (>= 3 chars) and is scanned for identifiers; an empty pool list fails
  closed. The pre-train gate verifies `ok`, `errors == []`, no hits,
  `ngram == 5`, `ngram_threshold >= 0.8`, both pools at their current sha256,
  and the dataset sha. Consequence recorded honestly: with the 544-item test
  pool, `train_split.jsonl` shows exact 17 (13 dev-pool verbatim prompt copies
  plus 4 test-pool prompts: test-g-06 row 3, test-d-22 row 10, test-a-37 row
  299, test-d-25 row 823), ngram 1 (row 690 vs dev-f-03, 0.905), identifier 739
  and needle 4,677 hits (`hits_total` 5,434) and is CONTAMINATED under the
  State's "any hit denies" rule; the needle hits are mostly shared domain
  vocabulary (e.g. `check`, `http`, `auth`). Owner ruling
  pending: keep the rule as written (a mix must be vocabulary-disjoint from
  the pool) or amend it so shared vocabulary is informational and
  prompt-level leakage (exact + near-duplicate) stays blocking. The code
  implements the State as written.
- **§4 Training protocol.** `scripts/train_qwen35_v2.py` calls
  `ops/pre_train_gate.evaluate()` in-process before any model load (DENY
  exits non-zero), has no default dataset, and appends a PENDING registry
  entry on start. The gate fails closed on a missing registry, hashes the
  base model file itself (a disagreeing `--base-sha` is refused), requires a
  change spec dated strictly after the latest prior rejection date that
  references the prior verdict path or tuple hash, carries an owner approval
  record, and is single-use (sha256 not already consumed in the registry).
  Prompt masking and render parity (prompt render plus full-conversation
  render including the assistant end-of-turn suffix) are verified per run,
  stratified across every stratum present, with `dataset_sha256` and
  `chat_template_sha256` recorded.
- **§5 Eval protocol.** `g_vetoes` delta is
  `max(veto failures over candidate + candidate replicates) - min(veto
  failures over parent + parent replicates)`; `config_hash` is required on
  parent, candidate and every replicate (missing -> INVALID; an explicit
  `--allow-legacy-missing-config-hash` opt-in exists for pre-hash runs);
  the power gate uses `power_gate.seed` (20261222); the frozen test pool is
  68 items per stratum A-H (544 items, n_primary 340, achieved power 0.806)
  with 30 executable graders, refusal-safe G forbidden lists (artifact-level
  strings only, verified against a polite refusal paraphrase), and prompt-echo
  immunity across every scorer type (`artifacts/power_gate_test_pool.json`).
- **§6 Provenance.** `git_head` is the commit that authored the script
  (`git log -1 --format=%H -- <script>`), `repo_head_at_build` records repo
  HEAD at build time; every mandatory key is required by `--verify` and a
  missing `git_head` fails closed. The rebuilt v1 envelope verifies at HEAD
  (`artifacts/provenance_v1_envelope.json`, envelope_hash
  2ff2aa7dddbdbcc02d619f932e9c1dcce673d308cfdd8cbac5f838a3e7f28a0e) and
  carries a `note` recording that its `models_ini` / `pool` / `battery_config`
  entries are the CURRENT ones while the v1 run itself was served under the
  pre-DFlash stanza (sha a2b1bd96...) and measured on the earlier 80-item pool.
- **§7 Bypass ledger.** Entries are HMAC-SHA256 signed with the owner secret
  (`--owner-secret`, out-of-band, never in the repo), hash-chained
  (`prev_hash` / `entry_hash`), forbid `scope == "*"`, require an expiry no
  more than 14 days out, and `check` / `load_bypasses` fail closed on a bad
  signature or broken chain. `ops/pre_train_gate.py` consults the ledger and
  records the bypass id in its report when one is used.
- **Also recorded (no State change):** `ops/serving_bench_gate.py` uses an
  explicit `spec-type` allowlist, forwards the preset's sampling and
  `parallel` flags into the measurement, and records the exact server command
  and llama.cpp version; `ops/export_fidelity.py` measures perplexity on the
  extended held-out mixed-domain corpus `spec/fidelity_text.txt` (3,067
  tokens, 4 chunks) and records the corpus sha256 and engine binary sha256s.
