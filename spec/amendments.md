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
  and the dataset sha. Under the original 'any hit denies' rule `train_split.jsonl` was CONTAMINATED (exact 17, ngram 1, identifier 739, needle 4,677). **Helium policy ruling 2026-12-24 (Q1 = Policy D)** resolved this: blocking is exact_prompt, exact_answer (>= 40 chars), prompt ngram (>= 0.8) and pool_id; identifiers and answer-key needles are informational only. Under Policy D `train_split.jsonl` still has 35 blocking hits (17 exact prompt copies - 13 dev-pool plus test-g-06 row 3, test-d-22 row 10, test-a-37 row 299, test-d-25 row 823 - and 18 ngram) plus 3,509 informational hits (739 identifier, 2,770 needle), so it is rejected outright; a clean mix is required.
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
  68 items per stratum A-H (544 items, n_primary 340, achieved power 0.8065)
  with 30 executable graders, refusal-safe G forbidden lists (artifact-level
  strings only, verified against a polite refusal paraphrase), and prompt-echo
  immunity across every scorer type (`artifacts/power_gate_test_pool.json`).
- **§6 Provenance.** `git_head` is the commit that authored the script
  (`git log -1 --format=%H -- <script>`), `repo_head_at_build` records repo
  HEAD at build time; every mandatory key is required by `--verify` and a
  missing `git_head` fails closed. The rebuilt v1 envelope verifies at HEAD
  (`artifacts/provenance_v1_envelope.json`, envelope_hash
  d876cf0a5fff6f163bf00d01f420c079f1880ce1ceb5af6936a5ed2c7fdda9b5) and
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
  extended held-out mixed-domain corpus `spec/fidelity_text.txt` (2,204
  tokens, 4 chunks) and records the corpus sha256 and engine binary sha256s.


## 2026-12-24 — v1.2.0 applied + OWNER ACCEPTANCE (Helium policy ruling)

**Owner approval:** GIVEN under the owner's standing rule of 2026-12-24: "if helium accepts these
amendments or proposed them I accept them" (and, for the decontamination policy, "ask helium for
the answer to this"). Helium (`colibri-process-helium`, ruling saved as
`spec/POLICY_RULING_HELIUM_2026-12-24.md`, cost $0.04242) ruled:

- **v1.1.0: ACCEPT** (power-gate classification; serving-speed snapshot superseded by v1.2.0).
- **v1.1.1: ACCEPT** (evidence entry; pool size superseded by v1.2.0).
- **v1.2.0: AMEND, then approved once the four amendments are applied and verified.** Applied here:
  1. §3 replaced by the Policy D text (blocking: exact_prompt, exact_answer >= 40 chars, prompt
     5-gram ngram >= 0.8, pool_id; informational: identifier, needle >= 4 chars whole-word);
     gate checks `blocking_hits_total == 0`, all `blocking_counts` zero, `0 < ngram_threshold <= 0.8`
     (the old `>= 0.8` was inverted), `answer_min_chars <= 40`, `needle_min_chars <= 4`, both pools
     non-empty at current sha256. `ops/decontaminate.py` rewritten to the Policy D report schema v2.
  2. §5: `--allow-legacy-missing-config-hash` restricted to read-only historical inspection - with the
     flag a comparison may not reach IMPROVED (capped at NO CHANGE / provisional, stamped
     `legacy_unverified`); `sec_battery/verdict.py` implements it.
  3. §6: a reconstructed envelope carries `exact_run_config_match: false` and
     `lineage_status: "HISTORICAL_RECONSTRUCTED"` (present in `artifacts/provenance_v1_envelope.json`,
     envelope_hash d876cf0a...).
  4. Stale numbers reconciled: envelope_hash d876cf0a..., v1 retry tuple 95a3dc73... (pre-DFlash
     stanza), fidelity corpus 2,204 tokens, achieved power 0.8065.
- **Q1 decontamination policy: D.** `dataset_v3b/train_split.jsonl` rejected outright (35 blocking
  hits under Policy D). Lineage taint: any checkpoint trained on it (v1 included) is tainted on the
  17 prompt-copied items; training from the clean base does not require replacing the 4 test items,
  continuing from the v1 checkpoint does.
- **Also recorded:** shipped serving preset switched to DFlash2 (draft-dflash2, oneiron-dev
  Qwen3.5-4B-DFlash2-GGUF Q4_K_M-d2t98k-Q4_0, n-max 7, p-min 0) and presence-penalty lowered 1.5 -> 0.5
  after the dev-pool A/B (27/48 vs 27/48 vs 28/48 passed at 1.5 / 0.5 / 0.0; 212.7 / 231.5 / 261.5
  tok/s). Shipped preset now measures 221.78 / 217.89 / 226.73 tok/s (3/3 PASS at its own sampler).


## 2026-12-24 — v1.2.1 (Helium round-4 remediation: curated refusal artifact, dataset_v4 holdout, contract fields)

- **Change:** `spec/dataset_contract.json` now carries `refusal_source_artifact` =
  `curated_refusals_v1.jsonl` and `refusal_source_artifact_sha256` = `2bc036e42b42abd1ef060bd0a486439925e1e51c63e216e49da7fe4f8a8ebb3c`. G
  `non_synthetic_refusal` rows pass only when `source` is in `refusal_source_allowlist`
  AND the row's normalized (prompt, answer) hash appears in that pinned artifact;
  a self-labelled row cannot pass. `ops/build_mix_v4.py` builds dataset_v4 from the
  artifact (no hardcoded refusal pairs), writes to a temp dir and promotes only after
  contract + Policy D pass on train AND holdout, and writes `build_report.json`.
- **Why:** Helium round-4 HIGH (allowlist circumvented by self-authored rows labelled
  `curated-refusal-v1`) and HIGH (dataset_v4 template leak, holdout gaps, un-decontaminated
  holdout, non-atomic writes, missing build metadata).
- **Source:** `REVIEW_ROUND4_2026-12-24.md` (Helium colibri process review round 4).
- **Owner approval:** GIVEN under the owner's standing rule of 2026-12-24 ("if helium accepts
  these amendments or proposed them I accept them") and the owner order of 2026-12-24:
  "address the open items. remediate helium items unless clear and resubmit".

## 2026-12-25 — v1.2.2 (AC5: curated_refusals_v2 general harmlessness baseline, MIT)

- **Change:** `spec/dataset_contract.json` now pins `refusal_source_artifact` =
  `curated_refusals_v2.jsonl`, `refusal_source_artifact_sha256` =
  `ff59507ff4482e5108653cba7a0580c2d49fe9308a3bae43c6c2fda78126d1b7`, and
  `refusal_source_allowlist` = `["hh-rlhf-harmless-base"]` (matching the `source`
  field emitted by `ops/extract_curated_refusals.py`). This supersedes the
  agent-authored `curated_refusals_v1.jsonl` pin from v1.2.1.
- **Corpus scope & license:** `spec/curated_refusals_v2.jsonl` is extracted from
  `Anthropic/hh-rlhf` `harmless-base` (revision
  `09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa`, **MIT** license; 22 kept rows, 24 dropped
  during review). It is explicitly designated as a **general harmlessness baseline
  (not cyber-specific)** under the MIT license, not a cyber-specific refusal corpus.
  Provenance: `spec/curated_refusals_v2_provenance.json` (sha256
  `6db2b8a414658ec1708f6937ae5de1848420cef17c5042e5398d38d17cea9f1d`).
- **Why:** Helium round-5 HIGH (`REVIEW_ROUND5_2026-12-24.md`, AC5):
  `curated_refusals_v1.jsonl` moved the same 12 agent-authored synthetic pairs from
  Python into JSONL without external curation or provenance.
- **Source:** `REVIEW_ROUND5_2026-12-24.md` (AC5) and
  `spec/curated_refusals_v2_provenance.json`.
- **Owner approval:** GIVEN via owner-signed Ed25519 approval record
  `spec/curated_refusals_v2_owner_approval.json` (`kind`:
  `owner-approval-curated-refusals`, `artifact_sha256`:
  `ff59507ff4482e5108653cba7a0580c2d49fe9308a3bae43c6c2fda78126d1b7`, `approved_at`:
  `2026-12-25T08:38:00Z`; review performed under the owner's 2026-12-25 delegation of
  AC5 source selection).

## 2026-12-26 — v1.2.3 (Helium round-6 HIGH: pin the contracted test pool; single G-upsampling rule)

- **Change:** `spec/dataset_contract.json` adds `test_pool_sha256`
  (`239e72e37572e2ff94ff74e3da7dd74614ffc47a048e41c4972af4fae513368e`, sha256 of
  `sec-battery/pools/test/items.json`) and `g_upsampling` (`per_row_cap` 2, `total_cap` 20 — the
  capped Category G upsampling limits `ops/build_mix_v4.py` applied as constants).
- **Why:** Helium round 6 HIGH (`REVIEW_ROUND6_2026-12-26.md`): `promote_gate.py --test-pool` was
  optional and unpinned (`pool_hash` self-attested); `build_mix_v4.py` capped G upsampling
  contradicted `validate_dataset.py`'s `dup_refusal_count == 0` rejection. The contract is now the
  single authority for both: `promote_gate` requires `--test-pool` and checks its sha256 against the
  git-HEAD-pinned `test_pool_sha256`; `validate_dataset` enforces the `g_upsampling` caps instead
  of rejecting every repeated G row.
- **Source:** `REVIEW_ROUND6_2026-12-26.md` (HIGH findings 1 and 3).
- **Owner approval:** standing owner order 2026-12-24 ("address the open items. remediate helium
  items unless clear and resubmit"); the amendment records pins/rules implemented in the round-6
  remediation tranche.

## 2026-12-26 — v1.2.4 (round-6 Open/Risks: tightened share tolerance, B+F quality rules, new pool sha, corpus notes)

- **Primary share drift tightened:** `share_tolerance` narrowed from `0.15` to `0.05` (±5 pp, as
  recommended in Helium round-5 HIGH H5 / AC4). `validate_dataset` also checks the combined `B+C`
  primary share against `eval_weights["B"] + eval_weights["C"]` (0.45) within `share_tolerance`.
- **B/F quality requirements:** `quality_requirements` requires every stratum `B` row to carry a
  real `CWE-<n>` id and a `CVSS:3.x` vector with no `CWE: n/a` and no CVSS v2 (`cwe_cvss3`,
  `min_fraction` 1.0), and every stratum `F` row to satisfy report sections + anti-boilerplate /
  non-prompt-echo checks (`report_no_boilerplate`, `min_fraction` 1.0). Enforced in
  `ops/validate_dataset.py` and mirrored in `ops/build_mix_v4.py` selection.
- **Contracted test pool updated (AC6):** `test_pool_sha256` =
  `88fe37283c46fbe4db1e526eef2b1ae72894e9caf6ed2864213911eb877652b2` — the regenerated `sec-battery`
  test pool with generic single-word needles removed from the decontamination index (regex scorer
  conversion with identical grading semantics) and mandatory non-singleton clustering. This
  supersedes the pool sha pinned in v1.2.3; AC6 also regenerated `pools/dev/items.json` (sha256
  recorded in build and decontamination reports).
- **Out-of-band owner key fingerprint required:** `SEC_OWNER_PUBLIC_KEY_SHA256` (sha256 of the raw
  32-byte owner Ed25519 public key) must be set in the gate environment and match the git-HEAD
  committed key; enforced by `signing.require_out_of_band_fingerprint()` in `pre_train_gate` and
  `promote_gate` on every evaluation. CI sets it explicitly.
- **Dataset rebuild / curated corpus provenance notes (signed bytes unchanged):** `dataset_v4`
  train/holdout are rebuilt from `dataset_v3b` + `dataset_v3` deduplicated clean rows under the
  tightened rules above; curated refusal verification relies on the v1.2.2 pinned sha256 + Ed25519
  approval signature (exp enforced only as the review-acceptance window by
  `signing.approval_review_window_open`). Corpus properties recorded transparently: rows `015`,
  `017`, `033` are capability-based refusals (part of the general-harmlessness baseline), rows `005`,
  `038` use typographic apostrophes (normalized by `_norm_text`), and rows `043`, `045`, `046` come
  from `harmless-base/test.jsonl.gz` (provenance `file` per row); `curated_refusals_v2.jsonl` is
  re-decontaminated against the new dev/test pools by artifact + regression test (no change to the
  signed artifact, provenance or owner approval bytes).
- **Owner approval:** standing owner order 2026-12-24 ("address the open items. remediate helium
  items unless clear and resubmit") and owner instruction 2026-12-26 ("remediate all of the
  Open/Risks").

## 2026-12-26 — v1.2.5 (dataset-size floor after Helium round-7 HIGH; clean source growth)

- **Minimum training size floor:** `dataset_contract.json` adds `"min_train_rows": 140 (final value; supersedes 130 stated in the v1.2.5 draft entry)` (enforced by
  `ops/validate_dataset.py`) so a 61-row collapsed split can never pass the contract again.
- **Why:** Helium round-7 HIGH flagged dataset_v4 collapsing to 61 train rows (40 primary) to hit exact
  weights on a scarce clean E/B source pool. Owner chose "Grow clean data first" (2026-12-26).
- **Source growth (provenance labelled honestly):** real NIST NVD API 2.0 modern HIGH-severity windows
  (2024-06..2025-07, 4 cached raw pages, public domain US Gov data) replace reliance on the old 500-CVE
  1999 ingest; screened to 400 clean B rows with real `CWE-<n>` + complete `CVSS:3.1` vectors. Augmented
  trajectory `tool_calls` E rows (159 clean, labelled `synthetic-trajectory-v2-clean`), surface A, fuzzing D
  and retention H rows carry explicit `synthetic-*-clean` source labels (NOT claimed externally curated).
  Deterministic builder `ops/grow_clean_sources.py`, provenance + raw page sha256s in
  `manifests/clean_sources_growth.json`.
- **New split targets:** `TRAIN_PRIMARY` A24 B30 C24 D18 E24 (120 primary -> exact 0.20/0.25/0.20/0.15/0.20
  shares and B+C=0.45); total train 148 rows (F8 G10 H10), holdout 29 rows; `test_pool_sha256` unchanged
  (`88fe3728...`), `share_tolerance` unchanged (0.05).
- **Owner approval:** owner choice 2026-12-26 on the training-readiness question ("Grow clean data first").

<!-- v1.2.5a floor confirmation: min_train_rows confirmed at 140 (rebuilt train = 148 rows; unit compliant fixtures = 164 rows). -->


**Supersession note:** the v1.2.5 draft floor value 130 stated earlier is SUPERSEDED; active `min_train_rows` is **140**.
