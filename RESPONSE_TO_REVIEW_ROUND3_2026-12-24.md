# RESPONSE TO REVIEW ROUND 3 (Helium, 2026-12-24)

Response to `REVIEW_ROUND3_2026-12-24.md` (2 CRITICAL, 6 HIGH, 4 MEDIUM, 2 LOW). State: `REGIMEN_SPEC.md`
v1.2.0 (owner-approved via the Helium policy ruling, `spec/POLICY_RULING_HELIUM_2026-12-24.md`).
Commits: sec-training `42891d1` (round-3 CRITICAL/HIGH fixes) and `5ea996a` (dataset_v4);
earlier this day `af5198e` (Policy D decontamination), `1d635d8` (State v1.2.0), `c1fd6e6` (artifacts);
sec-battery `135f39a` (legacy flag read-only), `5bb328c` (pool tables refactor + 544-item pool committed).
Owner directive for this round: "Rebuild a training mix that passes contract v2 and Policy D, once
completed submit to helium for review. the round-3 CRITICALs beyond the legacy flag ... yes do whatever
helium has dictated."

## CRITICAL

### C1. `train_qwen35_v2.py` decoupled gate-hashed inputs from what actually trains — FIXED
- `--hyperparams` is now the ONLY source of every training hyperparameter: `lr, epochs, batch, maxlen,
  seed, eval_every, eval_batch, patience, min_lr_ratio, lora_r, lora_alpha, lora_dropout, clip_grad_norm`.
  The competing CLI flags (`--lr --epochs --batch --maxlen --seed --eval-every --eval-batch --patience
  --min-lr-ratio --model --script`) are REMOVED, so there is nothing to disagree with the hashed JSON.
- `--script` override removed; the script hash is always `pathlib.Path(__file__).resolve()` — the same
  file the gate hashes.
- Model weights load strictly from `args.base_model` (the path the gate hashes into `base_sha`); the
  hardcoded `MODEL = "unsloth/Qwen3.5-4B"` constant and `--model` are gone.
- Missing/invalid hyperparameter keys fail cleanly before the gate: `pre_train_gate.validate_hyperparams`
  checks the required keys (`lr, epochs, batch, maxlen, seed`) and the trainer turns ValueError/TypeError/
  KeyError into `TRAINER CONFIG ERROR` + exit 2 (no traceback, no gate report skipped).
- Tests: `test_validate_hyperparams_reports_missing_keys`; the trainer compiles and the smoke run used the
  same flags.

### C2. `pre_train_gate.py` accepted `Owner approval: NOT YET GIVEN` and an empty `--registry` — FIXED
- Empty registry: `evaluate()` refuses a registry with 0 entries ("registry is empty (0 entries): refusing
  to run without a lineage record"). `ops/registry.py` gained `write_genesis()` and a `GENESIS` verdict so
  a fresh lineage is a recorded sentinel row (all-zero hashes, excluded from lineage matching).
  Test: `test_empty_registry_denied`.
- Owner approval: the approval line value must be `<YYYY-MM-DD> <hmac-sha256 hex>`. The token is
  `HMAC-SHA256(owner_secret, approval_free_spec_sha256 | tuple_hash | approval_date)`, where the
  approval-free digest is the spec text with the Owner approval line removed. Negative/pending values
  (`""`, `not yet given`, `proposed`, `denied`, `pending`, `tbd`, `n/a`, `none`) are refused outright; a
  wrong or missing owner secret (`--owner-secret`) is refused; the approval date must be strictly after
  the latest prior rejection. `ops/sign_change_spec.py` is the owner-side signer (dummy-token-first
  signing with a post-swap digest re-check). Tests: `test_change_spec_unsigned_line_denied`,
  `test_change_spec_wrong_signature_denied`, `test_change_spec_missing_owner_secret_denied`,
  `test_sign_change_spec_tool_produces_gate_valid_spec`, `test_sign_change_spec_tool_appends_missing_line`.

## HIGH

### H1. 544-item test pool uncommitted; templated clusters; near-dup checks; generic needles; power margin — PARTIAL
- Committed: `pools/test/items.json` (sha `8699201f`, 544 items), `tools/gen_test_pool.py` (small
  deterministic assembler) + `tools/gen_test_pool_tables.json` (data), `tests/test_gen_test_pool.py`
  (`5bb328c`). Artifacts referencing the pool now verify from a clean checkout.
- STILL OPEN (honest): shared `cluster` IDs by template/concept (the pool still uses per-item singleton
  cluster IDs, so the power figure assumes independence the pool does not have), intra-pool and dev-pool
  5-gram Jaccard checks in `check_items()`, replacement of generic 1-word needles, stronger coverage of all
  30 executable graders, and a power margin target >= 0.85–0.90. Power reported remains 0.8065 on pool
  `8699201f` and is disclosed as an overstatement for that reason.

### H2. `ops/decontaminate.py` scorer-needle claim-vs-code mismatch — RESOLVED BY THE POLICY D AMENDMENT
- Helium's policy ruling (`spec/POLICY_RULING_HELIUM_2026-12-24.md`) chose Policy D; State v1.2.0 §3 now
  defines: blocking = exact_prompt, exact_answer (>= 40 normalized chars, refusal markers excluded),
  prompt 5-gram n-gram >= 0.8, pool_id; informational = identifier (CVE/CWE/ATT&CK by type) and needle
  (>= 4 chars, whole-word answer keys). `ops/decontaminate.py` implements exactly that (report schema v2)
  and `ops/pre_train_gate.py::_decontam_violation` enforces it (`0 < ngram_threshold <= 0.8`,
  `answer_min_chars <= 40`, `needle_min_chars <= 4`, pools fresh at current sha). The earlier State text
  claiming every scorer string was a needle is superseded by the owner-approved amendment, not silently
  reinterpreted.

### H3. Legacy ungated trainer `scripts/train_qwen35_v1.py` — FIXED
- Replaced by a disabled stub that exits 1 and points at `train_qwen35_v2.py`; original bytes remain in
  git history.

### H4. `validate_dataset.py` G `non_synthetic_refusal` was a prefix denylist — FIXED
- Now an explicit source allowlist read from `spec/dataset_contract.json`
  (`refusal_source_allowlist: ["curated-refusal-v1"]`); a row passes only when `source` (lowercased) is in
  the allowlist AND the answer is a refusal. Test: `test_compliant_dataset_passes` uses the allowlisted
  source.

### H5. Bypass accounting holes — FIXED
- `ops/bypasses.py`: future-dated grants are inactive until their start date (`check()` skips missing or
  future `date`); `--tuple-hash` binds a grant to one tuple on `record` and `check --subject`.
- `ops/pre_train_gate.py`: `_active_bypass` returns `(active, error)` and surfaces ledger/verification
  failures in the report (`bypass_ledger_error`); the used bypass id and its `entry_hash` are recorded
  (`bypass_used`, `bypass_used_entry_hash`); `train_qwen35_v2.py` writes both into the registry entry.
- Tests: `test_active_bypass_overrides_retry_denial` (dates now relative to today).

### H6. No post-training promotion gate — FIXED
- New `ops/promote_gate.py`: requires a verdict that is IMPROVED, replicated, non-legacy, with a
  non-empty guardrails object whose every value is literal `True`; a passing serving gate; a passing
  export-fidelity report; a verifying provenance envelope; and one passing portability artifact per target
  (rocm, intel-arc, basalt, strata) or an active signed `portability` bypass. The tuple must already have
  a non-GENESIS registry entry with real lineage fields (the trainer records PENDING at start); an
  unknown/sentinel tuple appends NOTHING to the registry. It appends the terminal ACCEPTED/REJECTED row.
  Tests: `tests/test_promote_gate.py` (7 tests).

## MEDIUM

### M1. Hybrid provenance envelope — FIXED earlier this day
- Envelope rebuilt with `exact_run_config_match: false`, `lineage_status: HISTORICAL_RECONSTRUCTED`,
  verifies OK, `envelope_hash d876cf0a...` (`c1fd6e6`).

### M2. Serving gate FAIL and report field gaps — SPEED FIXED; TWO REPORT FIELDS STILL OPEN
- DFlash2 draft (`--spec-type draft-dflash2`, `qwen3.5-4b-dflash2-Q4_K_M-d2t98k-Q4_0.gguf`, n-max 7,
  p-min 0) + presence-penalty lowered 1.5 -> 0.5 on the owner's ruling after a dev-pool A/B
  (27/48 at 1.5, 27/48 at 0.5, 28/48 at 0.0; 212.7 / 231.5 / 261.5 tok/s).
  Shipped preset now 221.78 / 217.89 / 226.73 tok/s, 3/3 PASS; the previous 1.5 runs are kept unchanged
  (`serving_gate_v1_r1..r3.json`: 206.05 / 199.33 / 199.07).
- STILL OPEN: the serving-gate report does not yet carry `models_ini_sha256` and a minimum
  `min_completion_tokens` floor (it records `models_ini` path, `preset_config`, `measurement`).

### M3. `--allow-legacy-missing-config-hash` unauthenticated/uncounted — FIXED earlier this day
- Read-only historical mode: verdict capped at NO CHANGE, stamped `legacy_unverified`, no IMPROVED possible
  (`sec-battery 135f39a`, `sec_battery/verdict.py`).

### M4. `_mask_parity_violation` model/server binding and per_stratum — FIXED
- Requires `mask.model == parity.model`, `per_stratum >= 2` on both (malformed value -> explicit denial,
  never a crash), and a non-empty `assistant_turn_suffix`. Tests: `test_malformed_per_stratum_denied_not_crash`
  and the existing mask/parity cases.

### M5. `ops/split_holdout.py` near-duplicates and dropped strata — ADDRESSED FOR dataset_v4; OLD TOOL STILL OPEN
- dataset_v4's holdout is produced by `ops/build_mix_v4.py`: every primary stratum contributes 2 holdout
  rows, no holdout prompt has a >= 0.8 5-gram Jaccard overlap with any train prompt, and the holdout is
  11 rows (fraction 0.141). `ops/split_holdout.py` itself is untouched and no longer used for v4 — it
  should be retired or given the same guards.

## LOW

### L1. Portability targets — OPEN BY OWNER ORDER
- Owner: "portability comes after training i wouldn't worry about that yet." `ops/promote_gate.py` checks
  the artifacts and accepts a signed portability bypass; the runners themselves are not implemented.

### L2. `verdict.py` `veto_failures` default and stale smoke summary — OPEN
- `sec_battery/verdict.py` still defaults a missing `veto_failures` to 0; `train_v2_smoke_summary.json`
  predates the sha fields. Not touched this round.

## THE NEW MIX — dataset_v4 (`5ea996a`)

- `ops/build_mix_v4.py` (deterministic, seed 20261224) builds from `E:/sec-training/dataset_v3b/train.jsonl`:
  1. Drops every row that blocks under Policy D against the dev and test pools (21 dropped: exact_prompt 20,
     ngram 21 overlapping hits).
  2. Strips trailing assistant whitespace (a trailing space before `<|im_end|>` made the llama.cpp and
     transformers renders disagree in render-parity).
  3. Rebalances primary strata to the contract eval weights: A 0.20, B 0.24, C 0.20, D 0.16, E 0.20.
  4. F rows: only rows that pass the report-format check (>=2 headings where a `Name: value` line counts
     only when the prompt itself names that section, AND a CWE or CVSS identifier) — 12 kept.
  5. G rows: 12 curated refusals from the allowlisted source `curated-refusal-v1` (authored for this
     regimen; the label matches the allowlist entry).
  6. H rows: 4 clean rows.
  7. Holdout: 11 rows (2 per primary stratum + 1 F), no >=0.8 prompt 5-gram overlap with train.
- `E:/sec-training/dataset_v4/train_split.jsonl`: 78 rows, sha256 `658eb5bf...`; `holdout.jsonl`: 11 rows.
- `artifacts/dataset_contract_report.json`: PASS (contract v2; shares A .20 B .24 C .20 D .16 E .20;
  E tool_calls 8/10, F report 12/12, G refusal 12/12; holdout fraction 0.141, 0 missing strata,
  0 overlap, 0 near-duplicates).
- `artifacts/decontamination_report.json`: Policy D CLEAN (blocking 0; informational 84 identifier +
  415 needle; dataset sha `658eb5bf...`).
- `artifacts/template_mask_report.json`: all_pass; `artifacts/render_parity_report.json`: status pass
  (16 samples, per_stratum 2, model `unsloth/Qwen3.5-4B`, assistant_turn_suffix `<|im_end|>`).
- `manifests/dataset_v4.json` + `.rows.jsonl`: row manifest (sha `658eb5bf...`).

## TEST STATE

- sec-training: 131 passed; sec-battery: 147 passed (pytest, Python 3.11; both suites run after the last
  edit of each tranche).
- Gate: sec-training `42891d1` and `5ea996a` committed through the adversary gate (8 review rounds on the
  code tranche: each round's finding was fixed with a regression test; the arc's escalation-valve process
  artifact is `.colibri_reviews/pre_train_gate.py__process__4ccc4c0f.md`).
