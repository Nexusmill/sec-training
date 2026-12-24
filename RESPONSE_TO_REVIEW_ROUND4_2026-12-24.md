# RESPONSE TO REVIEW ROUND 4 (Helium, 2026-12-24)

Response to `REVIEW_ROUND4_2026-12-24.md` (2 CRITICAL, 4 HIGH, 5 MEDIUM, 2 LOW) and the carry-over
open items. Owner order 2026-12-24: "address the open items. remediate helium items unless clear and
resubmit." State: `REGIMEN_SPEC.md` v1.2.0 + `spec/amendments.md` v1.2.1.

## CRITICAL

### C1. Caller-supplied HMAC secrets defeated approval/bypass authentication — FIXED
- New `ops/signing.py`: Ed25519 signatures verified against the PINNED public key
  `spec/owner_ed25519_public.key` (committed, fingerprint `efa1f79d...`). The private key lives outside
  the repository (`~/.nexusmill/sec-owner-ed25519.key`); the verification path has NO key/secret
  override.
- `ops/pre_train_gate.py`: change-spec approval is `<YYYY-MM-DD> <128-hex Ed25519 signature>` over
  `change-spec|approval_free_sha256|tuple_hash|date`; `--owner-secret` removed from the gate and from
  `scripts/train_qwen35_v2.py`.
- `ops/bypasses.py`: entries carry an Ed25519 `owner_sig`; `check()` verifies against the pinned
  public key on every path (`secret_path` gone); `record()` is owner-side and takes `--owner-key`.
- `ops/sign_change_spec.py` signs with the owner private key and the pinned-key message; swaps the
  signature only inside the Owner approval line (LOW fixed).
- Tests: `tests/test_bypasses.py` rewritten for Ed25519 (forged/other-key/tampered signature refused,
  no-secret CLI path gone), gate tests cover wrong-key, multiple-line, future-date, single-use.

### C2. `promote_gate.py` had zero cross-artifact binding and accepted reconstructed provenance — FIXED
- Every artifact must bind to the tuple and to each other:
  - registry: latest row for the tuple must be PENDING, non-smoke (`max_steps == 0`), with real lineage;
    an ACCEPTED/REJECTED/GENESIS row or unknown tuple is refused and appends nothing.
  - verdict: `verdict == IMPROVED`, `replicated is True`, no legacy/invalid reasons, guardrails dict
    non-empty with every value literal `True`, `verdict.tuple_hash == --tuple-hash`, candidate
    `artifact_hash` model sha present.
  - serving gate: `pass is True`, `model_sha256 ==` candidate sha, `models_ini_sha256` present,
    `min_completion_tokens` positive int and met by `measurement.completion_tokens`.
  - export fidelity: `pass is True`, `model_sha256 ==` candidate sha.
  - provenance: verifies, `exact_run_config_match is True`, not `HISTORICAL_RECONSTRUCTED`; base,
    dataset, script, hyperparams_hash, q8 sha and models_ini sha/preset match registry + serving report.
  - portability: each target artifact `pass is True` with `model_sha256 ==` candidate sha, or an active
    bypass bound to the tuple at today's date (subject=tuple_hash).
- `sec_battery/verdict.py` now echoes `tuple_hash` / `serving_hash` from the candidate run so the
  verdict can be bound.
- Tests: `tests/test_promote_gate.py` rewritten (25 cases: binding mismatches, reconstructed
  provenance, smoke/unknown/ACCEPTED tuples, bypass expiry/wrong tuple, registry append).

## HIGH

### H1. `write_genesis()` let a wiped registry pass — FIXED
- `ops/registry.py`: every entry carries `prev_hash` + `entry_hash` (hash chain verified on load);
  a sibling anchor `experiments/registry.jsonl.head` records `{count, head}` and is rewritten on every
  append; the gate requires the anchor (`verify_anchor(required=True)`) and refuses a chain break or
  anchor mismatch; `write_genesis` refuses a non-empty registry AND an existing anchor.
- The existing v1 registry was migrated (`migrate_chain`, 1 entry) and its anchor committed.

### H2. H4 allowlist circumvented by self-authored `curated-refusal-v1` rows — FIXED
- New pinned artifact `spec/curated_refusals_v1.jsonl` (12 pairs, sha256
  `2bc036e42b42abd1...` recorded in `spec/dataset_contract.json` as `refusal_source_artifact` +
  `refusal_source_artifact_sha256`); dated State amendment v1.2.1 records it.
- `ops/validate_dataset.py`: a G row passes only when `source` is in the allowlist AND its normalized
  (prompt, answer) hash is in the pinned artifact (artifact sha mismatch or missing -> no G row passes).
- `ops/build_mix_v4.py` loads the refusals from the artifact (no hardcoded pairs).

### H3. `promote_gate.py` bypass accounting skipped subject, trusted `--date`, omitted registry fields — FIXED
- Bypass check uses `subject=args.tuple_hash` and `date.today()`; `--date` and `--bypasses` CLI
  overrides removed (tests patch the module-level `BYPASSES_PATH`). `bypass_used` and
  `bypass_used_entry_hash` are copied into the registry row and the report.

### H4. dataset_v4 size/quality, template leak, holdout gaps, un-decontaminated holdout, non-atomic writes — FIXED
- `ops/build_mix_v4.py` rewritten:
  - Policy D blocking plus stricter selection guards: template-masked prompt equality (`template_overlap`)
    and answer 5-gram Jaccard >= 0.5 (`answer_overlap`) against every dev/test pool item, and Policy D's
    `exact_answer` check; drop breakdown recorded (`exact_prompt` 19, `template_overlap` 1, `ngram` 1).
  - F rows must be report-formatted AND carry a CWE id and a CVSS 3.x vector (no `CWE: n/a`, no CVSS v2).
  - G rows from the pinned artifact; H sampled deterministically.
  - Primary strata rebalanced to the contract weights at a larger size: train primary A17 B67 C62 D23
    E9 = 178 (shares .0955/.3764/.3483/.1292/.0506), plus F10 G10 H2 -> 200 train rows.
  - Holdout covers every stratum: A2 B4 C4 D3 E3 + F2 G2 H2 = 22 rows (0.11 of train), 0.8 prompt
    n-gram near-duplicate guard against train, and `decontaminate` runs on the holdout too.
  - Writes to a temp dir and promotes only after contract + Policy D pass on BOTH train and holdout;
    no merged `train.jsonl` is written; `artifacts/dataset_v4_build_report.json` records source path +
    sha256, seed, pool shas, contract sha, per-kind drop counts and dropped row hashes.
- Rebuilt: train_split 200 rows sha `f43c18f32d1bf180...`, holdout 22 rows; contract PASS; Policy D
  CLEAN on train (blocking 0; informational 890) and on holdout (blocking 0; informational 98);
  template-mask all_pass and render-parity pass at the new sha (server_model `qwen35-4b-cyber-v1-q8_0`).
  The holdout near-duplicate guard is GLOBAL (every holdout prompt is compared with every train prompt across all strata).

## MEDIUM

### M1. Unhashed training flags and unvalidated hyperparameter ranges — FIXED
- `--max-steps` and `--no-merge` CLI flags removed; `max_steps` is read from `--hyperparams`
  (default 0) and recorded on the registry entry with a `smoke` flag; `promote_gate` refuses smoke
  tuples. `validate_hyperparams` enforces finite positive `lr`, `epochs/batch/maxlen >= 1`,
  `seed >= 0`, `max_steps >= 0`, unit-range ratios.

### M2. `_mask_parity_violation` laxity — FIXED
- Requires non-empty `model` strings equal on both reports, a meaningful `server_model` (len >= 3, not
  "x"), integer (non-bool) `per_stratum >= 2`, and `assistant_turn_suffix` matching
  `^<\|[A-Za-z0-9_]+\|>\n?$`. Parity regenerated with `server_model=qwen35-4b-cyber-v1-q8_0`.

### M3. Change-spec approval multiple lines / date validation — FIXED
- More than one `Owner approval:` line is refused; the date is parsed with `date.fromisoformat`, must
  be strictly after the latest prior rejection and not in the future.

### M4. `_has_report_sections` duplicates and prompt clause leak — FIXED
- Section names are a set (duplicates no longer count); `SECTIONS_PROMPT_RE` stops at "including"/
  "with" clauses; a `Name: value` line counts only when `Name` is a prompt-named section; the answer
  still needs a CWE or CVSS identifier. Tests added.

### M5. Manifest/Section A metadata — FIXED
- `artifacts/dataset_v4_build_report.json` (source sha, seed, pool shas, contract sha, drop breakdown
  and dropped row hashes, train/holdout shas, decontamination counts); pool paths are CLI flags; H uses
  `_sample`.

### M6. Carry-over round-3 gaps — FIXED EXCEPT NEEDLE CLEANUP (PARTIAL, disclosed)
- H1 pool (sec-battery `3d507f2`): cluster ids from the tables (shared concept families, e.g.
  `A-scan-parse`), 84 items per primary stratum (n_primary 420, 624 total), intra-pool and dev-pool
  5-gram Jaccard >= 0.8 near-duplicate checks in `check_items()`, template paraphrasing so zero pairs
  remain, `sec_battery.stats.power_mcnemar_clustered` (rho 0.1) with achieved power **0.870 >= 0.85**,
  all 30 executable graders tested with correct + wrong solutions. Pool sha `239e72e37572e2ff...`.
  STILL OPEN: generic single-word needles remain (e.g. `check`, `list` in the dev pool; several test-pool
  contains_any sets still carry generic words), so the decontamination report's informational needle
  counts stay high; this item is NOT closed.
- M2 serving gate: `ops/serving_bench_gate.py` now records `model_sha256`, `models_ini_sha256`,
  `min_completion_tokens` (= probe tokens) and checks `completion_tokens >= min_completion_tokens`.
  Shipped preset rerun 3x: 225.38 / 232.96 / 217.99 tok/s (median 225.38, 3/3 PASS) with the new fields.
- M5 `ops/split_holdout.py`: disabled stub (like the v1 trainer) pointing at `build_mix_v4.py`.
- L2 `sec_battery/verdict.py`: missing/non-integer `veto_failures` or `canary_hits` on any run makes the
  verdict INVALID (fail closed).

## LOW
- `sign_change_spec.py` global replace: fixed (signature substituted only in the Owner approval line).
- Test coverage / drift: `tests/test_bypasses.py`, `test_promote_gate.py`, `test_registry_gate.py`,
  `test_validate_dataset.py`, `test_gen_test_pool.py`, `test_verdict.py` updated; process artifact
  wording corrected (not a clearance).

## STATE / ARTIFACTS
- sec-battery `3d507f2` (verdict + pool + stats + tests; 150 tests pass).
- sec-training: this commit (Ed25519 signing, registry chain+anchor, gate/trainer/promote hardening,
  dataset_v4 rebuild + reports, serving gate fields, split_holdout stub, State v1.2.1, review + response).
- Provenance envelope rebuilt for the new pool (sha `239e72e3...`): verify OK,
  envelope_hash `e4239af6d9fb2eb8...`; `exact_run_config_match` stays false and
  `lineage_status HISTORICAL_RECONSTRUCTED` for the historical v1 run. NOTE: the script block now
  records the current disabled stub `scripts/train_qwen35_v1.py` (sha b497d6bd...), not the historical
  training script (a76fde8c...); the note records this explicitly.
- Tests at HEAD: sec-training 146 passed; sec-battery 150 passed.
- Open by owner order: portability runners (after training). Not implemented.
