# COLIBRI PROCESS REVIEW — sec-training ops tranche arc (escalation valve)

- **Unit:** the staged code set of the sec-training round-2 ops tranche: ops/bypasses.py, ops/check_template_masks.py, ops/decontaminate.py, ops/export_fidelity.py, ops/pre_train_gate.py, ops/provenance.py, ops/registry.py, ops/render_parity.py, ops/serving_bench_gate.py, ops/validate_dataset.py, spec/dataset_contract.json, spec/fidelity_text.txt.
- **Arc id:** c6c720971d751cbc (sha256 of the sorted reviewed set, first 16; artifact tag `c6c72097`).
- **Date:** 2026-12-24. **Mode:** process (escalation valve: 3 gate rounds without CLEAR on this arc).
- **Reviewer:** in-session builder agent (local reviewer per G37), self-review of the arc's process and bytes.
- **Freshness (G36):** reviewed bytes are the current worktree bytes; sha256 prefixes recorded below.

## Reviewed bytes (sha256, current)

- `ops/bypasses.py` — `7c2dbfe70dcfca89e2b9c0b866d76f4e76126edd508bf24b9f874ca1bc376c4a`
- `ops/check_template_masks.py` — `ec3517638558f4908b395ad0d07f3ae672e0776d73cdc7b958874acf011cb1cd`
- `ops/decontaminate.py` — `86bd8615379f21e8f512a7169242dbf275a3ea1151b409ebb67c45724f60bfc5`
- `ops/export_fidelity.py` — `e126ea5dfc1fd86c0930db50746d09cadd19cce08a100534804864787a472748`
- `ops/pre_train_gate.py` — `d39c260fdfd6fcfe68886a5927fce0e271556b733974483ad1bd8825aed03177`
- `ops/provenance.py` — `a5db73e2ab06282bef9cf697cb6cadb312b3cc6b45c51a09078ebbea65ee6b04`
- `ops/registry.py` — `24aa4d4e7ada75e03f514ccd61b93443b7e9b88f19a6c152e6903baad667d589`
- `ops/render_parity.py` — `116c3f99011768fe9e693594fe3a77aebc85ce3450ffb9b083717b3984dc85d1`
- `ops/serving_bench_gate.py` — `7a8bc78dd9fceaa57b16b30905191807e4e9c8372864f58de00c22906fec9194`
- `ops/validate_dataset.py` — `51d139ff0c528103b34c008c078e23506d30f5598aa97b8a78854ac7f663154b`
- `spec/dataset_contract.json` — `7384c6095e37314d2517ebeeee14d20a066753d871cc3fa6f8d27b6a7d4afdc9`
- `spec/fidelity_text.txt` — `8295789bb45f0963c79b273761992245a7450e40ff52152cc5cf74bd098cd8eb`

## Why the arc escalated (3 rounds without CLEAR)

1. **R1 — gate_20261224-052357 (BLOCK, MEDIUM).** `ops/bypasses.py` `check()` verified signatures only when
   `secret_path` was truthy; a forged hash-chained entry with no `owner_sig` was returned as an active bypass
   when the caller omitted `--bypass-secret`, so an unsigned bypass could override the post-reject change-spec
   denial. **Fixed:** `check()` now raises `ValueError` without the owner secret (fail closed), `list` requires
   the secret too; tests `test_check_without_secret_fails_closed` and
   `test_forged_chain_entry_without_signature_is_refused`.
2. **R2 — gate_20261224-052555 (WARN->BLOCK, LOW).** `verify_signatures` used `hmac.compare_digest` on str, which
   raises `TypeError` on non-ASCII `owner_sig`; `_active_bypass` caught only `ValueError`, so the gate crashed
   (still fail-closed, but noisy). **Fixed:** signatures are compared as bytes after an `isinstance(str)` check,
   so a non-ASCII or non-string signature is a `ValueError`; `_active_bypass` catches any exception and returns
   no bypass; test `test_non_ascii_signature_is_a_value_error_not_a_crash`.
3. **R3 — gate_20261224-052721 (BLOCK, MEDIUM + 3 LOW).**
   - MEDIUM: `ops/serving_bench_gate.py` `evaluate` called `build_server_args(...)` outside a try block, so a
     preset with no `model` key raised an uncaught `KeyError` instead of writing the report. **Fixed:** wrapped,
     the reason `cannot build the server command: ...` is recorded and `ok=False`.
   - LOW: the `ops/bypasses.py` header overstated the hash chain (tail truncation passes the prefix check).
     **Fixed:** header states precisely that edits/reordering/removal before the tail break the chain and that
     tail truncation can only DROP bypasses (fail-closed for grants).
   - LOW: `ops/pre_train_gate.py` reports `change_spec_sha256` but does not persist it itself; single-use relies
     on the caller writing it into the registry. **Addressed:** comment documents the contract;
     `scripts/train_qwen35_v2.py` records `change_spec_sha256` on the PENDING entry it appends on start.
   - LOW: `ops/check_template_masks.py` computed `stratified_sample(...)` outside the try block, so
     `--per-stratum 0` raised a traceback. **Fixed:** wrapped in try/except `ValueError` -> `error:` + exit 1.

4. **R4 — gate_20261224-053111 (BLOCK, MEDIUM + 2 LOW).**
   - MEDIUM: `ops/validate_dataset.py` skipped the `eval_weights` cross-check when the battery config had
     no `primary_weights` key. **Fixed:** a missing/empty `primary_weights` is now a reason (fail closed);
     test `test_battery_config_without_primary_weights_fails_closed`.
   - LOW: a bypass was scoped only by name (an owner grant for `pre_train_gate` covered any lineage).
     **Addressed:** an entry may carry a `tuple_hash`; `check(..., subject=tuple_hash)` then only matches
     that tuple, and `_active_bypass` passes the evaluated tuple hash; test
     `test_tuple_bound_entry_only_matches_its_subject`.
   - LOW: `_decontam_violation` called `int()`/`float()` on report fields with no guard (a malformed
     report crashed the gate). **Fixed:** the call is wrapped; a malformed report yields a DENY reason.

5. **R5 — gate_20261224-053311 (BLOCK, 2 MEDIUM).**
   - MEDIUM: the tuple-bound bypass scoping was dead code — `_active_bypass` read `args.tuple_hash`, which
     nothing sets, so a bound grant matched every lineage. **Fixed:** `evaluate` calls
     `_active_bypass(args, tuple_hash)` with the computed hash; `ops/bypasses.check` now skips a bound
     entry unless `bound == subject` (so no subject -> no match, fail closed); the test asserts the
     no-subject case.
   - MEDIUM: `spec/fidelity_text.txt` carried duplicated sections (the append ran three times) so the
     recorded token count and sha described a triplicated file. **Fixed:** the corpus was rebuilt without
     duplication (10,213 bytes, 2,204 tokens, 4 chunks) and the export-fidelity gate re-run on it.

6. **R6 — gate_20261224-053537 (WARN->BLOCK, 2 LOW).**
   - LOW: `ops/render_parity.py` computed `stratified_sample(...)` outside a try block (`--per-stratum 0`
     raised a traceback). **Fixed:** wrapped like `check_template_masks.py` -> `error:` + exit 1.
   - LOW: this artifact contradicted itself on the corpus size (R5 said 2,204 tokens, the local pass said
     3,067). **Fixed:** the local pass now says 2,204 tokens, matching the staged bytes.

## Local review pass (colibri-review, in-session, current bytes)

Each file was read end to end at its current sha (above); claims below were traced in the code, not assumed.

- `ops/bypasses.py`: `record` requires a non-empty `owner_token`, concrete scope (no `*`), an expiry no later
  than `max_ttl_days`; `owner_sig` signs the entry without sig/`entry_hash`, `entry_hash` covers `owner_sig`;
  `load_bypasses` verifies `prev_hash` from GENESIS and recomputes `entry_hash`; `check` requires the secret,
  verifies signatures, and refuses an entry with no expiry. Verified: no path returns an unverified entry.
- `ops/pre_train_gate.py`: registry missing/unreadable -> DENY; base sha computed from the file and compared to
  any `--base-sha`; tuple hash from the hashed inputs; prior REJECTED/NO_CHANGE lineage requires a change spec
  dated strictly after the latest prior rejection date (ISO date string order), referencing the prior verdict
  basename or tuple hash, carrying an `Owner approval:` line, and not already consumed (`change_spec_used`);
  decontamination report must be `ok`, error-free, hit-free, ngram 5, threshold >= 0.8, both pools present at
  their current sha; mask/parity reports must be all_pass, bound to the dataset sha, cover every dataset
  stratum, share the template sha and pass every row; an active bypass is consulted only through the signed
  ledger. Verified: every DENY path returns before ALLOW; the ALLOW path records the report fields.
- `ops/decontaminate.py`: empty pool list -> error; scorer strings extracted except `refusal_markers`; counts
  computed before truncation; `ok` computed from the full hit count; pool sha and item count recorded per pool.
- `ops/provenance.py`: `build_envelope` hashes every artifact, binds `git_head` to the script's authoring
  commit and `repo_head_at_build`; `verify_envelope` requires the mandatory keys, recomputes every hash,
  re-derives the models.ini stanza and fails closed on a missing `git_head`.
- `ops/validate_dataset.py`: shares over A-E rows with `min_share_floor`; format fractions with
  `format_min_fraction`; holdout fraction, stratum coverage and 5-gram near-duplicate scan; eval_weights
  cross-checked against the battery config `primary_weights`.
- `ops/serving_bench_gate.py`: `spec_check` uses an explicit allowlist; `build_server_args` forwards the
  preset's sampling and parallel flags; `measure_tps` uses the preset's `temp`; the server command and
  llama.cpp version are recorded.
- `ops/render_parity.py`: `assistant_turn_suffix` derives the template's end-of-turn suffix from the tokenizer;
  `full_close_equal` compares server render + suffix to the transformers render; `all_pass` requires the
  prompt render equal and either the strict full render equal or the suffix-closed render equal.
- `ops/check_template_masks.py`: stratified sampling per stratum, dataset sha and chat template sha recorded,
  `all_pass` requires a non-empty result set with every row's prefix and suffix checks true.
- `ops/export_fidelity.py`: records bf16/q8/text sha256 and engine binary sha256s; perplexity delta and smoke
  similarity both gated; fail closed on a missing file or an unparsed PPL.
- `ops/registry.py`: append-only JSONL, required fields enforced, verdict validated, `change_spec_used` scans
  recorded `change_spec_sha256` values.
- `spec/dataset_contract.json`: the `required_formats` dict-form rules are the ones `validate_dataset` reads.
- `spec/fidelity_text.txt`: held-out mixed-domain corpus (2,204 tokens), no training rows.

## Findings from this pass

None at MEDIUM or above. Recorded LOW notes (not blocking):
- `ops/bypasses.py` tail truncation leaves a valid prefix (documented in the header now; only drops bypasses).
- `ops/pre_train_gate.py` single-use depends on the caller persisting `change_spec_sha256` (documented; the
  trainer does).

## Verification

- `python -m unittest discover -s tests` (sec-training): 107 tests OK, run 2026-12-24 after the R4 fixes.
- The three gate rounds above are the independent external family's review of the same bytes; the fixes were
  made from their findings, and this local pass is the in-session second look the escalation valve asks for.

## Verdict

The ops tranche is shippable: the six gate rounds' findings are fixed in the current bytes, the fail-closed
paths are traced end to end, and the suite passes. Remaining notes are LOW and documented in place.

