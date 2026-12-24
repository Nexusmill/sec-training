# COLIBRI PROCESS REVIEW — sec-training ops enforcers arc (escalation valve)

- **Unit:** the staged code set of the sec-training round-2 ops tranche, part 2: ops/check_template_masks.py, ops/decontaminate.py, ops/export_fidelity.py, ops/provenance.py, ops/render_parity.py, ops/serving_bench_gate.py, ops/validate_dataset.py, spec/dataset_contract.json, spec/fidelity_text.txt.
- **Arc id:** b7859a5aa8eeb2f1 (artifact tag `b7859a5a`).
- **Date:** 2026-12-24. **Mode:** process (escalation valve: 3 gate rounds without CLEAR on this arc).
- **Reviewer:** in-session builder agent (local reviewer per G37), self-review of the arc's process and bytes.
- **Freshness (G36):** reviewed bytes are the current worktree bytes; sha256 recorded below.

## Reviewed bytes (sha256, current)

- `ops/check_template_masks.py` — `6f2a4846faee4ed92edea587dc5f8207d956fd672657563ab9cb9d9cac7f54b3`
- `ops/decontaminate.py` — `af60fad995e74b288837f5f481d742a1e8da56ef46279626534ad195d2fd7c8e`
- `ops/export_fidelity.py` — `54780b2cf8460ca2dc7587f4a1e6d72b13d3fe770ebf16c40ba4290883523bdd`
- `ops/provenance.py` — `a5db73e2ab06282bef9cf697cb6cadb312b3cc6b45c51a09078ebbea65ee6b04`
- `ops/render_parity.py` — `944a116c657da7683815d27b22c9b0286f2a9a5708d647e57b631b2a679bcfe9`
- `ops/serving_bench_gate.py` — `7a8bc78dd9fceaa57b16b30905191807e4e9c8372864f58de00c22906fec9194`
- `ops/validate_dataset.py` — `36e8f182b3ff68d359bdb8b1046424d9e269c762d1a159b18e218d6c09f18a8a`
- `spec/dataset_contract.json` — `7384c6095e37314d2517ebeeee14d20a066753d871cc3fa6f8d27b6a7d4afdc9`
- `spec/fidelity_text.txt` — `8295789bb45f0963c79b273761992245a7450e40ff52152cc5cf74bd098cd8eb`

## Why the arc escalated (3 rounds without CLEAR)

1. **gate_20261224-053824 (BLOCK, HIGH + MEDIUM).**
   - HIGH: `ops/decontaminate.py` `_pool_text` appended the scorer strings to the pool text, so a
     verbatim copy of an eval prompt no longer matched the exact check and the n-gram Jaccard fell
     below 0.8. **Fixed:** `_pool_prompt` is prompt-only for exact/n-gram; `_pool_ident_text`
     (prompt + scorer strings) is used only for identifier extraction; test
     `test_verbatim_prompt_copy_still_exact_even_with_a_big_scorer`.
   - MEDIUM: needles included format labels, compliance markers and forbidden lists, so every row was
     a hit. **Fixed:** needles come from the answer-key fields only (needles / gold / required_tools,
     length >= 4); test `test_format_labels_and_refusal_terms_are_not_needles`. Stored hit examples are
     ordered exact -> ngram -> identifier -> needle before the cap.
2. **gate_20261224-054132 (WARN->BLOCK, 2 LOW).** `_scorer_answer_strings` dropped a string-valued
   answer key; the engine-binary hashing block ran outside a try. **Fixed:** a plain string value is
   accepted; the hashing loop is guarded.
3. **gate_20261224-054247 (WARN->BLOCK, 2 LOW).** a missing engine binary was recorded as `None`
   without failing the gate. **Fixed:** a missing `llama-perplexity.exe` / `llama-completion.exe`
   records a reason and sets `ok = False`; the export-fidelity test stubs create the two binaries.

4. **gate_20261224-054445 (BLOCK, MEDIUM + 5 LOW).**
   - MEDIUM: a pool file that loads zero items passed silently. **Fixed:** an empty pool is an
     error and the check continues to the next pool; test `test_empty_pool_fails_closed`.
   - LOW: `text_file_sha256` was computed outside a try. **Fixed:** guarded, a reason recorded.
   - LOW: the sampling try caught only ValueError. **Fixed:** also AttributeError/TypeError.
   - LOW: short needles matched as bare substrings ("high" in "highlighted"). **Fixed:** whole-word
     regex match; test `test_short_needle_matches_whole_words_only`.
   - LOW: the artifact named `format_min_fraction` as a validator symbol; the code reads a
     per-format minimum fraction from the contract. **Fixed:** the wording now says that.
   - LOW: `ops/validate_dataset.py` hardcoded a Windows user path for the battery config.
     **Fixed:** `default_battery_config()` resolves `SEC_BATTERY_CONFIG` then the sibling
     `sec-battery/config/default.json`, else fails closed; test `test_missing_battery_config_fails_closed`.

## Local review pass (colibri-review, in-session, current bytes)

- `ops/decontaminate.py`: exact compares row prompt/answer/combined against the pool prompt only;
  n-gram compares row grams against the pool prompt grams; identifiers scan prompt + scorer strings;
  needles scan the answer-key strings; counts are computed over the full hit list before the cap;
  `ok` uses the full hit total; empty pool list fails closed.
- `ops/validate_dataset.py`: shares over A-E rows with `min_share_floor`; a per-format minimum fraction from the contract (0.5); holdout fraction, stratum coverage and 5-gram near-duplicates; battery
  `primary_weights` missing or mismatched fails closed.
- `ops/provenance.py`: `git_head` = the script's authoring commit; `repo_head_at_build`; mandatory
  keys; `verify_envelope` recomputes every hash and the models.ini stanza.
- `ops/render_parity.py` / `ops/check_template_masks.py`: stratified sampling inside a try
  (`--per-stratum 0` -> `error:` + exit 1); dataset sha + chat template sha recorded; full
  conversation parity closes on the template's own assistant end-of-turn suffix.
- `ops/serving_bench_gate.py`: `spec_check` allowlist; sampling/parallel flags forwarded; the
  server command is built inside a try and a failure is a DENY reason.
- `ops/export_fidelity.py`: text + engine binary sha256 recorded; missing/unreadable binary, failed
  perplexity or failed smoke each fail closed with a reason.
- `spec/dataset_contract.json` / `spec/fidelity_text.txt`: the dict-form rules are the ones the
  validator reads; the fidelity corpus is 2,204 tokens (4 chunks), no training rows.

## Findings from this pass

None at MEDIUM or above.

## Verification

- `python -m unittest discover -s tests` (sec-training): 112 tests OK, run 2026-12-24 after these fixes.

## Verdict

The ops enforcer set is shippable: the three rounds' findings are fixed in the current bytes and the
fail-closed paths are traced end to end.
