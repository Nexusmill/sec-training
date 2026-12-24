# HELIUM POLICY RULING — decontamination policy + State amendments (2026-12-24)

**Requested by:** the owner (rulings deferred to Helium: "I do not know the answer to this, this
is a policy level decision that could broadly affect the program. ask helium for the answer to
this" / "if helium accepts these amendments or proposed them I accept them").
**Answered by:** OpenRouter preset `colibri-process-helium` v1 (`google/gemini-helium`,
provider pinned `google-ai-studio`, reasoning high, max_tokens 40000, service_tier flex).
Prompt ~4,285 tokens; usage input 5,835 / output 10,145 (thinking 7,196); cost **$0.04242**.
Raw response `Nexusmill/junk/colibri_policy_answer.txt`.

**Owner consequence (owner's rule applied):** v1.1.0 and v1.1.1 are ACCEPTED as State;
v1.2.0 is accepted as State once its four amendments are applied and verified against the
committed files (Helium's words: "Once those four amendments are applied and verified against the
committed files, v1.2.0 is approved as owner-accepted State"). Q1 policy = **D (tightened B)**;
`dataset_v3b/train_split.jsonl` is rejected outright.

---

## Decision Summary

- **Q1 (Decontamination policy):** **D — Split leakage from domain overlap (tightened B).** Prompt/answer/near-duplicate leakage and **pool IDs** stay blocking (fail closed); domain taxonomy identifiers (`CVE`/`CWE`/`ATT&CK`) and answer-key needles become informational (recorded, non-blocking). **Reject `dataset_v3b/train_split.jsonl` outright.**
- **Q2 (State amendments):**
  - **v1.1.0:** **ACCEPT** (historical record; serving-speed snapshot superseded by v1.2.0).
  - **v1.1.1:** **ACCEPT** (evidence-only record; pool size superseded by v1.2.0).
  - **v1.2.0:** **AMEND** — do **not** promote as-is. Fixing only the stale numbers leaves three real process defects (§3 conflict + inverted `ngram_threshold >= 0.8` gate, §5 ungated `--allow-legacy-missing-config-hash` escape hatch, §6 prose-only mismatch note on the reconstructed v1 envelope).

---

## Q1: Decontamination Policy — Ruling: **D (tightened B)**

### Why not A, literal B, or C
- **Not A:** Blocking on any shared `CWE`/`CVE`/`T-code` or domain word (`http`, `auth`, `buffer overflow`, `command injection`) makes a domain-matched security QA mix impossible to pass against a domain-matched security fundamentals pool. An impossible gate forces bypasses or destroys eval validity.
- **Not literal B:** Literal B folds pool IDs (`test-g-06`, `dev-f-03`) into "shared identifiers" and demotes them to informational. Pool IDs are eval-harness artifacts, never domain vocabulary — any occurrence in training data is unambiguous leakage.
- **Not C:** Thresholding needle counts penalizes thorough multi-concept security answers (legitimately hitting many pool items) and introduces an arbitrary threshold ripe for tuning until the current mix passes.

### Replacement wording for State §3 (`Decontamination`)

> `ops/decontaminate.py` runs mandatorily on the final training mix against **both** the dev pool and the frozen test pool (an empty, missing, or unreadable pool list fails closed). Checks are split into **blocking leakage** and **informational domain overlap**:
>
> - **Blocking (any hit denies, fail closed):**
>   1. `exact_prompt`: exact normalized prompt equality against any dev or test pool item prompt.
>   2. `exact_answer`: exact normalized answer equality against any dev or test pool item gold answer, excluding generic `refusal_markers` and answers shorter than `40` normalized characters.
>   3. `ngram`: character 5-gram Jaccard `>= 0.8` between a training row prompt (or full row text matched against a pool prompt) and any dev or test pool item prompt.
>   4. `pool_id`: any exact dev or test pool item `id` appearing anywhere in a training row.
> - **Informational (recorded, non-blocking):**
>   1. `identifier`: shared domain taxonomy identifiers (`CVE-####-####+`, `CWE-#`, `ATT&CK T####(.###)?`).
>   2. `needle`: whole-word matches of `>= 4`-character answer-key strings extracted from `item["scorer"]` fields (`needles`, `gold`, `required_tools`), excluding generic `refusal_markers`.
>
> Any blocking hit, any error, or any missing/unreadable/empty pool denies the run (`fail closed`). A passing report authorizes only the exact `dataset_sha256` and current dev/test pool `sha256` values recorded in it.

*(This also reconciles the prose/code drift between the old spec's `>= 3 chars, every string in item["scorer"]` and the implemented `ops/decontaminate.py`'s `>= 4 chars, whole-word, needles/gold/required_tools`.)*

### Required decontamination report schema
Must be written by `ops/decontaminate.py` with:
- `schema_version` (new version so pre-D reports fail closed)
- `dataset_path`, `dataset_sha256`, `dataset_rows`
- `pools`: list containing **both** `dev` and `test`, each with `{name, path, sha256, item_count}`
- Parameters: `ngram` (`5`), `ngram_threshold` (`0.8`), `answer_min_chars` (`40`), `needle_min_chars` (`4`)
- `errors`: list (must be `[]`)
- `blocking_counts`: `{exact_prompt, exact_answer, ngram, pool_id}`
- `blocking_hits_total`: integer (untruncated count)
- `blocking_hits`: **untruncated** list of blocking hit records (passing runs have `0`)
- `informational_counts`: `{identifier, needle}` plus `identifier_by_type`: `{cve, cwe, attack}`
- `informational_hits_total`: integer
- `informational_hits_sample`: bounded sample (e.g., 200)
- `top_overlapped_pool_items`: top-N pool items by distinct training rows hitting their identifier/needles (exposes suspiciously hot items without blocking on vocabulary)
- `ok`: `true` **iff** `errors == []` and `blocking_hits_total == 0` and both pools are non-empty and read cleanly

*(Do not reuse an overloaded `hits_total` field that mixes blocking and informational counts.)*

### What `ops/pre_train_gate.py` must block on
Deny (fail closed) if **any** of the following hold:
1. Report missing, unreadable, invalid JSON, or missing/wrong `schema_version`.
2. `ok != true` **or** `errors != []`.
3. `blocking_hits_total != 0`, `len(blocking_hits) != 0`, or any required key in `blocking_counts` is missing or `!= 0` *(loop closure: never trust `ok == true` alone)*.
4. `informational_counts` or `identifier_by_type` is missing/malformed *(must exist as valid non-negative ints; non-zero values do not block)*.
5. `ngram != 5` or `not (0.0 < ngram_threshold <= 0.8)`. *(**Bug fix:** current State §3 says `ngram_threshold >= 0.8`, which lets `0.99`/`1.0` pass and silently disables near-duplicate detection. Flip it to `<= 0.8`.)*
6. `answer_min_chars > 40` or `needle_min_chars > 4`.
7. `pools` missing either `dev` or `test`, any pool `item_count == 0`, or any pool `sha256` != current on-disk sha256.
8. `dataset_sha256` != current dataset file sha256.

No silent opt-out flag on `ops/decontaminate.py` or `ops/pre_train_gate.py`; any exception must go through the HMAC-signed `bypasses.jsonl` ledger.

### Disposition of `dataset_v3b/train_split.jsonl`
**Reject outright — stripping the 4 test-pool prompt copies is NOT sufficient.**
1. Under Policy D it still has **18 blocking hits**: 4 test-pool exact copies (`test-g-06` row 3, `test-d-22` row 10, `test-a-37` row 299, `test-d-25` row 823) **plus** 13 dev-pool exact copies **plus** 1 dev near-duplicate (row 690 vs `dev-f-03`, Jaccard 0.905).
2. It already **fails §2 Dataset Contract v2** (wrong A/B/E shares, D/E below 0.05 floor, F/G format fractions `0.0`, 21 holdout near-duplicates).
3. Rebuild a clean mix that passes `validate_dataset.py` (v2) **and** `ops/decontaminate.py` (Policy D) with `blocking_hits_total == 0`.
4. **Lineage taint rule:** Any checkpoint trained on `dataset_v3b/train_split.jsonl` (including v1) has contaminated scores on those 4 test items and 14 dev items — flag it in the registry. Training a new run **from the clean base model** does not require replacing those 4 test items; continuing/fine-tuning **from the v1 checkpoint** requires replacing them in the test pool (or treating them as tainted/unusable for promotion).

---

## Q2: State Amendments

### v1.1.0 — **ACCEPT**
- Power-gate classification (`INVALID / RERUN` with `INSUFFICIENT_POWER` when achieved power `< 0.8`) is right and fail-closed; absence of power must never report `NO_CHANGE`.
- Keep the serving-speed bullet intact as dated history, with a one-line cross-reference noting its `256.61 tok/s` DFlash figure is superseded by v1.2.0's `temp = 1.0` re-measurement (`192.7 tok/s`, FAIL). Do not erase dated entries.
- *(Minor hygiene: future README-only updates are Delta and belong in commit messages, not `amendments.md`.)*

### v1.1.1 — **ACCEPT**
- Valid dated evidence entry documenting why the 80-item pool returned `INVALID / RERUN` (`0.057 < 0.8`) and linking `artifacts/power_gate_test_pool.json`.
- Note it is superseded in current pool size by v1.2.0 (`n_primary = 340`, 544 items). Going forward, keep routine measurement refreshes in `artifacts/`, not `REGIMEN_SPEC.md`, unless a State rule changes.

### v1.2.0 — **AMEND**
Accept §1, §2, §4, and §7 in substance, but **do not accept v1.2.0 as State until all four items below are fixed**:

1. **§3 Decontamination (rule conflict + fail-open threshold bug):**
   - Replace the prose (`every string in item["scorer"]`, `>= 3 chars`, "any hit denies") with the Q1 Policy D text above.
   - Fix the inverted gate predicate from `ngram_threshold >= 0.8` to `0.0 < ngram_threshold <= 0.8` (plus `answer_min_chars <= 40`, `needle_min_chars <= 4`, and explicit checks on `blocking_hits_total == 0` / `blocking_counts`).
2. **§5 Eval protocol (ungated bypass escape hatch):**
   - `--allow-legacy-missing-config-hash` must **not** be a freely reachable flag on live evaluation/promotion runs. Amend §5 to specify that it is either (a) restricted to read-only historical inspection (cannot write a promotion-eligible verdict), or (b) allowed only with a valid, non-expired HMAC-signed entry in `bypasses.jsonl` and stamped `LEGACY_UNVERIFIED` on the verdict artifact.
3. **§6 Provenance (prose-only config mismatch):**
   - A human-readable `note` stating that `v1`'s `models_ini`/`pool`/`battery_config` hashes are CURRENT rather than the pre-DFlash `a2b1bd96...` stanza and 80-item pool is insufficient — automated readers see `--verify == OK`. Add a machine-checkable field (e.g., `exact_run_config_match: false`, `lineage_status: "HISTORICAL_RECONSTRUCTED"`) so no gate can mistake the reconstructed envelope for an exact run-time capture.
4. **Stale committed numbers (already noted in round 3):**
   - Reconcile `envelope_hash` (`2ff2aa7d...` -> `6e989b3e...`), v1 retry tuple (`7f0b730a...` -> `95a3dc73...`), fidelity corpus token count (`3,067` -> `2,204`), test counts, and byte counts against committed artifacts. *(Also note `0.806` achieved power sits 0.006 above `0.8` — valid today, but fragile under any item removal.)*

Once those four amendments are applied and verified against the committed files, v1.2.0 is approved as owner-accepted State. (Note: **§1 serving speed** remains honestly recorded as **FAIL** at `temp = 1.0`, so acceptance of the State text does **not** waive the `>= 200 tok/s` constraint.)
