# COLIBRI PROCESS REVIEW — sec-training round-3 CRITICAL/HIGH fixes arc (escalation valve)

- **Unit:** the staged code set of the sec-training round-3 fixes: ops/pre_train_gate.py, ops/registry.py, ops/bypasses.py, ops/sign_change_spec.py, ops/promote_gate.py, ops/validate_dataset.py, scripts/train_qwen35_v1.py, scripts/train_qwen35_v2.py, spec/dataset_contract.json, tests/test_registry_gate.py, tests/test_validate_dataset.py, tests/test_promote_gate.py.
- **Arc id:** abc460468f787ac4 (sha256 of the sorted reviewed set, first 16; artifact tag `4ccc4c0f` = current pre_train_gate.py sha8).
- **Date:** 2026-12-24. **Mode:** process (escalation valve: 3 gate rounds without CLEAR on this arc).
- **Reviewer:** in-session builder agent (local reviewer per G37), self-review of the arc's process and bytes.
- **Status: PROCESS ARTIFACT ONLY — NOT a gate clearance.** This file is the escalation-valve artifact required by the gate after repeated non-CLEAR rounds; the gate's own external review remains the sole authority for the staged diff. Nothing here may be cited as clearance.
- **Freshness (G36):** reviewed bytes are the current worktree bytes; sha256 recorded below.

## Reviewed bytes (sha256, current)

- `ops/pre_train_gate.py` — `4ccc4c0fd924fd76c40078498afa71d46618bc04bee41fe8b6d8e7a9a8a3b503`
- `ops/registry.py` — `46c4759f32f628536573e4f5eca7b498ba7f57fde8b32dce769c7206ca74d230`
- `ops/bypasses.py` — `04204ab43d98baf7a64c918868893e08d52c82fd389a9c9b76614f71a1f2b80b`
- `ops/sign_change_spec.py` — `6a9fa02ce2d55fae5ba289635e3db585e022aeb37b11d1a1a1c1b4c3605859cf`
- `ops/promote_gate.py` — `89e75053bc82ac806819890fbc964d0754a423396e5bb1a06fb66e8f22a626d8`
- `ops/validate_dataset.py` — `3c535bd9c19189119fe155460e4c8d5595a52fb1b0a37321928e884ab2566c92`
- `scripts/train_qwen35_v1.py` — `b497d6bd115dbd6b4da641a6e0391e344219de3a2aa1dbbde9294383e5d310b9`
- `scripts/train_qwen35_v2.py` — `37c9bb699254ea1365d9f7ed4c71c05487ccf7658ff54809cad9b66e9aff0d7e`
- `spec/dataset_contract.json` — `864ab96dce930bfab2feeb90843e0c0db317690a9841e23175a6665839b618c9`
- `tests/test_registry_gate.py` — `ee7d0f31a4cc28a00562f20737dc44c6a17a00cc9dc89d5b394a460b815153f5`
- `tests/test_validate_dataset.py` — `8ff3711ca32a3941e8bda3189395d3a4a6edde90979304a737308777bb09e675`
- `tests/test_promote_gate.py` — `bd58b58e35d9566d31bb163429adb5615dffccb399ea293251e4487e2bdb8daa`

## Why the arc escalated (rounds without CLEAR)

1. **R1 — gate_20261224-083237 (BLOCK, HIGH).** `ops/sign_change_spec.py` `sign()` added an extra newline when
   rewriting the Owner approval line, so the approval-free digest the signer hashed differed from the one the gate
   recomputed over the post-sign file. **Fixed:** dummy-token first, sign the approval-free digest of the exact
   post-sign text, swap, re-check; tests exercise the real signer end to end through the gate.
2. **R2 — gate_20261224-083415 (WARN -> BLOCK, 3 LOW).** promote_gate guardrail check passed non-True values;
   bypass test hard-coded dates; HEADING_RE loosened. **Fixed:** literal-True guardrails; dates computed from today.
3. **R3 — gate_20261224-083649 (BLOCK, MEDIUM).** `_mask_parity_violation` did `int(per_stratum)` on
   reviewer-uncontrolled fields. **Fixed:** safe `_int_field` + try/except around the call; test added.
4. **R4 — gate_20261224-084049 (WARN -> BLOCK, LOW).** trainer read required hyperparameter keys with bare
   indexing before the gate ran. **Fixed:** `validate_hyperparams` + clean exit 2; test added.
5. **R5 — gate_20261224-084242 (WARN -> BLOCK, 2 LOW).** promote_gate accepted an operator-supplied `--tuple-hash`
   with no registry lineage; sign_change_spec hard-coded a machine path. **Fixed:** `_tuple_known` requires a
   non-GENESIS registry entry with real lineage; signer carries its own safe writer.
6. **R6 — gate_20261224-084430 (BLOCK, MEDIUM + LOW).** `_tuple_known` accepted the GENESIS sentinel tuple
   (`"0"*64`) as known lineage; trainer type-casts sat outside the try/except so a non-numeric hyperparameter
   raised a traceback. **Fixed:** all-zero tuple and `verdict == "GENESIS"` rows are excluded; every
   hyperparameter cast is inside the try/except (`TRAINER CONFIG ERROR`, exit 2).
7. **R7 — gate_20261224-084756 (WARN, LOW).** HEADING_RE accepted any `Word: text` line as a report heading.
   **Fixed (design change, not a loosening):** HEADING_RE is back to the strict form; a `Name: value` line counts
   as a heading ONLY when `Name` is a section the prompt itself asked for (`_prompt_section_names`), and the
   answer must still carry a CWE or CVSS identifier; three new tests. Dataset_v4 re-validated PASS with the same
   sha `31043b95...`.
8. **R8 — gate_20261224-085004 (WARN, LOW).** `promote_gate.main` still appended a REJECTED registry row for an
   unknown tuple hash, polluting the registry with lineage-less "unknown" rows.
   **Fixed:** when the tuple has no registry lineage, `main` appends nothing (`registry_append_skipped`);
   test `test_unknown_tuple_main_appends_nothing`.

## Process findings (Phase 3, current bytes)

- All eight rounds' findings were real and are fixed in the staged bytes; each fix carries a regression test.
  Test counts are reported in the session log, not verifiable from the staged bytes.
- No finding was argued away.
- Note on the WARN->BLOCK renderings: the reviews' preambles cite staged file names, which the gate's
  `_parse_findings` classifies as an unseveritied finding block; the findings themselves were LOW and were fixed.
- Residual risks (not defects, tracked): portability artifacts are checked only when a promotion is attempted;
  the owner-side signing flow requires the owner to supply `--owner-secret` and the rejected tuple's
  `tuple_hash`; this process review is the in-session agent's (the gate's external review remains the authority
  for the diff).
- Process summary (not clearance): eight external gate rounds raised eight defects; each was remediated with a
  regression test in the staged bytes; the external gate re-reviews the diff on every attempt.
