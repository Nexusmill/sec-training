# COLIBRI PROCESS REVIEW — dataset growth + min_train_rows arc (final)

- **Unit:** `ops/grow_clean_sources.py`. **Tag:** `eefd990b`. **Date:** 2026-12-26.
- **Status: PROCESS ARTIFACT ONLY — NOT a gate clearance.** Reviewer: in-session builder agent (G37).

## Latest disposition (gate_20261226-123900 F1)
- `_valid_str_field` is now `key not in obj or isinstance(obj[key], str)`: when a string key is PRESENT it MUST be
  a `str` (explicit JSON `null` is rejected, never passed downstream to `re.sub` or `re.fullmatch`). Absent optional
  keys remain valid (`or []` / `or ""` defaults handle absence). Unit test extended with `description.value: null`
  and `weakness.description[].value: null` payloads alongside `cvssData: null` and `[None]` container tests.
- Prior dispositions retained: pinned `canon_list` single-resolution in `build()`; manifest `out_sha256` hashes
  in-memory `body` and `generator_sha256` is `SELF_SHA256_AT_IMPORT`; floor tests use hermetic `_trust_repo` +
  `_validate_in`; `spec/dataset_contract.json` (`min_train_rows: 140`) and `manifests/clean_sources_growth.json`
  are staged together in this commit and HEAD-verified at build time after commit.
