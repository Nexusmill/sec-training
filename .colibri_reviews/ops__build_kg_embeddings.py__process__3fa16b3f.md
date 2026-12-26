# COLIBRI PROCESS REVIEW — kg-embed-curriculum count rebuttal + F2/F3/F4 fixes

- **Unit:** `ops/build_kg_embeddings.py` arc. **Tag:** `3fa16b3f`. **Date:** 2026-12-26.
- **Status: PROCESS ARTIFACT ONLY — NOT a gate clearance.** Reviewer: in-session builder agent (G37).

## Dispositions of gate_20261226-143125 (4 findings)
- F1 (HIGH claimed 85 eigenvalues vs effective_dim 84): FACTUAL REBUTTAL, VERIFIED FALSE POSITIVE by direct
  execution on staged bytes. `json.loads` on `manifests/kg/kg_embeddings_manifest.json` gives
  `len(top_eigenvalues) == 84`, `effective_dim == 84`, `shape == [1600, 84]`. Off-by-one line count error:
  line 95 of the file is the closing bracket `'  ],'`, and line 11 is first entry — entries span lines
  **11 through 94 inclusive = 84 entries**, NOT 11..95. Direct call to
  `kgc.verify_and_load_embeddings(str(man_p), sha256(man_bytes))` on the unmodified committed file SUCCEEDED
  and returned array shape `(1600, 84)` (and `test_real_committed_manifest_and_source_blobs_verify` passes
  inside every full pytest run). New test `test_real_committed_manifest_eigenvalue_count_is_84_not_85`
  asserts `len(top_eigenvalues) == effective_dim`. Staged manifest `top_eigenvalues` is NOT modified for F1
  because it is already correct and exact-computed (its source_sha/emb_sha unchanged by regen).
- F2 (fabricated terminal period on incomplete clause): removed `if not s.endswith('.')` mutation entirely.
  Helper now matches `re.finditer(r'[^.]+\.', seg)` which ONLY matches spans already ending in a literal
  source period; an unterminated pre-DISCLAIMERS fragment produces no match and is NEVER emitted with an
  added period. Unit test `...never_period_fabricated...` proves pre-DISCLAIMERS fragment yields `""`.
- F3 (double-encoded hex `&amp;#x41;` surviving filter): runs `html.unescape` twice (`html.unescape(html.unescape(...))`)
  AND entity regex covers decimal, hex (`#[xX][0-9a-fA-F]+`) and named entities (`&[a-zA-Z][a-zA-Z0-9]*;`).
  Unit test with `&amp;#x41;` proves zero `&#` or `&amp;` residue.
- F4 (O(buckets) list allocation when buckets=1e9 > n): `eff_b = min(buckets, n)` used for `divmod` and
  `range(eff_b)` so allocation is O(min(buckets, n)) and non-empty slice partitions for buckets <= n are
  unchanged. Unit test with `buckets=10**9` on 3 scores runs instantly and returns permutation of 3 items.
