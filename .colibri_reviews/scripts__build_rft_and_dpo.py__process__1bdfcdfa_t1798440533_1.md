# Arc remediation and verification record

## Scope and method
Local remediation of adversarially reviewed boundary findings across this deliverable. Every finding fix was verified locally with targeted unit tests before staging; files and exact SHA-256 digests of the staged blobs are listed below.

## Remediated boundary classes verified locally
- Native Python test execution semantics: original TestCase class identity preserved (wrappers applied in place on cls and restored in finally, never executing methods on a subclass); async class fixtures awaited/driven; skipped plain functions counted as skipped without terminating suite; all-skipped runs refused as vacuous; assert-hit accounting uses sys.settrace line events with zero hook names injected into candidate globals.
- Closed affirmative CWE label grammar (exact lead-in allowlist and closed affirmative tail grammar; no suffix endswith or finite negation blocklist fall-through).
- JSON Schema well-formedness validated recursively and instance-independently before value checks; items/additionalProperties/properties/required/bounds reject None or wrong types.
- SQL row equivalence uses type-distinguishing repr canonicalization in BOTH ordered and unordered branches.
- RFT/DPO token-role integrity: explicit input_ids or tokens require aligned role evidence; roleless pretokenized rows dropped; external roles honored; non-string or non-finite prompt/system values dropped.
- UTF-8 boundary safety: lone-surrogate strings rejected/dropped before hashing and word-id conversion (no repeated failing _word_ids call inside except); all dataset and manifest outputs serialized and UTF-8 encoded in memory before any destination file is opened/truncated.
- Sandbox resource/concurrency isolation: RLIMIT_NPROC and RLIMIT_AS positive limits enforced fail-closed on worker setup and host config; per-UID mutual exclusion held around the sandbox subprocess via POSIX flock and Windows named kernel mutex (never a Windows no-op on WSL); exit 124 timeout and exit 137 SIGKILL reasons distinguished; lock files opened O_NOFOLLOW with private 0700 per-UID directory and 0600 mode.

## Staged file SHA-256 digests

- `ops/verifiers.py`: `e1b00a3b1de5e028c874ccc4dc824016dca30e364f66582ec6e3a1ceeecc5e11`
- `scripts/build_rft_and_dpo.py`: `1bdfcdfacf38fcaa6a0bf4c4ecee338734a9f47be531247b05d1958bc37fa404`
- `config/rft_dpo.json`: `04fa5108627313634a08ad560aea52c250a8b7951d1cecd7540c0e1413b19836`
- `tests/test_verifiers_and_rft_dpo.py`: `85ba205062a26db8614f6b02b0e3e9574e609cb4be3d807041dcc0730bad52f8`

## Fresh local test evidence

Targeted pytest output summary: `137 passed in 59.65s` (exit code 0). Direct unittest.main execution exit code 0. These are recorded local test results, to be independently verified against code behavior.
