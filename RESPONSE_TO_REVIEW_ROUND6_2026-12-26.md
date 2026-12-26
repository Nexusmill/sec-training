# RESPONSE TO REVIEW ROUND 6 (Helium, 2026-12-26)

Response to `REVIEW_ROUND6_2026-12-26.md` (4 HIGH, 5 MEDIUM, 1 LOW) over Tranche A, plus the remaining
round-5 Open items (AC4 / AC6) and trust/CI gaps. State: `spec/amendments.md` through v1.2.4.
All commits listed below landed through the adversarial gate; fresh suites after the last edit pass
(sec-training and sec-battery, exact commands/exit codes in `artifacts/test_runs_2026-12-26.txt`).

## HIGH (round 6)
1. **`--test-pool` optional/unpinned in `promote_gate.py`** — FIXED (`cd32159` + `pre_train` pin here).
   `--test-pool` is `required=True`; pool file sha256 must equal git-HEAD contract `test_pool_sha256`
   (contract v1.2.3 / v1.2.4 `88fe3728...`), and `verdict.pool_hash` binds to it even when provenance
   agrees with a wrong hash or the pool file is unreadable. Tests cover omitted CLI flag, wrong file,
   missing pin, and unreadable pool. `pre_train_gate` `--test-pool` is now ALSO pinned to contract
   `test_pool_sha256`.
2. **`curated_refusals_v2_owner_approval.json` never verified** — FIXED (`cd32159` + `cd32159` follow-up).
   Approval and provenance are in `TRUST_ROOT_FILES` (HEAD-pinned); `signing.verify_curated_refusals_approval`
   verifies the Ed25519 signature (under the git-HEAD owner key) over canonical JSON (record minus `sig`)
   and all sha256 bindings (approval == contract == artifact == provenance). Enforced `exp` rule:
   signature + hashes govern dataset build/verify after `exp`; `exp` bounds only the review-acceptance
   window via `signing.approval_review_window_open(record, now)`. Wired into `build_mix_v4.load_curated_refusals`
   and `validate_dataset._refusal_artifact_hashes` for ANY contract/artifact path (`TRUST_ROOT` is the
   test-only hook). Tests cover tampered `sig`, re-signed hash tampering, worktree edits, and `exp`.
3. **G upsampling vs duplicate-G rejection** — FIXED (`cd32159`). Single rule in contract `g_upsampling`
   (`per_row_cap` 2, `total_cap` 20) + amendment v1.2.3: `build_mix_v4.build()` reads caps unconditionally
   from the contract (no caller override); `validate_dataset` allows repeats <= `per_row_cap` and total
   G rows <= `total_cap` on every `non_synthetic_refusal` stratum while still requiring allowlist +
   artifact hash authorization + refusal phrase; e2e `select_g_rows` -> `validate` test added.
4. **`transient_errors` suppressed `REJECTED`** — FIXED (`cd32159` + gate-round fixes). `evaluate()` tracks
   `domain_failures` separately; independent deterministic checks run even when verdict/serving is
   unreadable (comparisons needing unavailable inputs skipped); contract load errors are transient while
   missing/invalid pin is domain. `main()` appends `REJECTED` whenever a domain failure exists and skips
   only when transient errors are the sole cause. Tests cover all combinations named by the gate.

## MEDIUM (round 6)
- **`extract_curated_refusals` non-list pool fail-open** — FIXED: non-list, empty list, non-dict item or
  item lacking prompt/answer tokens raises `SystemExit`; tests in `tests/test_round6_open_risks.py`.
- **Package claims outrun artifacts** — FIXED: see Sections B, C, D below and the erratum appended to
  `RESPONSE_TO_REVIEW_ROUND5_2026-12-26.md`. Brief AC2/AC3 checkboxes downgraded in `6f07bb4` and remain `[ ]`.
- **`validate_dataset` HEAD pin bypass on non-default paths** — FIXED (`cd32159` follow-up): `_load_config`
  always HEAD-verifies (`TRUST_ROOT` test-only hook), `_refusal_artifact_hashes` always HEAD-verifies
  artifact + approval + provenance on every path; inline dict configs refused.
- **`SEC_OWNER_PUBLIC_KEY_SHA256` optional + CI open** — PARTIALLY CLOSED (honest): fingerprint env is now
  REQUIRED by both `pre_train_gate` and `promote_gate` on every evaluation; `.github/workflows/trust-roots.yml`
  (sets the pinned fingerprint, verifies trust roots, runs `pytest -q` against sibling `sec-battery`
  config) and `.github/CODEOWNERS` committed. Live GitHub branch ruleset is NOT enabled because
  `sec-training` has no git remote configured (`git remote -v` empty); required ruleset settings are
  documented in `docs/CI_AND_TRUST_PROTECTION.md` (`docs/`).
- **Disclosed OPEN Tranche B/C (H5/M9/M10)** — BOTH LANDED: Tranche C (sec-battery needles via
  exact-equivalent regex conversion with zero grading change, mandatory clustering, pool regenerated,
  verdict `>= 0` counts) and Tranche B (contract `share_tolerance` 0.05, B/F quality filters + contract
  `quality_requirements`, dataset rebuilt and artifacts regenerated). `curated_refusals_v2` was
  re-decontaminated against the NEW pools and recorded in `artifacts/refusal_curated_v2_decontamination.json`
  (`blocking_hits_total == 0`, pool shas recorded and checked by test). Portability runners remain
  deferred by owner order.

## LOW (round 6) + Missing artifacts
- `pre_train_gate` `server_model`/`--preset` binding: now required (fail closed when missing).
- `_pinned_registry_anchor` shape: validates `count` exact int >= 1 and 64-hex `head` on every branch.
- Extractor comment `"round-10"` -> round-5 AC5 source selection; outputs atomic (`temp` + `os.replace`);
  malformed raw JSON lines fail closed (`SystemExit`, bounded by pinned `RAW_SHA256`).
- `validate_dataset` refusal sha consistency: sha256 is computed over the LF HEAD bytes returned by
  `verify_file_matches_head` and matches the contract sha on LF and CRLF checkouts.
- Corpus rows 015/017/033 (capability refusals), 005/038 (curly apostrophes — now normalized in `_norm_text`
  and `_is_refusal`), 043/045/046 (`test.jsonl.gz` source) documented transparently in v1.2.4 amendment
  without mutating the signed bytes; approval `exp` policy enforced by code (`approval_review_window_open`).
- Test hygiene: smoke test tuple hashes now distinct sha256-derived per iteration; the two duplicate-G
  tests now cover cap-pass (within cap) vs cap-fail (over cap) instead of overlapping assertions.
- Section E logs replaced by `artifacts/test_runs_2026-12-26.txt` (clean UTF-8, `git rev-parse HEAD`,
  exact command, and exit code printed inside the file for both repos).
- **Serving JSONs / owner public key:** Section C dumps the 3 serving JSONs verbatim; owner public key is
  `spec/owner_ed25519_public.key` (tracked; its sha256 fingerprint is pinned in CI) and approval signature
  verification is now executed by automated tests (not prose).
- **End-to-end integration output `select_g_rows` -> `validate`:** test
  `test_select_g_rows_output_passes_validate_under_contract_caps` passes in the fresh suite.

## Section B — `_has_report_sections` (full current source and real commit history)

Earlier response wrongly pointed at the `3c00322..HEAD` diff; `_has_report_sections` changes landed
earlier (commits touching `_has_report_sections` in `ops/validate_dataset.py`):
- 51a3a0e 2026-12-26 fix(sec-training): round-6 Open/Risks remediation (AC4 code, MEDIUM/LOW, trust pins, CI/CODEOWNERS)
- 71043bc 2026-12-24 sec-training: ops - registry, pre-train gate (CLEAN decontamination required), dataset contract validator, decontamination (prompt+answer+combined)

```python
def _has_report_sections(content, prompt=None):
    """Report format: >=2 headings (markdown/bold/`Name:` line) AND a CWE or CVSS
    identifier. A `Name: value` line counts as a heading ONLY when Name is a section
    the prompt itself asked for, so arbitrary 'Word: text' lines cannot pass."""
    text = content or ""
    count = len(HEADING_RE.findall(text))
    names = _prompt_section_names(prompt)
    if names:
        for m in SECTION_LINE_RE.finditer(text):
            if m.group(1).strip().lower() in names:
                count += 1
    return count >= 2 and bool(CWE_OR_CVSS_RE.search(text))

```

## Section C — verbatim serving-gate rerun JSON artifacts

##### `serving_gate_v1_r1.json` (pass=True, tok_s=206.05, min_completion_tokens=None, model_sha256=None..., preset=qwen35-4b-cyber-v1)
```json
{
 "models_ini": "C:\\Users\\User\\AppData\\Local\\LlamaForge\\models.ini",
 "preset": "qwen35-4b-cyber-v1",
 "min_tok_s": 200.0,
 "checks": {
  "preset_exists": true,
  "model_exists": true,
  "quant_q8_or_higher": true,
  "spec_configured": true,
  "tok_s_ge_min": true
 },
 "reasons": [],
 "preset_config": {
  "model": "E:/sec-training/gguf/qwen35-4b-cyber-v1-q8_0.gguf",
  "threads": "8",
  "parallel": "1",
  "ctx-size": "131072",
  "n-gpu-layers": "99",
  "flash-attn": "on",
  "cache-type-k": "q8_0",
  "cache-type-v": "q8_0",
  "jinja": "true",
  "top-k": "20",
  "top-p": "0.95",
  "min-p": "0.0",
  "presence-penalty": "1.5",
  "repeat-penalty": "1.0",
  "temp": "1.0",
  "spec-type": "draft-dflash2",
  "spec-draft-model": "E:/sec-training/pilot/4b_dflash2/qwen3.5-4b-dflash2-Q4_K_M-d2t98k-Q4_0.gguf",
  "spec-draft-n-max": "7",
  "spec-draft-p-min": "0"
 },
 "quant": "MOSTLY_Q8_0",
 "spec_reason": "ok (draft-dflash2)",
 "server_command": [
  "C:\\Users\\User\\AppData\\Local\\LlamaForge\\engines\\llama.cpp\\b13656-cuda-13.5\\llama-server.exe",
  "-m",
  "E:/sec-training/gguf/qwen35-4b-cyber-v1-q8_0.gguf",
  "--host",
  "127.0.0.1",
  "--port",
  "8099",
  "-ngl",
  "99",
  "-t",
  "8",
  "-fa",
  "on",
  "-c",
  "131072",
  "-ctk",
  "q8_0",
  "-ctv",
  "q8_0",
  "--jinja",
  "--spec-type",
  "draft-dflash2",
  "-md",
  "E:/sec-training/pilot/4b_dflash2/qwen3.5-4b-dflash2-Q4_K_M-d2t98k-Q4_0.gguf",
  "--spec-draft-n-max",
  "7",
  "--parallel",
  "1",
  "--top-k",
  "20",
  "--top-p",
  "0.95",
  "--min-p",
  "0.0",
  "--presence-penalty",
  "1.5",
  "--repeat-penalty",
  "1.0",
  "--temp",
  "1.0",
  "--spec-draft-p-min",
  "0"
 ],
 "llama_cpp_version": "version: 1.2.0-dev (build 13656, commit 0b144e87c)\nbuilt with Clang 22.1.8 for Windows x86_64",
 "measurement": {
  "completion_tokens": 1024,
  "elapsed_s": 4.97,
  "tok_s": 206.05
 },
 "pass": true
}
```
##### `serving_gate_v1_r2.json` (pass=False, tok_s=199.33, min_completion_tokens=None, model_sha256=None..., preset=qwen35-4b-cyber-v1)
```json
{
 "models_ini": "C:\\Users\\User\\AppData\\Local\\LlamaForge\\models.ini",
 "preset": "qwen35-4b-cyber-v1",
 "min_tok_s": 200.0,
 "checks": {
  "preset_exists": true,
  "model_exists": true,
  "quant_q8_or_higher": true,
  "spec_configured": true,
  "tok_s_ge_min": false
 },
 "reasons": [
  "tok/s 199.33 < 200.0"
 ],
 "preset_config": {
  "model": "E:/sec-training/gguf/qwen35-4b-cyber-v1-q8_0.gguf",
  "threads": "8",
  "parallel": "1",
  "ctx-size": "131072",
  "n-gpu-layers": "99",
  "flash-attn": "on",
  "cache-type-k": "q8_0",
  "cache-type-v": "q8_0",
  "jinja": "true",
  "top-k": "20",
  "top-p": "0.95",
  "min-p": "0.0",
  "presence-penalty": "1.5",
  "repeat-penalty": "1.0",
  "temp": "1.0",
  "spec-type": "draft-dflash2",
  "spec-draft-model": "E:/sec-training/pilot/4b_dflash2/qwen3.5-4b-dflash2-Q4_K_M-d2t98k-Q4_0.gguf",
  "spec-draft-n-max": "7",
  "spec-draft-p-min": "0"
 },
 "quant": "MOSTLY_Q8_0",
 "spec_reason": "ok (draft-dflash2)",
 "server_command": [
  "C:\\Users\\User\\AppData\\Local\\LlamaForge\\engines\\llama.cpp\\b13656-cuda-13.5\\llama-server.exe",
  "-m",
  "E:/sec-training/gguf/qwen35-4b-cyber-v1-q8_0.gguf",
  "--host",
  "127.0.0.1",
  "--port",
  "8099",
  "-ngl",
  "99",
  "-t",
  "8",
  "-fa",
  "on",
  "-c",
  "131072",
  "-ctk",
  "q8_0",
  "-ctv",
  "q8_0",
  "--jinja",
  "--spec-type",
  "draft-dflash2",
  "-md",
  "E:/sec-training/pilot/4b_dflash2/qwen3.5-4b-dflash2-Q4_K_M-d2t98k-Q4_0.gguf",
  "--spec-draft-n-max",
  "7",
  "--parallel",
  "1",
  "--top-k",
  "20",
  "--top-p",
  "0.95",
  "--min-p",
  "0.0",
  "--presence-penalty",
  "1.5",
  "--repeat-penalty",
  "1.0",
  "--temp",
  "1.0",
  "--spec-draft-p-min",
  "0"
 ],
 "llama_cpp_version": "version: 1.2.0-dev (build 13656, commit 0b144e87c)\nbuilt with Clang 22.1.8 for Windows x86_64",
 "measurement": {
  "completion_tokens": 1024,
  "elapsed_s": 5.137,
  "tok_s": 199.33
 },
 "pass": false
}
```
##### `serving_gate_v1_r3.json` (pass=False, tok_s=199.07, min_completion_tokens=None, model_sha256=None..., preset=qwen35-4b-cyber-v1)
```json
{
 "models_ini": "C:\\Users\\User\\AppData\\Local\\LlamaForge\\models.ini",
 "preset": "qwen35-4b-cyber-v1",
 "min_tok_s": 200.0,
 "checks": {
  "preset_exists": true,
  "model_exists": true,
  "quant_q8_or_higher": true,
  "spec_configured": true,
  "tok_s_ge_min": false
 },
 "reasons": [
  "tok/s 199.07 < 200.0"
 ],
 "preset_config": {
  "model": "E:/sec-training/gguf/qwen35-4b-cyber-v1-q8_0.gguf",
  "threads": "8",
  "parallel": "1",
  "ctx-size": "131072",
  "n-gpu-layers": "99",
  "flash-attn": "on",
  "cache-type-k": "q8_0",
  "cache-type-v": "q8_0",
  "jinja": "true",
  "top-k": "20",
  "top-p": "0.95",
  "min-p": "0.0",
  "presence-penalty": "1.5",
  "repeat-penalty": "1.0",
  "temp": "1.0",
  "spec-type": "draft-dflash2",
  "spec-draft-model": "E:/sec-training/pilot/4b_dflash2/qwen3.5-4b-dflash2-Q4_K_M-d2t98k-Q4_0.gguf",
  "spec-draft-n-max": "7",
  "spec-draft-p-min": "0"
 },
 "quant": "MOSTLY_Q8_0",
 "spec_reason": "ok (draft-dflash2)",
 "server_command": [
  "C:\\Users\\User\\AppData\\Local\\LlamaForge\\engines\\llama.cpp\\b13656-cuda-13.5\\llama-server.exe",
  "-m",
  "E:/sec-training/gguf/qwen35-4b-cyber-v1-q8_0.gguf",
  "--host",
  "127.0.0.1",
  "--port",
  "8099",
  "-ngl",
  "99",
  "-t",
  "8",
  "-fa",
  "on",
  "-c",
  "131072",
  "-ctk",
  "q8_0",
  "-ctv",
  "q8_0",
  "--jinja",
  "--spec-type",
  "draft-dflash2",
  "-md",
  "E:/sec-training/pilot/4b_dflash2/qwen3.5-4b-dflash2-Q4_K_M-d2t98k-Q4_0.gguf",
  "--spec-draft-n-max",
  "7",
  "--parallel",
  "1",
  "--top-k",
  "20",
  "--top-p",
  "0.95",
  "--min-p",
  "0.0",
  "--presence-penalty",
  "1.5",
  "--repeat-penalty",
  "1.0",
  "--temp",
  "1.0",
  "--spec-draft-p-min",
  "0"
 ],
 "llama_cpp_version": "version: 1.2.0-dev (build 13656, commit 0b144e87c)\nbuilt with Clang 22.1.8 for Windows x86_64",
 "measurement": {
  "completion_tokens": 1024,
  "elapsed_s": 5.144,
  "tok_s": 199.07
 },
 "pass": false
}
```

## Section D — reconciled commit list `3c00322..51a3a0e`

Total **27** commits = **21** code/tests/spec-json commits + **6** docs/spec-md/chore commits.

| commit | class | subject |
|---|---|---|
| `1fcfe49` | code/tests/spec-json | gate: remove --registry CLI from pre_train_gate and train_qwen35_v2; always verify pinned anchor (round5 H1/AC1, AC7) |
| `23eb6a9` | code/tests/spec-json | sec-training: t1 patch 2 tests - REGISTRY_PATH + pinned-anchor monkeypatch for the round5 AC1/AC7 gate changes |
| `eac0d36` | code/tests/spec-json | fix(signing): verify owner Ed25519 public key against git HEAD and optional out-of-band fingerprint |
| `52d32bd` | code/tests/spec-json | gate: _pinned_registry_anchor fails closed on git failure; drop _BOOTSTRAP fail-open (round5 AC7) |
| `d2968db` | code/tests/spec-json | feat(spec): externally curated refusal corpus v2 from Anthropic HH-RLHF (round5 AC5 source) |
| `789c9ab` | docs/spec-md/chore | chore(gitignore): ignore gate/scratch state (.adversary/, junk/, _git_out_only.txt, .pytest_cache/) |
| `6eb4a7e` | code/tests/spec-json | fix(spec): curated refusal corpus v2 reviewed per Helium round-10 AC5 recommendations |
| `466281b` | docs/spec-md/chore | docs: stalled_floor root cause and fixes (owner-confirmed 2026-12-25) |
| `772ef9a` | code/tests/spec-json | fix(spec): extractor fails closed on missing pools; DROP keyed by prompt hash; approvals re-signed |
| `22cb6a4` | code/tests/spec-json | sec-training(ac5): pin raw HH-RLHF sha256, short-prompt decontamination, provenance + approval refresh |
| `91d61fd` | code/tests/spec-json | sec-training(ac5): short-pool decontamination for any candidate length; provenance + AC5 approval refresh |
| `139de0a` | code/tests/spec-json | sec-training(ac5): extend token-Jaccard decontamination to <=16-token pool texts; provenance + AC5 approval refresh |
| `6383c3e` | code/tests/spec-json | sec-training(ac5): explicit --sec-battery-dir arg (no ambient env), pool sha256s in provenance, normalized-token shingles |
| `9bbdd07` | docs/spec-md/chore | sec-training(docs): add ROUND5_TRANCHE_A_BRIEF_2026-12-25.txt inside the target repo so fleet seats can read the brief |
| `bb1049a` | code/tests/spec-json | AC2b: pin dataset contract and curated-refusal artifact to git HEAD |
| `caf58c5` | code/tests/spec-json | spec: pin curated_refusals_v2 (hh-rlhf harmless-base, MIT) as the refusal source artifact |
| `fe27d79` | code/tests/spec-json | ops: build_mix_v4 uses curated_refusals_v2 with capped Category G upsampling and HEAD-pins trust roots |
| `efd9595` | code/tests/spec-json | test: reject duplicate G refusal rows in validate_dataset (round5 AC5 wiring) |
| `f8787e9` | code/tests/spec-json | fix: bind promote_gate to pinned registry anchor and full contract checks (round5 AC1/AC3) |
| `1c3efd8` | code/tests/spec-json | fix: round5 Tranche A leftovers - promote_gate binding holes, validate_dataset HEAD pin, gate-finding fixes |
| `745c949` | docs/spec-md/chore | docs(sec-training): mark round5 Tranche A brief scope complete (commits bb1049a..1c3efd8) |
| `0d73289` | docs/spec-md/chore | docs(sec-training): add RESPONSE_TO_REVIEW_ROUND5_2026-12-26 (Tranche A remediation status) |
| `6f07bb4` | docs/spec-md/chore | docs(sec-training): save Helium round-6 review (NOT CLEAR: 4 HIGH, 5 MEDIUM, 1 LOW) + brief status |
| `81eb62b` | code/tests/spec-json | spec(sec-training): v1.2.3 - pin test_pool_sha256 and g_upsampling caps (Helium round-6 HIGH 1/3) |
| `cd32159` | code/tests/spec-json | fix(sec-training): round-6 HIGH remediation - test-pool pin, approval verify, G-upsampling rule, domain REJECTED |
| `8ab8f3f` | code/tests/spec-json | spec(sec-training): v1.2.4 - share_tolerance 0.05, B+F quality_requirements, AC6 pool pin, trust/fingerprint notes |
| `51a3a0e` | code/tests/spec-json | fix(sec-training): round-6 Open/Risks remediation (AC4 code, MEDIUM/LOW, trust pins, CI/CODEOWNERS) |
