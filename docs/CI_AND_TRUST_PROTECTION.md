# CI, Trust-Root Protection and Required GitHub Branch Rules

## What is enforced in code NOW (local + CI)
- **Trust-root HEAD pins:** `spec/dataset_contract.json`, `spec/curated_refusals_v2.jsonl`,
  `spec/curated_refusals_v2_owner_approval.json` and `spec/curated_refusals_v2_provenance.json`
  are verified against git `HEAD` (`signing.TRUST_ROOT_FILES`) in `pre_train_gate`,
  `validate_dataset` and `build_mix_v4` — for ANY contract/artifact path passed.
- **Out-of-band fingerprint required:** both `pre_train_gate` and `promote_gate` call
  `signing.require_out_of_band_fingerprint()` on every evaluation. `SEC_OWNER_PUBLIC_KEY_SHA256`
  must be set to the 64-hex sha256 of the raw 32-byte owner public key bytes
  (`adb0a2a6ce29a8571f780bf433befa49a7d910d86a592a59fab57474b87ef91d` for the current committed key).
  Comparing worktree == HEAD alone cannot stop a tampered commit to HEAD; requiring a separate
  fingerprint value blocks promotion when HEAD's key changes without updating the fingerprint.
- **CLI overrides removed:** `--registry` (all three gate/trainer CLIs) and `--bypasses` are absent.
- **CI workflow (`.github/workflows/trust-roots.yml`):** checks out `sec-training` + sibling
  `sec-battery` (for `config/default.json` cross-check via `SEC_BATTERY_CONFIG`), verifies trust
  roots + fingerprint, and runs `pytest -q` (Python 3.11, `pytest` + `cryptography`).
- **CODEOWNERS (`.github/CODEOWNERS`):** assigns `/spec/`, `/ops/`, `/scripts/train_qwen35_v2.py`,
  `/experiments/registry.jsonl*`, and `/.github/` to `@phantom-man`.

## Required GitHub branch ruleset (applied once a remote exists and is pushed)
Configure on the `main` branch ruleset (Settings -> Rules -> Rulesets):
1. Restrict deletions and block non-fast-forward (force-push) updates.
2. Require a pull request before merging: require approvals >= 1 AND **Require review from
   Code Owners** (`CODEOWNERS` above).
3. Require status checks to pass: **`gates-and-pins`** (from workflow `trust-roots`), strict
   up-to-date branch required.
4. Restrict bypass to repository admins only (never operators/automation identities that run gates).

**Honesty / scope note (G3/G11):** `sec-training` currently has NO git remote configured
(`git remote -v` is empty). A live GitHub branch ruleset cannot be enforced on a local-only
repository and has NOT been pushed or enabled here; creating a remote / pushing / applying
rulesets is an owner action. On any machine that pulls/pushes without protection, the local
`SEC_OWNER_PUBLIC_KEY_SHA256` env pin + CODEOWNERS-reviewed CI workflow still guard runs where
the env fingerprint is set by the trusted launcher/CI (never by an untrusted operator editing HEAD).


## Live deployment update (2026-12-26, owner-approved)

- Remote `https://github.com/Nexusmill/sec-training` created (owner chose PUBLIC visibility via answer card so
  GitHub Free org rulesets apply; private rulesets returned HTTP 403 on the Free plan).
- Branch ruleset `main-trust-roots` (id `30572713`) is ACTIVE on `~DEFAULT_BRANCH`: blocks deletion and
  non-fast-forward pushes; requires PR with 1 approval + CODEOWNER review + thread resolution; requires strict
  status check `gates-and-pins`. RepositoryRole `admin` has `bypass_mode: "always"` so the owner's own admin
  token is not deadlocked by GitHub's no-self-approval rule.
- Out-of-band fingerprint `SEC_OWNER_PUBLIC_KEY_SHA256` comes from the GitHub Actions repo Variable
  `vars.SEC_OWNER_PUBLIC_KEY_SHA256` (stored outside tracked YAML via `gh variable set`).
- Both repos are public so checkout of sibling `Nexusmill/sec-battery` needs no secret token; its `ref` is
  pinned to an immutable commit and pip deps are pinned (`pytest==9.0.2`, `cryptography==49.0.0`).
- `.gitattributes` (`* text=auto eol=lf`) in both repos ensures Windows `actions/checkout` (autocrlf=true)
  checks out LF bytes so raw sha256 pins hold on CI.
