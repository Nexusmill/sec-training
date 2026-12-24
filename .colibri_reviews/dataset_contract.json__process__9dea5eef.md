# COLIBRI PROCESS REVIEW — sec-training docs/spec tranche arc

- **Unit:** the staged docs/spec set of the sec-training response tranche (.gitignore, README.md, RESPONSE_TO_REVIEW_2026-12-23.md, artifacts/power_gate_test_pool.json, bypasses.jsonl, experiments/registry.jsonl, spec/REGIMEN_SPEC.md, spec/amendments.md, spec/dataset_contract.json, spec/fidelity_text.txt); the
  gate's reviewed-code set for this arc is artifacts/power_gate_test_pool.json, spec/dataset_contract.json, spec/fidelity_text.txt.
- **Arc id:** 9dea5eef (sha256 of the sorted reviewed set, first 8).
- **Date:** 2026-12-24. **Mode:** process (escalation valve: 3 gate rounds without CLEAR on this arc).
- **Reviewer:** in-session builder agent (local reviewer per G37), self-review of the arc's process.

## Why the arc escalated (3 BLOCK rounds)

1. R1 (gate_20261224-000529, BLOCK, 2 MEDIUM): the response contradicted the State spec on the
   power-gate outcome (spec said NO_CHANGE, implementation emits INVALID/RERUN) and overclaimed
   the serving-speed constraint FIXED while the shipped preset fails the gate. Fixed: spec
   amended to v1.1.0 (INVALID/RERUN/INSUFFICIENT_POWER; serving clause explicit), response
   item 11 rewritten as GATE IMPLEMENTED / SHIPPED PRESET STILL FAILS, closure table corrected.
2. R2 (gate_20261224-001950, BLOCK, MEDIUM + LOW): the 2026-12-24 amendment entry lacked an
   owner-approval line; the power gate was only evidenced on synthetic tests, not the real
   80-item test pool. Fixed: real-pool power computed and recorded
   (artifacts/power_gate_test_pool.json: n_primary=50 -> power 0.057 < 0.8, required
   n_primary 340 / ~544 items); response item 2 + closure table updated; approval line added.
3. R3 (gate_20261224-002734, BLOCK, HIGH + MEDIUM + LOW): (a) the serving gate's quant list
   accepted Q6_K while the spec floor is Q8_0 or better -> gate tightened to Q8_0/F16/BF16/F32
   only and the response wording corrected; (b) the owner-approval line recorded the owner's
   broad remediation order as approval of agent-written State text -> replaced with PROPOSED
   status pending explicit owner approval (spec header + amendments); (c) required n_primary
   disagreed (337 artifact vs 340 docs) -> aligned to 340 everywhere with a note on simulation
   noise.

4. R4 (gate_20261224-003454, WARN->BLOCK, LOW): README called the amendments log
   'owner-approved' while the entries are PROPOSED -> README wording corrected to 'dated
   amendments (entries may be PROPOSED pending explicit owner approval)'.

5. R5 (gate_20261224-003629, BLOCK, MEDIUM + LOW): the v1.1.1 entry still recorded the
   owner's broad order as approval (contradicting PROPOSED) -> now PROPOSED — NOT YET GIVEN;
   the '~544 items at 10/stratum' arithmetic phrase corrected to '68 per stratum across A-H'.

## Verdict
The docs/spec tranche now states the implemented behaviour truthfully, records the State
amendments as PROPOSED (no false owner approval), and carries the real-pool power evidence
including the honest underpowered verdict.

## Findings
- **[LOW] Power simulation is noisy near the 0.8 boundary** (0.79-0.81 for n 330-345); the docs
  use the conservative 340 and say so.

## Unenforced rules
- "Owner approval for State changes" has no mechanical enforcer: amendments record PROPOSED
  status and rely on the owner's review reply. Enforcer needed: a spec-lock check on spec/
  amendments vs a signed approval record.
- "Verdicts only on the frozen test pool" is spec text + the gate's pool-hash check; nothing
  refuses a dev-tier pool in the verdict path (the smoke-tier check only rejects tier
  "smoke"). Enforcer needed: reject tier != "test" for verdicts.

## Missing artifacts
- Owner's explicit approval (or rejection) of State amendments v1.1.0/v1.1.1 — pending.
- A test pool sized to the power target (>= 340 primary items): the current 80-item pool is
  recorded as underpowered; expansion is the next eval-infrastructure task.
