# stalled_floor root cause and fixes — 2026-12-25

Owner confirmed 2026-12-25 that this explanation is sufficient.

## The three stalled_floor pauses

| run | paused at | trigger |
| --- | --- | --- |
| 3943a1ae57 | 2026-12-24T17:46:15-07:00 | architect never produced a TaskList within the watcher floor (builder seat on a failing provider preset); the resumed attempt then closed on the harness "unknown model family" error. |
| 5139f1f4e9 | 2026-12-24T21:21:42-07:00 | after CHAIR ruled "no third skeptic consult", ARCHITECT emitted two literal "placeholder" handoffs instead of calling submit_tasklist; the floor advanced zero artifacts until the watcher stalled-floor paused it. |
| 5139f1f4e9 (resumed) | 2026-12-24T23:42:37-07:00 | the agent resumed the paused run manually; the resumed attempt re-paused at the floor, then paid calls continued after the pause and the watcher killed it at 23:43:03 ("spend still rising after pause"). |

## Root causes and fixes

1. No harness guard against placeholder handoffs: fixed in fleet 4a4444e - transfer() refuses an
   empty/placeholder ask back to the sender and instructs it to call its own artifact tool.
2. Prompt gaps inviting the deadlock: fixed by the Helium prompt audit applied in fleet 812b7a6
   (chair consult-deadlock ruling + concrete ask; architect after-CHAIR-rule submit_tasklist-only +
   blocked JSON form + placeholder ban; skeptic terminal FactCheck + transfer_to_chair protocol;
   current-run-truth rule in all 8 prompts).
3. Model sampling/reasoning headroom: preset fleet-architect v8 = temperature 0.1, reasoning
   max_tokens 32000, relace+primalabs fallback; fleet-remediation temperature 0.1.
4. Manual resume bypassed pause semantics: the poller is report-only (no auto-resume); resume
   requires owner-signed tokens (clear_halt + resume, run_id-bound, single-use); fleet.cli resume
   refuses an active halt without the owner token; launcher dry-run mutates nothing.

## Regression coverage

- fleet tests/fleet/test_handoff.py::test_placeholder_ask_is_refused_and_floor_does_not_move
- fleet prompt-family/config/brief/cli/prompt tests: 215 passed (preflight check fleet)
- Tools poller tests: 46 passed under Python313 (preflight check poller_tests)
- live kill-switch token selftest (Nexusmill/junk/setup_killswitch_selftest.json): bare resume
  refused (exit 2), owner-signed clear_halt clears, replay refused (exit 2), halted=false after.
