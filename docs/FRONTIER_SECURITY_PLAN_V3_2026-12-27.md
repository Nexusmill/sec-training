# FRONTIER SECURITY AGENT PLAN v3 — Helium 3-Options Reformulation

- Date: 2026-12-27 · Status: **SUBMITTED FOR HELIUM REVIEW** (pre-review draft v3.0; nothing here authorizes promotion, paid GPU rental or production teacher spend until owner GO on post-review gates).
- Supersedes: `docs/FRONTIER_SECURITY_PLAN_V2_2_2026-12-26.md` and the KG-bucketing / KG-alignment experiment line.
- Authoritative inputs: Helium 3-options review (`Nexusmill/docs/HELIUM_3_LORA_OPTIONS_REVIEW_2026-12-26.md`), exact bake-off accounting (`exact_bakeoff_accounting.json`, fixed-575 set), 15-run decode sweep + Helium prompt tests (`E:/sec-training/thinking_audit/`), live Vast.ai offer queries (`vast_offers_summary.json`), verified Kimi teacher API probe.

---

## 1. Owner objective and non-negotiable constraints (what success now means)

**Owner's refined target (verbatim intent):** Near-frontier performance on **procedural, verifiable, tool-augmented tasks** — agentic tool use, structured reports, code with test feedback, formal/SQL/regex tasks — **when knowledge is retrieved (Graph-RAG / tools) and verified by tools**, plus a **modest security-knowledge bump** that does not require a large footprint increase. Owner explicitly accepts Helium's reality check that encyclopedic frontier mastery in *every* knowledge-heavy domain purely inside a 4B dense weight tensor is out of scope unless footprint grows.

**Locked policies:**
1. **Pure bf16 LoRA training** (`UNSLOTH_LORA_BASE_INT8=0`; refuse 4-bit/8-bit base load in new trainer configs). Assistant-only loss masking (`-100` on system, user and tool/`<tool_response>` tokens), verified by unit test on every trainer. **Never truncate a trajectory mid-trace**: drop overlong examples whole and log counts.
2. **Q8_0 GGUF serving** on the local 16GB RTX 5080 for the 4B line. Helium's aside on Q4_K_M 7–9B is recorded as an *unadopted alternative* (would break owner's Q8_0 policy; Q4_K_M quality delta also confounds decode/training comparisons). ~7–9B Q8_0 or ~30B-A3B MoE Q4 weights exceed or crowd 16GB once KV cache for long traces is included — any base-size/quant change requires an explicit owner exception, not assumed here.
3. **No more KG loss or KG curriculum testing.** Option 2 (sequential KG curriculum bucketing) and Option 3 (auxiliary KG hidden-state alignment loss) are **RETIRED** as training mechanisms. Legacy files stay importable for historical reproducibility only.
4. **Teacher = our own model family (Kimi K3.2 Flash)** — NOT paid external frontier teacher APIs. Owner rationale: frontier models are increasingly restricting training of other agents and cost substantially more; this agent's model is near-frontier grade and is the designated teacher. Verified programmatic endpoint: OpenRouter `google/gemini...` not used — exact verified teacher model id `@preset/harness-kimi-k3-2-flash` (live response `model: "moonshotai/kimi-k3.2-flash"`, probe verified). Measured probe cost details: `$0.30/M` prompt tokens and `$1.20/M` completion tokens; preset prepends ~2.1k system tokens per call (must be accounted in cost and prompt-prefix cache/format handling).
5. **Governance:** G39 adversarial commit gate on every code commit; G47/G50 runtime config (JSON/env, no hardcoded tunables); G35 remediation rows; `ops/signing.py` byte-identical until the already-owner-signed YubiKey P-384 trust-root rotation lands cleanly in its own 2-commit rollout after Phase 0 merges. No historical rewrites, no `--no-verify`, no unsigned training launches.

---

## 2. Disposition of the 3 LoRA options and epistemic ledger

| Option | Evidence | Decision |
|---|---|---|
| **Option 1 — Baseline task SFT** | Scored 375/623 = **60.19%** (375/624 = 60.10%); fixed-575 subset 374/575 = **65.04%**; CE best 0.6938. Old config was confounded (`batch=1`, `lr=1e-4`, `maxlen=1024` mid-trace truncation, 29-row CE selection, `batch` exposure 1 sample/step). | **Retain as control reference only; re-run with repaired SFT recipe (Stage 1 below).** Never cite old 375/623 as the ceiling of SFT. |
| **Option 2 — KG-curriculum LoRA (Arm A)** | 320/624 = 51.28%; fixed-575 = 305/575 = **53.04%** vs base 65.04%; worse CE at every matched step 100–200; 145.6 min wall vs 79.6 min; adapter carries KG baggage. | **RETIRE sequential KG bucketing permanently.** 94 `>=32k` items produced 94 empty finals vs base 48/49. |
| **Option 3 — KG-alignment LoRA (Arm B)** | 318/624 = 50.96%; fixed-575 = 305/575 = **53.04%** (ties A); CE worse than A (0.7752 vs 0.7673 best eval); 113.1 min wall. Stratum H B best (59/68) noted honestly as a single stratum signal on confounded decode, not evidence for the KG alignment mechanism. | **RETIRE KG alignment loss (`kg_align_weight=0.0` hard-locked in new configs).** |

**Epistemic correction to Helium (verified in `scripts/kg_curriculum.py`):** `kg_alignment_loss` is `1 - cosine(hidden_mean, target_vec)` (range `[0, 2]`), **not** BCE. Mean `0.69393` therefore implies mean cosine `~0.306`, **not** `ln(2)` random-chance guessing. We reject Arm B on the **measured task and CE no-gain** against matched A (and large deficit vs untouched baseline), not on the `ln(2)` interpretation. KG embeddings themselves are not proven useless — Helium's relocation of KG to retrieval/task-generation/sampling is what we adopt.

**Other measured lessons folded in:**
- Baseline `artifact_hash` was `unknown` and 1–2 items unscored (`test-e-82` / `test-e-18`) → bake-off verdicts correctly stamped `INVALID/RERUN` for promotion. Plan v3 requires pinned GGUF SHA-256 in report header, **0 unscored items** (error/timeout scored as FAIL or explicit non-scored exclusion reported and gated at 0), and complete denominator accounting before any gate comparison is valid.
- **Zero-shot untouched Qwen3.5-4B audit on the battery is still missing** — highest-priority measurement (Stage 0a). Model `vocab_size=248,320`, hidden 2560: at 16k sequence an unchunked logits tensor alone is `16384 × 248320 × 2 B ≈ 8.14 GB` bf16 (`~16.3 GB` fp32) *per sequence* before backward — hence **chunked/fused cross-entropy is mandatory** on 16GB GPUs above 4k tokens, and is benchmarked at 4k/8k/16k before any long-context run.

---

## 3. Where the KG is used instead (Helium's 3 non-loss homes)

1. **Inference/rollout Graph-RAG tool `lookup_cwe_graph(id)`** — deterministic local query over our already-versioned `manifests/kg/kg_source.json` (`nodes`, `rels`, `names`, `edges` arrays; verified relations present include `ChildOf`, `CanPrecede`, `CanFollow`, `related_CAPEC`, `StartsWith`, `Requires`, `PeerOf`, `Overlaps`, `CanAlsoBe` — note `Mitigations` edges are **not** in current `rels`, so mitigation prose is served only from a separate license-cleared MITRE mitigation pack or returned `null`, never fabricated). Target warm p95 lookup <50ms, zero network calls. Agentic security rollouts and eval tool-use tracks receive this tool plus code/test/shell verifiers where task-appropriate. Zero parameter capacity spent memorizing static taxonomy edges.
2. **Offline multi-hop synthetic task generation** — walk 2–4 hop KG paths (`StartsWith → CanPrecede → related_CAPEC`, etc.) to compose novel multi-step security scenarios with ground-truth CWE/CAPEC chains and **programmatic rubrics/verifiers** (not LLM-judged prose grading). Every generated task logged with `kg_path`, `prompt_hash` (SHA-256), difficulty and verifier spec.
3. **KG-neighborhood stratified coverage & sampling weights** — audit subgraph coverage so rare CWE neighborhoods are not drowned out by hub CWEs (SQLi/XSS); sample with inverse-hub bounded weights **as balanced i.i.d. sampling probabilities every epoch — never sequential curriculum buckets**.

---

## 4. Decode & system-prompt findings (measured this session, 32 fixed disjoint items across C-run / F-run / C-ok / H)

Summary across the 15-run decode sweep: **thinking budget (2k or 8k) eliminated empty final answers** — 0 empty answers across all 12 budgeted runs (384 generations), whereas `c1` (no budget) had 3–9 empties per model. **2k beat 8k**: at temp 0.7 same sampling, combined 74/96 (**77.1%**) vs 66/96 (**68.8%**) and ~2.6× fewer mean tokens (1166 vs 3057).

Direct measured cells (verbatim run JSONs in `E:/sec-training/thinking_audit/`):

| Run (no system prompt rows first) | Model | Pass/32 | Empty final | Mean tok | Wall min | C-run / F-run / C-ok / H |
|---|---|---|---|---|---|---|
| c2_t07_think2k_10k (no sys prompt) | baseline | 27/32 | 0 | 1140.8 | 2.11 |
| c2_t07_think2k_10k (no sys prompt) | arm_a | 23/32 | 0 | 1567.9 | 2.8 |
| c2_t07_think2k_10k (no sys prompt) | arm_b | 24/32 | 0 | 787.5 | 1.48 |

| h4_hel_prim_2k10k__arm_a | 24/32 | 0 | 849.5 | 1.59 | 4/8 / 7/8 / 6/8 / 7/8 |
| h4_hel_prim_2k10k__arm_b | 28/32 | 0 | 672.9 | 1.2 | 4/8 / 8/8 / 8/8 / 8/8 |
| h4_hel_prim_2k10k__baseline | 23/32 | 0 | 1127 | 1.99 | 3/8 / 6/8 / 8/8 / 6/8 |
| h5_my_c5prompt_2k10k__arm_a | 27/32 | 0 | 1441.9 | 2.53 | 3/8 / 8/8 / 8/8 / 8/8 |
| h5_my_c5prompt_2k10k__baseline | 28/32 | 0 | 1533.4 | 2.62 | 4/8 / 8/8 / 8/8 / 8/8 |

Key takeaways carried into plan defaults (with one important causal caveat flagged for review):
- Default **candidate** decode for rollouts/dev screen: `--reasoning-budget 2048` + Helium Primary system prompt (anti-meta-policy, single-verification, calibrated commitment) and sampling `temp=0.7, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.5, repeat_penalty=1.0`. Helium Primary @ 2k/10k produced 28/32 on Arm B at 672.9 mean tokens and 24/32 on Arm A, 0 empties on all three models. (Prompt choice is not declared final on 32 items: we freeze 1–2 candidates and A/B once on `dev_160`.)
- **Causal confound we refuse to hide:** a `thinking_budget=2048` hard budget mechanically stops long chains at inference time, which *masks* `>=8k` runaway metrics without the weights learning better stopping. Therefore **runaway / anti-loop metrics are measured twice**: (a) under the fixed serving decode (`budget=2048`) for user-facing quality, and (b) under an **unbudgeted audit decode** (`reasoning_budget=0/off`, `max_tokens=16384`, fixed prompt) to verify that DPO/RLVR genuinely reduced learned looping propensity. Gates apply to the unbudgeted audit metric so serving budgets cannot fake a pass.

---

## 5. Mandatory evaluation protocol (`dev_160` → full battery promotion)

- **`dev_160` pool:** 160 stratified items = **20 per stratum A–H**, frozen seed and SHA-256 manifest, used for *every* hyperparameter/checkpoint/adapter-merge decision. Strict separation from all SFT/RFT/DPO/RLVR/teacher training prompts (item ID + prompt SHA-256 + normalized 16-token shingle Jaccard below configured threshold, verified in unit tests).
- **Partition vs the 624 battery (explicit decision point):** the legacy 624 battery is our only established A–H scored reference. Two honest options — we default to **(B)** and ask Helium to confirm:
  - (A) Carve `dev_160` out of the 624 into `dev_160` + `test_464`, and **never report 624 aggregate promotion claims on dev-contaminated items again** (historical 624 numbers then remain historical legacy only). Clean, but breaks exact 624 comparability with Opt 1's 60.19%.
  - (B) Keep legacy 624 untouched as final promotion test and build a **separate 160-item held-out dev pool** stratified 20/stratum A–H from *disjoint* held-out task sources / newly generated verifier-checked items of matched difficulty, decontaminated (normalized 16-token shingle Jaccard + AST/template/entity hash dedup) against all 624 prompts and all training prompts. Preserves clean full-624 promotion comparability with base/Opt 1. *(This is our primary choice; `dev_160` harness spec explicitly forbids mixing the two.)*
- **Screen settings:** `dev_160` at `max_tokens` screening cap **8,192** (fast screen, ~15–25 min) and both decode tracks from §4 where anti-loop attribution matters. Report: `pass@1`, runaway rate (`>=8k` completion tokens OR empty final answer), veto failures, median & p95 completion tokens, and **paired exact McNemar p-value** vs control.
- **Promotion rule:** no full-battery run for routine checkpoint selection. Full 624 (with pinned `artifact_hash`, 0 unscored, predeclared `max_tokens` cap — 8,192 for loop-comparable runs, plus optional legacy 32k bridge run once on final candidate only) runs **only** on a checkpoint that already passed its `dev_160` gate.
- **Private anti-memorization anchor:** procedurally regenerated private task variants (fresh entities/AST seeds generated after training data freeze) evaluated at milestone promotions so template memorization cannot masquerade as capability.

---

## 6. Data engine, model ladder and numeric go/no-go gates

Unifying Helium's §2 5-stage roadmap with §5 Experiments 1–3 (resolving their differing thresholds explicitly: **per-experiment pilot pass gates** apply to pilot progression; **stage summary cumulative gates** apply to advancing to the next roadmap stage):

### Stage 0 — Clean zero-shot audit + freeze infrastructure (`1×5080`, ~2–3h, $0 API)
- 0a. Untouched `Qwen3.5-4B` bf16 → Q8_0 GGUF benchmarked on `dev_160` and once on full 624 (legacy ground-truth anchor, pinned artifact hash, 0 unscored). Record decode config in manifest.
- 0b. Freeze `dev_160` pool (Option B above), verifier registry and `kg_source.json` SHA-256 manifest.
- **Gate:** baseline floor recorded and reproducible (two repeated `dev_160` runs at temp 0 for deterministic-scoring sanity or temp 0.7 fixed-seed variance band measured); 0 unscored.

### Stage 1a — Repaired baseline LoRA SFT pilot (Helium Exp 1, `1×5080` ~2.5h, $0 API)
- Data: `dataset_v4` (148 rows) treated as **smoke test only**. Pre-audit drops rows exceeding 4096 tokens (never mid-trace slice), lacking closed `</think>` or final answer, or with >3 repeated 8-grams / meta-policy loops; writes audit JSON with kept/dropped counts. Verify assistant-only `-100` masking and exact chat-template thinking-tag serialization before training starts.
- Recipe: `Qwen3.5-4B` bf16 (`UNSLOTH_LORA_BASE_INT8=0`), `r=16, alpha=32, dropout=0.05`, all 7 linear projections, `use_rslora=False`, `gradient_checkpointing='unsloth'`. **`eff_batch=16` (`batch=1, grad_accum=16`)**, `lr=3e-5` cosine (`min_lr_ratio=0.1`), warmup 10%, `wd=0.01`, `clip_grad=1.0`, `maxlen=4096` (fallback 2048 ONLY on measured OOM with row pre-filter, never slice), `epochs=3`, **random shuffle every epoch** (`kg_align_weight=0.0`, no KG loader). Save epoch 1/2/3; select by `dev_160` task score (pass@1 primary, tie-break lower p95 tokens then lower CE), **not** 29-row CE. Optional seeds 51, 52 if <10 min each.
- **Math check Helium asked us to internalize:** 148 rows at `eff_batch=16` gives only **~9 optimizer steps/epoch (~28 total over 3 epochs)** — SFT here is a *formatting/hygiene control*, not a capability leap; real learning signal must come from Stage 2 data scale. Fallback `lr=1e-5` run executed before declaring recipe dead.
- **Pilot PASS:** `dev_160` pass@1 ≥ zero-shot base (Δ ≥ 0 pp), runaway (unbudgeted audit) ≤ base, veto failures ≤ base, smooth loss.
- **HARD KILL:** `pass@1` drops ≥3 pp vs zero-shot base at **both** `lr=3e-5` and `lr=1e-5`, or unbudgeted runaway doubles → halt SFT on `dataset_v4`; audit serialization/masking line by line before larger runs.

### Stage 1b — RFT/STaR + Verifier pilot (Helium Exp 2, `1×5080` ~3–5h local, $0 API)
- Roll out from best of (zero-shot base, Stage 1a winner) — local Q8_0 server with thinking budget 2048: **k=8** rollouts/prompt on ~200–300 verified tasks (existing verified train-only tasks + KG multi-hop generated tasks with programmatic verifiers; disjoint from `dev_160`/624). Sampling `temp=0.7, top_p=0.95, max_tokens=4096` (budget 2048 thinking).
- Filter: verified pass by programmatic verifier, closed `</think>` + non-empty final answer, 0 veto flags, ≤3 repeated 8-grams. Keep **shortest** clean pass (optionally 2nd shortest when `pass@8 ≤ 0.5`); mix **30%** (20–30% band) clean curated replay rows. Log `prompt_hash`, `pass_at_k`, `completion_tokens`, `verifier_reason`.
- Train: fresh from base (avoid compounding pilot noise) or continue from Exp 1 best with `lr=2e-5, r=16, alpha=32, eff_batch=16, epochs=2, maxlen=4096`, cosine, random shuffle, verified assistant-only masking.
- **Pilot PASS:** `dev_160` `pass@1 ≥ +3.0 pp` over Stage 1a winner **or** `≥ +2.0 pp` with p95 tokens down ≥25%, zero increase in veto failures.
- **Pilot HARD KILL / Teacher trigger:** `<35%` of prompts yield a clean passing rollout at `k=8` **or** `dev_160` gain `< +1.0 pp` → stop pure self-bootstrap on that prompt pool and route **only the `pass@8=0` hard subset** to the **Kimi K3.2 Flash teacher** (§7), with verifier re-filtering of teacher traces (teacher output is *candidate* data, never trusted unverified).

### Stage 1c — Anti-loop DPO pilot (Helium Exp 3, `1×5080` ~1.5–2.5h, $0 API)
- Reuse Stage 1b `k=8` on-policy rollouts — **zero extra inference budget** — for 150–400 `(prompt, chosen, rejected)` pairs:
  - `chosen`: verified pass, closed think, non-empty final, concise (`<2,048` tokens ideally), 0 veto.
  - `rejected` (priority): (1) looping/runaway (`>=3k–4k` tokens or n-gram loop or empty final — truncated in stored pair text at 4,096 tokens **only** as preference-pair display/context cap for offline pair construction? **Clarification:** we cap *context length budget* via `maxlen=4096` by selecting shorter rejected candidates, never mid-trace slicing training labels where tokenizer truncation cuts off the final answer — for loop negatives truncated at token boundary before final answer, sequence is explicitly a runaway negative, and we ALSO mix concise-wrong negatives so "short" is not trivially correlated with `chosen`), (2) veto/refusal failure on benign synthetic security task, (3) wrong verified final answer. Mix runaway and concise-wrong negatives so length is not a spurious 100% separator.
- Recipe: init from Stage 1b winner (or Stage 1a/base if 1b killed), LoRA `r=16, alpha=32`, **DPO `beta=0.1`**, **offline precomputed reference logprobs** (computed once on bf16 base+adapter snapshot before DPO training so live training needs no second model in VRAM — target bf16 VRAM ≤12GB on 16GB 5080), `lr=5e-6`, `eff_batch=16`, `epochs=1`, `maxlen=4096`, cosine, `clip_grad=1.0`, optional **RPO NLL anchor `0.05–0.1 × SFT_loss(chosen)`** to prevent chosen-likelihood collapse. Also evaluated as alternative: **SimPO** (reference-free) only as a controlled config ablation on `dev_160` if DPO ref pipeline shows instability.
- **Pilot PASS (triggers full-battery confirmation):** on `dev_160` (measured on **unbudgeted audit decode**): (1) `>=8k`/empty runaway cut **≥50% relative** (target `<2.5%` on full 624), (2) p95 completion tokens down **≥40%**, (3) `dev_160` pass@1 non-regression vs Stage 1a/1b winner (target +2–5pp from recovered items), (4) veto failures non-increasing and Stratum H drop `<2` items.
- **Pilot HARD KILL:** `dev_160` pass@1 drop `>2 pp` vs prior winner → discard DPO adapter; adjust beta/rejected mix on pilot only.
- **Stage 1 cumulative go/no-go gate (from Helium Stage 1 summary table):** `dev_160` pass@1 **≥ +4 pp cumulative over zero-shot base**, unbudgeted audit `>=16k` empty-final rate **<2%**, p95 tokens down **≥40%**. Only then run full 624 confirmation.

### Stage 2 — Verifier Data Factory SFT + DPO scale-up (`1×5080` ~1–3 days OR rented `8×5090` ~2–6h)
- Scale to **1.5k–5k verified tasks (5k–15k concise verified trajectories)** across agentic tool-use (with `lookup_cwe_graph` + code/shell verifiers), structured security reports (schema + exact CWE/CVSS/section rubrics), code with unit-test feedback (sandboxed test runner), SQL execution equivalence (sqlite backend for deterministic subset), regex match suites, formal/logic checkers. Cross-family Kimi K3.2 teacher used selectively on hard `pass@k` tail prompts if budget-approved (not blanket distillation of easy prompts the model already solves).
- Mix: **20% cross-domain/general replay** (floor 20%, target 20–30%) to prevent narrow security overfitting; KG balanced sampling weights.
- Sequence length: `seq_len=4k–8k` (assistant-only masking, whole-row length filter). Test 16k with **fused/chunked linear CE** only after standalone VRAM proof on 1 GPU; full-battery run `seq_len=8k–16k` SFT/RLVR is the main justification for renting 8×5090.
- **Stage 2 Go/No-Go Gate:** full held-out 624 **≥72%** (+12 pp over Option 1's ~60.1% baseline), veto failures **<2%**, unbudgeted runaway **<2%**, general code/math reference suite regression **≤1.5 pp**.

### Stage 3 — RLVR (GRPO) on verifiable medium-difficulty tasks
- Prompt pool **1k–5k** prompts filtered to empirical **0.1 < pass_rate < 0.8** (learnable frontier zone; zero-variance all-pass/all-fail groups dropped when batch composition allows), group size **`G=8`**, bf16 policy + frozen reference KL control.
- Reward = primary programmatic verifier pass (binary/graded verifiable rubric only — **no LLM-as-judge reward**) + small format reward (closed think + parseable final answer) − explicit runaway/length penalty calibrated so a *wrong concise* answer scores below a *right longer* answer and an *overlong/looping right* answer is penalized without rewarding empty answers (anti-hacking unit tests required). Assistant-only policy-gradient token masking (prompt/tool tokens contribute zero loss).
- Hardware: `1×5080` feasible **only at `seq_len ≤ 4k`** and slow (days); rented `8×5090` unlocks real `8k–16k` RLVR in hours–1 day (4 GPUs vLLM rollout workers + 4 GPUs FSDP/DDP policy trainer, or co-located async with bf16 policy).
- **Gate:** **≥ +5 pp** additional verified gain over Stage 2 SFT+DPO on unseen task pool, with zero runaway spike on unbudgeted audit decode.

### Stage 4 — Multi-domain specialist expansion & modular footprint
- Expand 3–5 target domains aligned to owner's near-frontier target: **(1) coding/SWE with test feedback, (2) SQL/data & regex/formal symbolic tasks, (3) agentic tool use & structured extraction/reports, (4) math/logic, (5) deeper security specializations** (cloud/IAM misconfiguration analysis, binary/vuln triage triage-via-tools, log/forensics analysis — tool-grounded, not memorized-CVE trivia).
- Architecture: **single shared frozen Qwen3.5-4B Q8_0 base + modular specialist LoRA adapters** (~80–160 MB per adapter on disk at r=16, negligible compared to a second model) either **routed per domain/task type** (router selects adapter by explicit task metadata/tool route, zero runtime classifier hallucination) or **periodically merged via TIES/DARE/task-arithmetic** + short multi-domain replay SFT stabilization pass. Every new domain must clear its own verified `dev_160` domain gate AND retain **≥98.5%** of Stage 3 security and prior-domain scores (max **−1.5 pp** drop per prior domain).

---

## 7. Teacher design — Kimi K3.2 Flash (our own near-frontier model), replacing external frontier D3

- **Model & channel:** OpenRouter model id `@preset/harness-kimi-k3-2-flash` (verified live `model: "moonshotai/kimi-k3.2-flash"`). Cross-family teacher (Kimi → Qwen3.5-4B student) avoids pure self-distillation echo-chamber collapse while avoiding frontier-API refusals of agent-training requests. **Template hygiene:** normalize teacher outputs into Qwen's exact chat/tool schema and strip any Kimi-specific control tokens/role wrappers; unit-test serialization on sample traces; verifier-check every accepted trace.
- **Preset system-prompt caveat (measured):** the `@preset/...` path prepends ~2.1k system tokens per call (measured `prompt_tokens: 2143` on a 2-word user probe). We will (a) pin teacher generation with an explicit user-level output contract ("output concise reasoning summary + final answer; no meta-policy commentary") and strip prompt-echo artifacts via post-filter, (b) check whether OpenRouter prompt caching applies across batch calls with identical preset prefix to cut input cost, and (c) verify actual billed `usage.cost` on the first 20-trace pilot before scaling. **Never assume the preset prompt is free or invisible.**
- **Targeted scope only:** teacher is invoked on prompts with `pass@8 == 0` or below configured solvability threshold (plus seed high-quality multi-turn tool-use exemplars for `lookup_cwe_graph` tool-call formatting that local base rarely emits cold). Not blanket re-generation of tasks RFT already solves ($0 self-gen for those).
- **Cost preview (G19) and hard caps (estimate, verified rates):** measured probe cost components indicate ~`$0.30/M` input and ~`$1.20/M` output tokens. Estimate for a **5,000-trace** batch at ~3k input (incl. preset prefix uncached) + ~2.5k output tokens/trace: `15M in ≈ $4.5 + 12.5M out ≈ $15` = **~$19.5–$30 total** (cached prefix could reduce input further; verify billed usage live). Hardcoded-in-config pilot caps: **$25** pilot ceiling (first 500 hard traces ≤ ~$3 preview-verified), cumulative program spend bounded by the owner-signed **$500 program contract** (`budget_ceiling_usd=500`, payload sha256 `650595a4…` signed on YubiKey — signed batch artifacts verified; live trust-root rotation pending Phase 0 merge). The teacher script defaults to **dry-run cost preview with zero network calls** and refuses `--execute` unless estimated and cumulative spend stay under the configured cap.
- **Verification gate on teacher data:** every teacher trace is executed/graded by the task's programmatic verifier; only verifier-passing traces with clean final answers enter RFT/SFT mixtures. Rejected teacher traces are logged with `verifier_reason` and optionally used as DPO `rejected` examples *only* when paired against a verified-passing completion for the same prompt (never as negative without verified positive anchor).

---

## 8. Compute plan and Vast.ai rental options (live-researched, no instance rented yet)

### Local free default (`1× RTX 5080 16GB`)
Stages 0, 1a, 1b, 1c run locally ($0 compute). Long-context >4k requires fused/chunked CE benchmark proof first.

### Vast.ai account facts (verified via authenticated read-only CLI)
- CLI: `C:\Users\User\.local\bin\vastai.CMD` authenticated. Account **balance = $0** (`autobill_amount: null`, `billing_creditonly: 1`, `can_pay: true`) — owner must manually add Vast credits in the web console before *any* instance can launch. **No instance will be created without explicit owner GO and budget cap.**
- Spot/interruptible caveat (from Vast CLI skill + docs): default `create instance <offer_id>` bills on-demand `dph_total`; spot bidding requires both `--type bid` and `--bid_price` and can be interrupted — only use spot for checkpoint-resumable SFT jobs (checkpoint every N steps to local host synced via rsync/object storage), not for non-resumable RLVR control loops unless preemption recovery is tested.

**Verified live on-demand offers** (filter `verified=true reliability>=0.95 rentable=true`, sorted cheapest first; min = single cheapest offer, median = median of cheapest returned sample up to 20 offers — NOT whole-market median):

| GPU config | Offers in query | Min $/hr (on-demand) | Cheapest-sample median $/hr | Live spot bid min / median $/hr |
|---|---|---|---|---|
| 1× RTX 5090 32GB | 20 | **$0.45** | $0.59 | n/a (use 1× on-demand local) |
| 2× RTX 5090 | 20 | **$0.93** | $1.14 | — |
| 4× RTX 5090 | 20 | **$1.87** | $2.67 | **$1.49 / $2.08** |
| 8× RTX 5090 | 15 returned | **$3.95** | $6.62 | **$2.18 / $3.74** (interruptible) |
| 4× RTX 4090 24GB | 20 | $1.55 | $1.72 | — |
| 1× L40S 48GB | 9 | $0.67 | $0.73 | — |
| 1× H100 SXM 80GB | 5 | $2.31 | $2.33 | — |

**Docker images / templates research (verified against official sources):**
- Vast template search syntax is `vastai search templates '<field> <op> <value>'` (e.g. `count_created > 100`), NOT positional free-text keywords.
- Official Unsloth Docker image is **`unsloth/unsloth`** (from official `unslothai/unsloth` GitHub README; NOT `unslothai/unsloth`, which 404s on Docker Hub).
- Vast maintained PyTorch image `vastai/pytorch:cuda-12.8.1-auto` (also `cuda-12.9.2-auto`, `cuda-13.0.3-auto` and alias `@vastai-automatic-tag`) exists. Official `pytorch/pytorch` Docker Hub cu128 tags verified live include **`2.10.0-cuda12.8-cudnn9-devel`** and **`2.11.0-cuda12.8-cudnn9-devel`**. **RTX 5090 (Blackwell, `sm_120`) requires CUDA 12.8+ PyTorch builds** — never bring a cu121/cu124 image to a 5090 host. Pin exact image digest/tag on launch and verify `torch.cuda.get_device_capability() == (12, 0)` + a bf16 matmul smoke test before training.
- Create hygiene: `--disk 150` GB minimum (models + adapters + checkpoints + datasets), `--ssh --direct`, register a **dedicated rental-only** SSH public key via `vastai create ssh-key` (never copy any owner private signing keys to a rented host). Keep `llama-server` / vLLM / Jupyter ports closed to public internet; access via `ssh -L` local port forwarding. Put no YubiKey material, `.env` master keys or signing roots on rented hosts.

### Estimated run-time options (for owner decision — estimates labeled `estimate`, NOT measured wall times)
| Option | Hardware & mode | Est. cost basis | Workload fit |
|---|---|---|---|
| **R0 — Local only** | Own RTX 5080, $0/hr | **$0** | Stages 0–1 complete + Stage 2 slow 4k-seq run (1–3 days) + Stage 3 slow ≤4k GRPO (days). |
| **R1 — Short 8×5090 burst (on-demand)** | `8×5090` cheapest live floor $3.95/hr (budget planning median of cheapest-15 $6.62/hr) | `estimate` **$32–$53 for an 8h block** at floor-to-median $/hr (up to ~$100 if matching pricier multi-GPU hosts — filter to specific `dph_total` ceiling in search query) | Helium's Stage 2 8×5090 estimate `~2–6h` for SFT+DPO data-factory epoch + buffer → budget **4–10h ≈ $16–$66** at $3.95–$6.62/hr. Use max-price filter `dph_total <= 4.5` to cap exposure. |
| **R2 — 8×5090 spot for checkpointed SFT/RLVR pilot** | `8×5090` spot bid at `min_bid` (live min $2.18/hr, sample med $3.74/hr) | `estimate` **$10–$40** for 4–10h *if not preempted*; requires frequent checkpointing + auto-resume test | Checkpointable Stage 2 SFT/DPO runs only; keep on-demand fallback offer IDs pre-searched. |
| **R3 — 4×5090 mid-size training box** | `4×5090` on-demand min $1.87 (med $2.67) or spot $1.49–$2.08 | `estimate` **$7.5–$27** for 4–10h | 8k-context SFT (FSDP/DeepSpeed shard across 4×32GB = 128GB aggregate VRAM) and small-group GRPO; cheaper than 8× if 8× single-node NVLink offers are scarce (15 offers returned). |

---

## 9. Execution order, work items and fleet build-out (registered this session)

**Sequence discipline:** Phase 0 governance PR (`phase0-governance`, T1–T4) lands first via existing drain/push/CI/merge; then the 2-commit YubiKey ECCP384 owner trust-root rotation uses the **already signed & verified** signatures (`exp` before 2026-12-30T03:42:35Z — time-bounded, so execute promptly after merge). Fleet builds run in **separate git worktrees branched from Phase 0 HEAD** (`C:/Users/User/source/repos/sec-training-worktrees/<name>`, branch `fleet/<slug>`) so fleet never touches the Phase 0 / YK working checkout and every commit still passes the G39 external gate.

**Six work items registered in `work` registry (all `type: full` with `work/specs/<slug>/spec.md` and `## Definition of Done` in `pbi.md` for fail-closed `fleet brief`):**
1. `sec-training/dev160-eval-harness` — frozen disjoint 160-item pool + decontamination + pass@1/runaway/veto/p50/p95/McNemar metrics + promotion gate.
2. `sec-training/kg-graphrag-and-taskgen` — deterministic `lookup_cwe_graph(id)` over `kg_source.json`, multi-hop verifiable task generator, KG-neighborhood balanced sampling weights (no sequential buckets).
3. `sec-training/verifier-rft-dpo-pipeline` — deterministic code/regex/JSON/SQL/label verifiers, RFT shortest-clean filter + 30% replay, anti-loop DPO pair builder, assistant-only `-100` mask builder.
4. `sec-training/sft-repair-exp1` — repair `scripts/train_qwen35_v2.py` (eff_batch 16, lr 3e-5 / fallback 1e-5, maxlen 4096 whole-row filter, random shuffle, KG forced off, pure bf16) + zero-shot/repaired-SFT runner + audit report.
5. `sec-training/kimi-teacher-distill` — targeted Kimi K3.2 Flash trace generator on `pass@8=0` tasks with dry-run G19 cost preview, hard budget caps inside $500 contract, model-family check and verifier-only acceptance.
6. `sec-training/rlvr-grpo-stage` — GRPO config/trainer scaffold with 0.1<p<0.8 difficulty filter, verifiable+format+length reward, KL control, assistant-only token masking and CPU unit-tested loss math.

**Fleet usage:** compose fail-closed briefs via `fleet brief <repo/slug>`, run `fleet run "<brief>" --lane engineering --repo <worktree> --budget <per-run USD cap>` on the live fleet seats, review gate-verified diffs, and merge back after local proving commands and Helium plan approval. Training runs themselves do **not** auto-start from fleet code merges — each physical GPU training run and every teacher `--execute` batch still requires passing the Phase 0 `pre_train_gate.py` checks (signed receipts, dataset/license binding, throughput/serving gates) and explicit owner GO where spend or hardware state changes.

---

## 10. Specific questions for Helium review

1. **Option B `dev_160` (separate disjoint 160-item held-out pool) vs Option A (split legacy 624 into 160 dev + 464 test):** confirm Option B is sound *provided* A–H difficulty is matched to legacy strata and decontaminated by AST/template/entity hashes — or is splitting 624 the stronger statistical design despite losing exact 624 historical comparability?
2. **Unbudgeted audit decode vs budget-2048 serving decode:** do you agree runaway reduction gates must be measured with thinking budget OFF (16k cap) to avoid the inference-time reasoning budget mechanically masking learned looping, while reporting budget-2048 user-facing metrics separately? Is 16k unbudgeted cap long enough or too expensive on `dev_160`?
3. **Stage 1a value given only ~28 optimizer steps** on 148 rows at `eff_batch=16`: keep this 2.5h control or skip straight to RFT (`k=8` self-bootstrap from untouched base) and reserve SFT for Stage 2's 1.5k–5k verified tasks?
4. **Cross-family Kimi K3.2 → Qwen3.5-4B teacher traces:** what specific formatting/verbosity pitfalls should our post-filter reject (e.g., missing Qwen `<think>` tags when we convert reasoning summaries into Qwen thinking blocks — should teacher traces include synthesized `<think>` blocks or non-thinking concise CoT+few-shot prompt format at train time)? How do we prevent training a model to depend on a system prompt it won't always have?
5. **DPO negative construction & `maxlen=4096`:** does excluding mid-trace truncation conflict with including *unclosed/looping* `rejected` sequences (which by definition lack a clean final answer)? Recommend exact labeling/sequence-boundary handling for unclosed `rejected` vs concise-wrong negatives.
6. **8×5090 topology & stage priority:** given our 16GB local card and your estimate that Stage 2 needs 2–6h on 8×5090 vs Stage 3 RLVR needing 8×5090 most — do you recommend renting 8×5090 for Stage 2 at all, or running Stage 2 SFT on local 5080 / 4×5090 and reserving rented 8×5090 strictly for GRPO (Stage 3)?
7. **Anything in Plan v3 that is still over-fitted to the 624 legacy benchmark or our 32-item decode subset** — name the highest-risk assumption we should test first for $0.
