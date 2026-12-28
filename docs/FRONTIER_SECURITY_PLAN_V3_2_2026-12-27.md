# FRONTIER SECURITY AGENT PLAN v3.2 — Authoritative Consolidated Plan (Helium Stage 0 GO + Owner Per-Domain & Foundation-Fork Architecture)

- Date: 2026-12-27 · Status: **Helium verdict on v3.1: GO FOR STAGE 0** (once the 6 work items pass G39 merge gates with 3 lightweight pre-merge checks — all folded below). Stage 1c DPO requires D5 patch before running (folded into `verifier-rft-dpo-pipeline` blocking acceptance). Stage 2/3 and Domains 2+ and MoE remain gated as specified below.
- Authoritative chain: supersedes v3.0, v3.1 and Plan v2.2. Review receipts:
  - Helium v3.0 review (`HELIUM_PLAN_V3_REVIEW_2026-12-27.md`): APPROVE WITH REQUIRED CHANGES, billed `$0.07505775`.
  - Helium v3.1 closure review (`HELIUM_PLAN_V3_1_REVIEW_2026-12-27.md`): billed **`$0.0698175`**, finish `stop`, 11,657 chars — **6/8 prior defects CLOSED outright**, D4 CLOSED architecturally (fail-closed ToS gate deferred to owner only if triggered), D2 & D5 flagged minor with exact one-line fixes (both now folded into v3.2 and blocking work-item specs). Separate-per-domain models rated *"strictly better than TIES-merging a 4B model across heterogeneous domains."*
- v3.2 adds: (a) Helium's D2, D5, chunked-CE backward and Stage 0 manifest checks verbatim into plan + work specs; (b) Helium's exact MoE top-2 / 16GB residency / DeltaNet-trunk corrections; (c) owner's **Foundation Fork question** resolution (gated shared general-competency starting checkpoint before branching separate domain models).

---

## 1. North star, locked policies and per-domain standalone model architecture

**North star (owner):** Near-frontier performance on **procedural, verifiable, tool-augmented tasks** — agentic tool use, structured reports, code with test feedback, formal/SQL/regex — with **retrieved knowledge (Graph-RAG/tools) and tool verifiers**, plus a **modest security-knowledge bump**. Encyclopedic frontier breadth purely in 4B weights is explicitly out of scope.

**Locked policies:**
- Pure **bf16 LoRA training** (`UNSLOTH_LORA_BASE_INT8=0`); assistant-only `-100` masking on system/user/`<tool_response>` tokens verified by unit test; **never truncate mid-trace** (whole-row length filter + drop counts logged).
- **Q8_0 GGUF serving** per domain model (~4.2–4.5 GB weights per 4B model) on local 16GB RTX 5080. **Keep the unmerged bf16 LoRA adapter (~100–300 MB) alongside EVERY Q8_0 GGUF** (Helium gap 3): negligible disk cost, enables `llama.cpp --lora` runtime switching without full-model reload and preserves clean inputs for future upcycling/merging.
- **Separate standalone model per domain** (owner decision): each domain model is its own complete model checkpoint + its own Q8_0 GGUF, routed explicitly by task type to its domain model. **No mid-turn model hot-swapping** (hot-swapping a ~4.5GB GGUF mid-trajectory evicts KV cache and adds multi-second reload latency): keep **30% general/tool/report replay inside every domain run** so the `security` model itself can emit its Python patches, unit-test calls and JSON reports within one turn; an orchestrator picks the right domain model **at task start**. Up to **2** Q8_0 4B models (~8.6–9.0 GB combined weights) *can* be co-resident in 16 GB VRAM if a router ever needs instant side-by-side endpoints, bounded by a co-residency checker (`2*weights + KV ≤ 14.5 GB`).
- **KG only as retrieval & task/sampling scaffolding:** deterministic Graph-RAG `lookup_cwe_graph(id)` from versioned `manifests/kg/kg_source.json` (`<50 ms` warm p95, `found=False` for unknown IDs, `mitigations: null` unless a license-cleared MITRE pack is configured — never fabricated), offline 2–4 hop verifiable multi-hop task synthesis, KG-neighborhood balanced sampling weights. **KG loss and sequential KG buckets permanently retired** (`kg_align_weight=0.0` hard-forced in new trainer configs).
- G39 external commit gate on all code, G47/G50 JSON config tunables, G35 remediation manifest, `ops/signing.py` byte-identical (`git hash-object` == HEAD blob verified) until the separately signed YubiKey P-384 trust-root rotation.

---

## 2. Where to start each domain model: the Foundation Fork (owner's question, answered and gated)

**Owner question:** *"if you think we should raise base competency level before domain training to provide all domains with a better starting model what do you think of that?"*

**Answer — YES, as an EMPIRICALLY GATED shared starting checkpoint (`Qwen3.5-4B-Found`), NOT an assumed mandatory stage:**
- **What it is:** A single shared **general-competency foundation pass** run once from untouched `Qwen3.5-4B` that teaches **cross-domain process and hygiene competency** — tool-call JSON/schema discipline, concise `<think>` budget hygiene + single verification before committing an answer, structured JSON/report formatting, basic code-with-test self-correction, anti-loop / no-meta-policy reasoning habits. Then each domain model branches from that common parent and trains on its domain-verified tasks, exporting its own separate standalone full model (domain LoRA merged out cleanly, adapter also retained).
- **Why process/hygiene and NOT "pump raw base IQ":** Cross-domain *procedure* transfers cleanly to every domain and only needs to be learned once (avoids repeating identical tool-format and anti-loop training 4 times — Helium's own Compute-order duplication critique in §2.2 of the v3.1 review: Helium independently recommended A/B-testing initializing Domains 2–4 from a shared Stage-1c anti-loop/format checkpoint vs raw base!). Trying to broadly raise parametric "intelligence" in 4B weights via mass SFT on small/noisy data **overwrites existing capability** — our measured Options 1/2/3 already showed naive SFT pushed a ~65% (fixed-575) baseline down to 53–65% and KG arms to 53.04%.
- **Why shared parent also helps the optional later MoE:** Domain models branched from **one common ancestor checkpoint** start from the **same neuron permutation basis** (linear mode connectivity preserved far better than models fine-tuned independently from unrelated paths). That is a concrete advantage if FFN-expert MoE-ification is ever attempted later.
- **HARD promotion bar — never fork domains from a worse starting model:**
  - Train candidate `Qwen3.5-4B-Found` on a **cross-domain verified pool** (mix of verified tool-use/schema traces, code-with-test RFT traces, SQL/logic RFT traces, concise security-hygiene traces, all programmatically verified; `k=8` RFT + anti-loop DPO from untouched base, 50/30/20 prompt dropout, LoRA `r=16/32` config, bf16, chunked CE).
  - Evaluate untouched base AND `Found` candidate on a frozen **cross-domain general foundation dev pool** (`avg@4`, paired bootstrap/permutation below) and on `dev_160` security strata + code/math reference suite.
  - **Promote `Found` as parent of all domain models ONLY IF:** (1) `Found` beats untouched base on cross-domain general dev by **`avg@4` Δ ≥ +3.0 pp** with paired bootstrap 95% CI lower bound `> 0` pp (or Wilcoxon signed-rank `p < 0.05`), (2) runaway metrics do not regress (unbudgeted 8k runaway ≤ base and observed reduction target ≥30% vs base), (3) zero domain probe stratum regresses `>1.0 pp`.
  - **Fallback (automatic, config-driven, no silent failure):** if `Found` fails any of those 3 conditions, **every domain model forks directly from untouched `Qwen3.5-4B`** (or `Found` shrunk to pure format/anti-loop hygiene only and re-tested once within budget). This directly satisfies Helium's advice: *A/B initializing from untouched base vs a shared anti-loop/tool-hygiene checkpoint on each domain's `dev_160`* — and generalizes it to a common parent for ALL domains, including Security. For Security itself, run the same fork-point A/B (`Found` vs untouched base) on `dev_160` before launching Security Stage 2 scale-up so Security never pays a regression tax either.
  - **Cost & timing:** `Found` pilot runs on `1×5080` locally ($0 compute, ~4–8h including RFT generation at 4k) **after** Stage 0 and Stage 1b local RFT machinery are proven — or, simpler execution order that avoids duplicating Stage 1b: run **Stage 0 → Stage 1b cross-domain verifier RFT pool → evaluate `Found` gate → branch Security and future domains from winner** (untouched base or `Found`). Thus the shared foundation *is* a clean cross-domain RFT hygiene pool rather than a redundant extra SFT milestone.

---

## 3. Disposition of legacy options & Stage 0 hard preconditions (Helium Q7 + Stage 0 GO checks)

- Option 1 baseline SFT (60.19% legacy 624 / 65.04% fixed-575) retained only as historical confounded reference. Options 2 & 3 **retired**. Epistemic record kept: `kg_alignment_loss` is `1 − cosine` (mean 0.6939 = cosine ~0.306), not BCE; Option 3 rejected on measured task/CE no-gain.
- **Helium Q7 #1 $0 test — untouched zero-shot `Qwen3.5-4B` has NEVER been benchmarked:** Stage 0a measures it on **full 624** (`budget=2048`, 0 unscored) plus unbudgeted 8k `dev_160` track, classifying every failure into `{wrong_answer, empty_loop, tool_format_error, refusal_veto}`. Stage 2 security promotion threshold is therefore **`≥ max(base_624 + 10.0 pp, 72.0%)`**, never a flat 72% that could merely recover base capability.
- **Stage 0 manifest must record (Helium GO action #3):** base model `config.json` architecture dimensions (layers, hidden, intermediate size, `vocab_size`, Gated DeltaNet layer count/linear-attention params), **`tie_word_embeddings`** true/false, exact Q8_0 GGUF byte count + SHA-256 (`artifact_hash`), base model **`LICENSE` file SHA-256** (student output/distillation license provenance), verifier script SHA-256s, and exact decode parameters. 0 unscored items enforced (errors/timeouts count FAIL and are reported, nonzero unscored invalidates run).
- **16GB kernel/VRAM pre-flight (Helium D3 + GO action #2):**
  - `peak_vram ≤ 14.5 GB` and `≥ 400 tok/s` training throughput on a **20-step physical 5080 smoke test at `maxlen=4096`** (`<200 tok/s` or OOM = abort; fix `sm_120` Triton / `causal_conv1d` / Gated DeltaNet kernels first — never silently accept slow eager-fp32 fallback).
  - Chunked linear CE / chunked log_softmax (`chunk_tokens=512`) mandatory for ALL `seq ≥ 2048` and ALL DPO/GRPO runs. **Backward graph non-retention rule (GO action #2):** custom autograd `Function` (or per-chunk `torch.utils.checkpoint`) that **recomputes per-chunk fp32 logits inside backward** and never stores all chunk logit tensors for autograd (8 retained × 0.51 GB ≈ 4 GB + activations would still OOM!). Unit test on CPU with synthetic larger vocab checks gradient equality against unchunked reference AND asserts saved-tensor context holds no full `[seq, vocab]` logits tensor (or holds at most 1 chunk's recomputation scope).
  - DPO `chosen` and `rejected` forward/backward run **sequentially** (one sequence activations in VRAM at a time); offline cached `logp_ref` parity against live step-0 policy `logp_ref` verified `<1e-3` before first optimizer step.

---

## 4. Evaluation statistics, `dev_160` firewall and three decode tracks (D2 & D6 closed)

- **`dev_160`:** Option B **separate held-out pool** (20 items/stratum A–H, 160 total) — legacy 624 untouched for exact promotion comparability. Frozen seed/SHA-256 manifest, read-only during a stage. **Hard firewall:** 0 shared generator `template_id` families with KG taskgen / training generators; 0 AST/identifier-stripped skeleton SHA-256 collisions vs train & 624; **TF-IDF max cosine `<0.75`** vs train & 624 **computed after stripping shared boilerplate / tool-schema header prefixes** (Helium D6 note so boilerplate doesn't cause false positives or mask duplicates).
- **Calibration before freeze:** untouched base per-stratum A–H pass@1 on `dev_160` within **±10 pp** of legacy 624 per stratum and overall mean within **±5 pp**; failing stratum rebuilt or Option A `test_464` fallback frozen.
- **Metrics & valid statistical tests (D2 closed per Helium exact fix):**
  - `avg@4` = mean pass rate over K=4 samples/item at `temp=0.7` (640 rollouts/condition on 160 items). Item scores ∈ `{0, 0.25, 0.5, 0.75, 1.0}` (continuous fractional item means).
  - **Exact McNemar p-value ONLY on binary outcomes** (`temp=0.0` pass/fail per item or predeclared majority-vote binary pass/fail per item).
  - For `avg@4` item-mean deltas use **paired bootstrap (≥10,000 item-level resamples of delta distribution)** or **paired permutation test** (plus optional Wilcoxon signed-rank as sensitivity check). Promotion to full 624 requires: `avg@4` paired bootstrap **95% CI lower bound `> 0` pp** (with minimum effect target ≥+4.0 pp where specified per stage) OR paired permutation `p < 0.05`; McNemar `p < 0.05` applies when using the binary temp=0/majority-vote track. (Unit tests assert McNemar function refuses non-binary `avg@4` inputs — prevents accidental misuse.)
  - Runaway on `dev_160`: **relative reduction ≥50% vs control AND observed ≤6% (`≤9/160`)**; absolute `<2%` (`≤12/624`) claimed **only** on full-624-scale runs.
  - Persistent **selection-comparison ledger: max 12 comparisons per stage** on `dev_160` (winner's-curse cap).
- **Three non-conflated decode tracks:** (1) routine unbudgeted (`reasoning_budget=0`) `dev_160` screen at `max_tokens=8192` reporting `>4k` rate, `>=8k` hit rate, `empty_final` rate, `ngram_loop` rate (`≥4` repeated 8-grams); (2) promotion unbudgeted audit at `max_tokens=16384` (catches 8k–16k displaced loops); (3) user-facing `budget=2048` track side-by-side (`pass@1`, p50, p95) — never mixed into anti-loop gates.
- **System prompt lock rule:** compare 3 git-pinned verbatim strings `{empty/minimal, h4_hel_prim, h5_c5prompt}` on base `dev_160` `avg@4`; pick non-empty only if it beats runner-up by **≥ +3.0 pp** (tie-break lower p95 tokens), else lock minimal/empty prompt. Training applies **50/30/20 prompt dropout** (`50%` canonical minimal, `30%` empty, `20%` paraphrased tool/format instruction).

---

## 5. Staged execution ladder (Security domain first end-to-end, then fork other domain models)

### Stage 0 (`1×5080`, ~4–6h wall, $0 API, $0 Vast) — Helium **GO** once 6 items merge
Zero-shot base audit on 624 + failure taxonomy; `dev_160` build/firewall/calibration; 3-prompt `avg@4` prompt A/B; 20-step chunked-CE bf16 smoke (`≤14.5 GB`, `≥400 tok/s`, `<1e-3` logp parity); record Stage 0 manifest fields (config dims, `tie_word_embeddings`, Q8_0 bytes, LICENSE sha).

### Stage 1a (`1×5080`, 0.5–1h ceiling, $0) — compressed plumbing smoke
`dataset_v4` audited/whole-row filtered ≤4096, eff_batch 16, lr 3e-5 (no lr tuning on ~15 steps), r=16 alpha=32, random shuffle, KG off, 50/30/20 prompt dropout, assistant-only `-100` masking. 1-epoch smoke + Q8_0 merge check. Pass: smooth loss, `≤14.5 GB` peak, 0 broken `</think>`, `dev_160` within `−2.0 pp` of base. Fail >2pp → audit template/masking line-by-line.

### Stage 1b (`1×5080`, ~3–5h local, $0) — Verifier RFT / cross-domain foundation candidate pool
`k=8` rollouts on 250–350 disjoint programmatically verified tasks (security + cross-domain tool-use/structured-report/code/SQL verified tasks tagged by domain so the shared `Found` gate in §2 can also be measured cleanly from the SAME pilot RFT pool — no wasted duplicated run). Keep shortest clean verified pass + 30% replay; train LoRA from untouched base (`lr=2e-5`, eff_batch 16, 2 epochs, maxlen 4096, chunked CE, 50/30/20 prompt dropout). Evaluate both base and candidate on `dev_160` AND cross-domain general foundation dev pool so this single pilot measures BOTH Stage 1b pilot gate and Foundation-Fork gate simultaneously (saves 3–5h duplicate RFT run!).
- **Stage 1b pilot PASS:** `dev_160` `avg@4` Δ ≥ +3.0 pp vs base (or ≥+2.0 pp with p95 −25%), vetos ≤ base, runaway ≤ base.
- **Self-bootstrap kill / teacher trigger:** `<35%` prompts solvable at `k=8` OR `dev_160` `avg@4` Δ `<+1.0 pp` → first expand local verifiers/tool scaffolding; external teacher ONLY under §6 fail-closed ToS rule.

### Stage 1c (`1×5080`, ~1.5–2.5h, $0) — Anti-loop DPO with Helium D5 fix CLOSED
Reuse Stage 1b `k=8` rollouts (zero new rollouts). **Bucket A ≥50%** complete verified-wrong pairs (both closed think + EOS, prefer `|len_r−len_c|/len_c ≤ 0.5`). **Bucket B ≤50%** runaway/loop negatives with **SYMMETRIC prefix masking in DPO ratio (D5 closed):** choose common prefix boundary `t_div = min(first_divergence_token(chosen, rejected), t_loop_onset(rejected), 256)`; inside DPO `avg_logp` sums mask tokens `[0..t_div-1]` on **BOTH `chosen` AND `rejected`** (so easy shared prefix cannot inflate `avg_logp(chosen)` vs loop-only `avg_logp(rejected)`), scoring suffix `[t_div..]` for both, and **excluding cutoff boundary/EOS position on capped unclosed rejected** so model is never penalized for an arbitrary cutoff token. **`rpo_alpha=0.1` NLL anchor uses the FULL unmasked `chosen` sequence** (separate mask `chosen_rpo_mask` vs `chosen_dpo_mask` in returned pair masks — enforced by unit test before Stage 1c runs). Loss: `beta=0.1`, length-normalized `avg_logp` on masked suffix, `rpo_alpha=0.1`, offline chunked `logp_ref` (step-0 parity `<1e-3`), sequential 1-sequence-at-a-time backward, `lr=5e-6`, `eff_batch=16`, `epochs=1`, `maxlen=4096`.
- **Pilot PASS:** on unbudgeted 8k `dev_160`: runaway −50% relative & observed ≤6%, p95 tokens −40%, `avg@4` non-regression (≥ −0.5 pp tolerance), `mean_logp(chosen)` drop ≤0.15 nats/tok, passing-item mean tokens ≥0.6× baseline, vetos non-increasing, Stratum H drop <2 items. Promotion audit also checks unbudgeted 16k track; McNemar/bootstrap applied per D2 rules.
- **Hard kill:** `avg@4` drop `>2.0 pp` or passing mean tokens `<0.6×` base → discard adapter. Stage 1 cumulative gate to full-624 confirmation: `dev_160` `avg@4` cumulative Δ ≥ +4.0 pp over base with bootstrap CI > 0 (and full-624 promotion runs verify absolute runaway `<2%` on 624 to claim legacy target).

### Stage 2 — Domain scale-up (per domain; Security first)
- Per domain: 1.5k–5k verified domain tasks (5k–15k concise verified trajectories), 20–30% general/tool/report replay (keeps domain model self-sufficient on composite in-turn subtasks), KG balanced sampling weights, 50/30/20 prompt dropout, `seq=4k–8k` (8k requires physical chunked-CE smoke at 8k `≤14.5 GB` on 5080 OR `4×5090` DDP rental).
- Train each domain model from its chosen fork parent (`Found` or base, selected by §2 gate / fork A/B) and export **standalone full model dir + Q8_0 GGUF + unmerged bf16 LoRA adapter** per domain.
- Hardware order (Helium Q6): **$0 Vast before local Stage 1c passes.** Stage 2 local 1×5080 at ≤4k (~6–10h est, $0; note real DeltaNet+checkpointed tok/s measured by Stage 0 smoke may differ from 1.5k–2.5k tok/s estimate) or rented **`4×5090` plain PyTorch DDP** (no FSDP — weights replicate per 32GB card) for 8k (**~2–4h, estimate $4–$11**). **Never rent 8×5090 for Stage 2 LoRA SFT.**
- Gate (Security on full 624): **`≥ max(base_624 + 10 pp, 72%)`**, veto `<2%`, **unbudgeted 16k runaway `<2%` (`≤12/624`)**, general reference drop ≤1.5 pp. Non-security domain gates defined on their frozen domain confirmation batteries (N≥400–600, frozen pre-training by item 7) before Domain 2+ training starts.

### Stage 3 — RLVR / GRPO (rented `8×5090` ONLY for this stage)
- Prompts `0.1 < p < 0.8`, `G=8`, bf16 LoRA, **locked reward** (all coefficients in config JSON):
  - unclosed think OR empty final OR ngram_loop (`≥4` repeated 8-grams) → **`R = -1.0`**;
  - complete & `verifier_pass == 0` → **`R = max(-0.20, 0.05*format_ok - 0.15*max(0, (tok-4096)/4096))`**;
  - complete & `verifier_pass == 1` → **`R = max(0.85, 1.0 + 0.05*format_ok - 0.15*max(0, (tok-2048)/6144))`**.
  - All **6 boundary orderings** unit-tested; `<tool_response>`/prompt logit-perturbation zero-loss test; `kl_per_token` early stop at **`>0.10`**.
- Topology on rented `8×5090`: **4 GPUs = 4 independent vLLM rollout servers + 4 GPUs = plain DDP policy trainer** (GRPO rollout-bound ~75–85% wall generation; no FSDP). Chunked CE in policy update too. Docker pinned `@sha256:` digest with cu128+, verified `(12,0)` and `torch.version.cuda >= 12.8`. **Destroy** (never just stop — `--disk` bills continuously) instances after pulling verified artifacts and confirm via `vastai show instances`. Est `4–12h ≈ $16–$79` on-demand at live $3.95–$6.62/hr (`estimate`, not measured).
- Gate: unseen held-out verifier pool **≥ +5.0 pp** over that domain's Stage 2 checkpoint, unbudgeted runaway `<2%` on full confirmation pool, KL `<0.10` stable, hack ratio `<1%`.

---

## 6. External teacher — direct `moonshotai/kimi-k3.2-flash` and fail-closed ToS gate

> **OWNER AUTHORIZATION GRANTED (2026-12-27, verbatim):** *"go ahead and use kimi k3.2 flash for teaching --ack-tos risk sign-off"*. Owner gave explicit informed `--ack-tos` risk sign-off for using Kimi K3.2 Flash as teacher. Policy is therefore ACTIVE for teacher runs when needed: `config/kimi_teacher.json` sets `owner_ack_tos_risk_signoff: true` (with this verbatim quote + date recorded and stamped into every run manifest) while keeping `tos_sft_allowed_verified: false` honest (Moonshot did not issue a written ToS clearance; the owner accepted the §3.2(5) risk explicitly). The `--execute` gate allows runs on `tos_sft_allowed_verified OR owner_ack_tos_risk_signoff OR --ack-tos CLI`. All pilot/budget/verifier guardrails below still apply in full.

- **Direct model verified live:** OpenRouter `moonshotai/kimi-k3.2-flash` (NO `@preset` wrapper) — response model matches, clean 123 prompt tokens (no 2.1k preset prefix), separate `reasoning` field and clean `content` JSON; official pricing `$0.30/M` input, `$1.20/M` output, `$0.006/M` cache-read input (50× cheaper cache), 1M context. Receipt `Nexusmill/junk/kimi_direct_probe.json` (cost `$0.0000897`).
- **ToS receipt (verbatim-checked, NOT cleanly cleared without qualification):** OpenRouter ToS §6.1 defers output ownership to Model Terms ("Your ownership rights in the Output are set forth in the Model Terms for each Model you use"). Upstream Kimi OpenPlatform ToS §4 says Moonshot claims no ownership of content (input/output), **but §3.2(5)** restricts using the Services *"For developing, serving, or creating applications, products, Services, or models that have potential competitive possibilities with the Services without authorization."* Text saved `Nexusmill/junk/kimi_tos.txt` / `openrouter_tos.txt`.
- **Fail-closed rule:** `kimi-teacher-distill` defaults `tos_sft_allowed_verified=false` and **refuses `--execute`** unless Moonshot written authorization/enterprise agreement is recorded OR owner passes explicit informed `--ack-tos` risk-acknowledgment (logged with timestamp and manifest hash). Never silently switch to another teacher model without owner approval.
- **Zero-ToS $0 default:** self-bootstrap RFT from **our own Qwen3.5-4B student** rollouts involves no Moonshot API output at all (Qwen model license SHA recorded in Stage 0 manifest) — teacher gates never block Stages 0–1 unless local self-bootstrap genuinely fails `<35%` solvability AND the `<+1pp` check.
- **Pilot & trace gates (once owner clears ToS or explicitly signs `--ack-tos`):** `max_tokens=8192`, `max_retries=1`; **20-trace pilot first (`$3` cap)**; scale-up (max `$25` batch cap inside signed $500 program contract) only if 0 echo/meta-policy leaks, verifier pass ≥40% on hard tasks, mean completion tokens ≤6,000 and billed `usage.cost` ≤1.25× G19 preview. Realistic full-5k hard-tail estimate ~`$48–$55` (at 8k avg output tokens), NOT our earlier $20 estimate. Post-filter: think ≤2,500 tokens, non-code think/final ratio ≤8, `<3` repeated 8-grams, no non-Qwen tool schemas or meta-policy leaks, Qwen tokenizer round-trip check, `<tool_response>` `-100` mask, programmatic verifier pass mandatory. Convert verified concise reasoning into Qwen native `<think>
…
</think>
` + final answer blocks; pair with 50/30/20 prompt dropout at training.

---

## 7. Optional later "giant MoE" — Helium-corrected feasibility (explicitly deferred, never gates domain models)

Owner: *"maybe later on we will combine them all into a giant moe"* — also prior owner stance of being reluctant to explode model size. Using Helium's exact parameter/Q8_0 math (`1 Q8_0 byte/param = 1.0625`, `E=0.636B` tied embedding for `vocab=248,320 × d=2560`, `M≈4.2B` params ≈ `4.46 GB` Q8_0, `f_FFN ≈ 60–70%` of non-embedding params for hybrid Gated DeltaNet):

| Topology (N=4 domains, shared embeddings+attention trunk, domain FFN banks) | Total params | Total Q8_0 weights | Top-1 active | Top-2 active (corrected) |
|---|---|---|---|---|
| Tied embeddings, `f_FFN=60%` | **10.61B (2.53× base)** | **11.27 GB** | 4.20B (`4.46 GB`) | **6.34B (1.51× / 6.73 GB)** |
| Tied embeddings, `f_FFN=70%` | **11.68B (2.78× base)** | **12.41 GB** | 4.20B (`4.46 GB`) | **6.69B (1.59× / 7.11 GB)** |

- **Decode speed cost:** top-2 active (`~6.5–7.1 GB` read/token vs `4.46 GB`) drops theoretical memory-bandwidth decode ceiling on the ~960 GB/s RTX 5080 from **~215 tok/s → ~130–143 tok/s (~35–40% slower)** before MoE routing/gather overhead.
- **16GB residency verdict (Helium):** borderline/fragile at `batch=1, ≤8k` (11.3–12.6 GB weights leave only ~1.6–3.2 GB for DeltaNet state + KV cache + 248k-vocab scratch under ~14.2–15.0 GB usable VRAM); **NO for `--parallel 4` or 16k–32k traces**, and adding an always-active shared expert (+2.1–2.6 GB) blows 16 GB immediately.
- **Architecture caveat Helium caught (important):** training all 7 linear projections per domain separately makes domain attention/Gated DeltaNet weights diverge from each other. Grafting their FFN banks onto ONE shared trunk breaks hidden-state alignment and averaging DeltaNet `A_log`/`dt_bias`/`conv1d` destabilizes recurrent dynamics. Our **Foundation-Fork architecture mitigates this directly** (all domains start from one common merged trunk and branch with small domain deltas), and a serious MoE would ALSO require **freezing the shared trunk during domain branches** (or training domain FFN-dominant branches only) plus a post-assembly recovery fine-tune — verified at MoE R&D proposal time, never assumed.
- **Better MoE shape if pursued:** fine-grained sub-experts (split domain FFNs into smaller expert slices and route `top-2` of 8–16 small experts) rather than `top-2` of 4 full-width FFNs (which tends to collapse to one broad expert or degenerate into a 12GB wrapper around 4 standalone models — strictly worse than 4 clean 4.5GB GGUFs). And check pinned `llama.cpp` commit explicitly supports **hybrid Gated DeltaNet + MoE** GGUF (`qwen35moe`-class tensor names/metadata), not merely `qwen3moe` — support status is currently **unverified (`unknown`)** and must be checked in source before any MoE plan.
- **Gate:** MoE R&D proposal may only be written after ≥3 standalone domain models pass their domain gates; requires explicit owner size budget (GB total, GB active, target tok/s and parallel slots on 5080). Standalone domain models are delivered first and never depend on this.

---

## 8. Work items, fleet build status and first-72-hour checklist

**Seven registered full work items** (all specs + `pbi.md` DoD verified with `fleet brief`; built in **isolated git worktrees** `C:/Users/User/source/repos/sec-training-worktrees/...` branched from Phase 0 HEAD, never touching Phase 0/YubiKey checkout):
1. `sec-training/dev160-eval-harness` — Wave 1 fleet running (worktree `wt-dev160`). At integration/merge review enforce updated spec additions (D2 paired bootstrap/permutation on `avg@4` with binary-only McNemar guard + TF-IDF boilerplate-strip) — if Wave 1 builder shipped before spec delta, apply D2 as a small gate-checked commit on the branch **before** merging to `main`.
2. `sec-training/kg-graphrag-and-taskgen` — Wave 1 fleet running (worktree `wt-kg-rag`).
3. `sec-training/verifier-rft-dpo-pipeline` — Wave 2 queued; brief updated with D5 symmetric suffix masks (`chosen_dpo_mask` / `rejected_dpo_mask` / `chosen_rpo_mask`).
4. `sec-training/sft-repair-exp1` — Wave 2 queued; brief updated with chunked-CE non-retaining backward recompute unit test, dual adapter+GGUF save, `init_checkpoint` fork config and `produce_domain_artifacts`.
5. `sec-training/kimi-teacher-distill` — Wave 2 queued; direct `moonshotai/kimi-k3.2-flash`, `tos_sft_allowed_verified=false` default.
6. `sec-training/rlvr-grpo-stage` — Wave 2 queued; locked reward + 6 boundary tests + KL stop.
7. `sec-training/domain-battery-suites` — NEW registered & brief-composed (worktree `wt-domain-batteries`), **deferred fleet run** until Security domain ladder is validated and before Domains 2–4 training: per-domain dev ≥160 / confirmation ≥400–600 frozen batteries + composite multi-domain tasks crossing ≥2 verifiers + single-model-per-turn router validator.

**First-72-hour local plan once Phase 0 PR #5 merges and Wave-1/2 items pass G39 merges (`1×5080`, $0 API, $0 Vast):**
- Hours 0–16: Stage 0 base `config.json`/`tie_word_embeddings`/Q8_0 SHA/`LICENSE` SHA manifest; 20-step chunked-CE physical smoke (`≤14.5 GB`, `≥400 tok/s`); untouched base full-624 audit (`budget=2048`, 0 unscored) + failure taxonomy.
- Hours 16–40: freeze & calibrate Option B `dev_160`; 3-prompt `avg@4` A/B lock; verify `lookup_cwe_graph`; compressed Stage 1a smoke (≤1h, Q8_0 merge check).
- Hours 40–72: Stage 1b `k=8` cross-domain+security verified RFT pool (evaluates BOTH Stage 1b pilot and §2 Foundation-Fork candidate gate on the same run) → choose fork parent by gate → Stage 1c DPO pilot with D5 masks (unit-tested before run) → `dev_160` dual-track evaluation within the ≤12-comparison budget. Only on passing gates run full-624 confirmation and return to owner with exact measured numbers for Stage 2 spend decisions.
