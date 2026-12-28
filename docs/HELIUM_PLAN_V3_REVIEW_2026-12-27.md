# Helium review — Frontier Security Agent Plan v3 (reformulated)

- Model `google/gemini-helium` (direct, no review-preset wrapper) | service_tier `None` | finish_reason `stop` | elapsed `74.8s`
- Billed API cost: `$0.07505775` | usage `{"prompt_tokens": 11232, "completion_tokens": 17769, "total_tokens": 29001, "cost": 0.07505775, "is_byok": false, "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0, "audio_tokens": 0, "video_tokens": 0}, "cost_details": {"upstream_inference_cost": 0.07505775, "upstream_inference_prompt_cost": 0.008424, "upstream_inference_completions_cost": 0.06663375}, "completion_tokens_detai`
- Reviewed plan: `sec-training/docs/FRONTIER_SECURITY_PLAN_V3_2026-12-27.md`

---

Plan v3 correctly pivots away from failed KG losses toward verifier-driven post-training, Graph-RAG retrieval, pure bf16/Q8_0 hygiene, and cost-capped compute. Good strategic recovery—especially flagging the `1 - cosine` vs BCE correction and the `budget=2048` runaway-masking confound.

However, executing v3 **as written** will hit statistical blind spots, winner's-curse prompt selection, guaranteed 16 GB VRAM OOMs in naive DPO, length/EOS reward hacking, and an unnecessary teacher-wrapper confound. Below is the adversarial review, exact fixes, answers to Questions 1–7, an amended Stage 0–4 table, and a $0 local 72-hour checklist.

---

## (1) Verdict

**APPROVE WITH REQUIRED CHANGES**

Top 3 reasons it cannot launch unmodified:
1. **Unpowered statistical gates & cherry-picked prompt default:** Single-seed `temp=0.7` runs on `dev_160` have a paired noise floor of ~±3.5 pp, making your ±2–3 pp gates noise triggers, and `h4_hel_prim` *dropped* the retained baseline by **−4/32 (−12.5 pp)** while only shining on retired Arm B.
2. **16 GB VRAM / kernel / topology mis-specs:** At `vocab_size=248,320`, `seq_len=4096` fp32 logits take **4.07 GB** per forward pass; naive DPO (`chosen`+`rejected`) OOMs a 16 GB RTX 5080 unless chunked log-softmax is mandatory *starting at ≤4k*. Conversely, proposing FSDP/DeepSpeed for a 4B bf16 LoRA (~8.5 GB weights) on 4×/8×32 GB 5090s wastes PCIe bandwidth vs plain DDP.
3. **High-risk causal confounds in data & teacher:** `@preset/harness-kimi-k3-2-flash` injects an opaque **2.1k-token system prompt**; truncated unclosed DPO `rejected` traces teach an EOS/length shortcut; and 16-token shingle Jaccard cannot catch parameterized template leakage from `kg-graphrag-and-taskgen` into Option B `dev_160`.

---

## (2) Critical Defects & Confounds to Fix Before GPU Execution

1. **System-prompt cherry-picking from n=32 data (Section 4).**
   - *Evidence:* On `c2_t07_think2k_10k` (no sys prompt) vs `h4_hel_prim_2k10k` vs `h5_my_c5prompt_2k10k`:
     - Retained **baseline**: no-sys **27/32** → `h4` **23/32 (−4)** → `h5` **28/32 (+1)**.
     - **arm_a**: no-sys 23/32 → `h4` 24/32 (+1) → `h5` 27/32 (+4).
     - **arm_b (retired)**: no-sys 24/32 → `h4` 28/32 (+4); `h5` cell missing.
   - Adopting `h4` because it scored 28/32 on retired Arm B risks silently forfeiting ~4–5 items on untouched Qwen3.5-4B.
   - *Fix:* Run **zero-shot Qwen3.5-4B** on `dev_160` comparing exactly 3 arms: `{empty/default, h4_hel_prim, h5_c5prompt}` (all pinned verbatim in git). Pick the winner by `dev_160` `mean_pass@1` (K=2+ repeats), breaking ties toward lower p95 tokens.
   - *Numeric gate:* Winner must beat runner-up by ≥ +3.0 pp on `dev_160` (at K≥2) or default to **minimal/empty system prompt** (better generalization, fewer tokens, zero prompt-dependency risk).

2. **Underpowered `dev_160` single-seed gates & `<2%` runaway fallacy (Sections 5–6).**
   - *Math:* On `N=160` (`p≈0.65`), marginal SE is `3.77 pp`. With ~20% discordant pairs (`~32` pairs), paired SE is `3.54 pp`. A `10 wins vs 5 losses` (+3.1 pp) exact McNemar test gives **`p = 0.302`**. Reaching `p < 0.05` on 30 discordant pairs requires **21 vs 9 (+7.5 pp)**. Likewise, `<2%` runaway on `N=160` is 3 items (95% binomial CI **`0.4%–5.4%`**)—you cannot certify `<2%` on 160 items.
   - *Fix:* (a) Evaluate `dev_160` with **`K=4` samples/item (`avg@4`, 640 rollouts)** at `temp=0.7` (or `temp=0.0` deterministic + `K=2` at `0.7`) to cut sampling variance by 4×. (b) Replace hard `<2%` runaway gates on `dev_160` with **relative reduction ≥50% vs control** AND upper-bound sanity (`≤6%` observed = ≤9/160); enforce absolute `<2%` (`≤12/624`) **only** on full 624. (c) Cap `dev_160` selection sweeps—every checkpoint/ablation reused on `dev_160` adds ~+0.2–0.4 pp winner's-curse bias (3–6 pp over 15+ checks).
   - *Numeric gate:* Promotion from `dev_160` to full 624 requires paired exact McNemar **`p < 0.05`** (or `avg@4` Δ ≥ +4.0 pp paired bootstrap 95% CI lower bound > 0 pp) against current champion.

3. **Guaranteed OOM / silent fp32 blowup on 16 GB RTX 5080 (Sections 1, 6).**
   - *Math:* Qwen3.5-4B bf16 weights ≈ 8.0–8.5 GB + optimizer/LoRA (~0.5 GB) + CUDA/cuDNN context (~1.2 GB) + checkpointed activations (~1.5 GB) ≈ **11.5–12 GB baseline**, leaving only **~4 GB** headroom. At `vocab_size=248,320`, unchunked `seq_len=4096` fp32 logits = **`4.07 GB` (`1.89 GiB` bf16)**—and DPO evaluates `chosen` + `rejected` simultaneously if unchunked (**8.14 GB** logits → instant OOM).
   - *Fix:* Require **chunked linear cross-entropy / chunked `log_softmax`** (`chunk_tokens=512`, ≈ **0.51 GB** fp32 peak per chunk) for **ALL** runs `seq_len ≥ 2048` and ALL DPO/GRPO runs. For DPO, compute `chosen` and `rejected` forward/backward via **exact gradient-accumulation splitting** (compute scalar `dpo_loss` and `dpo_loss.backward()` via cached logp grads so only 1 sequence's activations live in VRAM at a time). Benchmark on RTX 5080 Blackwell (`sm_120`) for Qwen3.5's Gated DeltaNet / `causal_conv1d` Triton kernels to rule out silent eager-fp32 fallback.
   - *Numeric gate:* 20-step synthetic smoke test at `maxlen=4096` must pass with **`peak_vram ≤ 14.5 GB`**, **zero OOM**, **`≥ 400 tok/s` training throughput** (SFT), and chunked-vs-reference `max|logp_diff| < 1e-3` in unit tests before any multi-hour run starts.

4. **Opaque 2.1k-token teacher wrapper (`@preset/harness-kimi-k3-2-flash`) & reasoning-token cost risk (Section 7).**
   - *Defect:* Using an OpenRouter harness preset prepends ~2,143 hidden system tokens (likely agentic policy, tool wrappers, or refusal/meta-policy framing) that contaminate trace style and hide the actual prompt contract. Also, on **`pass@8==0` hard tasks**, reasoning models frequently output 6k–16k tokens (not 2.5k): at 8k avg completion tokens, 5k traces cost **`$52.50`**, and at 32k runaway **`$196.50`**.
   - *Fix:* Switch to the direct model id **`moonshotai/kimi-k3.2-flash`** (no `@preset/` wrapper) with your own minimal, explicit Qwen-aligned system prompt. (Verify Moonshot/OpenRouter ToS permits synthetic SFT trace generation once and record receipt.) Hard-cap **`max_tokens=8192`** and `max_retries=1` per call. Log `usage.completion_tokens_details.reasoning_tokens` and raw `reasoning` vs `content` fields on a 20-trace dry pilot before scaling.
   - *Numeric gate:* 20-trace pilot must show `0` preset-echo artifacts, `verifier_pass_rate ≥ 40%` on non-trivial hard tasks, mean `completion_tokens ≤ 6,000`, and billed `usage.cost` within **1.25×** of G19 preview.

5. **DPO truncated-negative EOS/length shortcut & likelihood displacement (Section 6 Stage 1c).**
   - *Defect:* Mixing *truncated-at-4096 unclosed* runaway negatives with *concise-wrong* negatives creates a trivial classifier (`no EOS at 4096` vs `has EOS <2k`). Worse, standard summed-logp DPO weights a 4k-token rejected trace **4–8× heavier** than a 500-token chosen trace, collapsing reasoning length on hard tasks (confident short wrong answers).
   - *Fix:* (a) Cap **≥50% of pairs as length-matched or concise-wrong verified failures** (same prompt, both closed `</think>` with EOS, `|len(rej)-len(chos)| / len(chos) ≤ 0.5` where available). (b) For runaway/loop pairs (`≤50%` of pairs), **never slice mid-word at a hard token cap and pretend it's a normal completion**: either use **natural loop spans** masked with a **prefix-ignore mask** (loss = 0 on shared `<think>` setup / first 256 tokens; loss active on loop-onset n-gram region +EOS-missing tail) OR **length-normalized DPO / SimPO** plus mandatory **RPO NLL anchor `α = 0.1 × SFT_loss(chosen)`**. (c) Verify offline precomputed `logp_ref` matches live step-0 `logp_policy` before updating weights.
   - *Numeric gate:* `max |logp_ref_offline - logp_ref_step0| < 1e-3`; after DPO epoch 1, mean `logp(chosen)` drop **≤ 0.15 nats/token** (prevents chosen collapse), and unbudgeted `dev_160` mean tokens on *passing* items must stay **≥ 0.6×** baseline (no lobotomized shallow guessing).

6. **Parameterized template leakage into Option B `dev_160` (Sections 5, 9).**
   - *Defect:* Normalized 16-token shingle Jaccard catches verbatim copy-paste, **not** two tasks stamped from the same generator template with renamed CWE IDs/variable names. Section 9 also develops `dev160-eval-harness` alongside `kg-graphrag-and-taskgen`.
   - *Fix:* Hard **template-family firewall**: zero KG-taskgen templates or synthetic generator scripts may touch `dev_160`. Add (a) AST/identifier-stripped skeleton SHA-256 dedup, (b) character/word TF-IDF nearest-neighbor check (`max_cosine < 0.75` vs all train & 624 prompts), and (c) calibration check of **untouched Qwen3.5-4B per stratum A–H** against legacy 624.
   - *Numeric gate:* Zero skeleton hash collisions, `max TF-IDF cosine < 0.75`, and zero-shot base accuracy per stratum on `dev_160` within **±10 pp** of legacy 624 (otherwise flag stratum as miscalibrated before freezing `dev_160`).

7. **Missing exact GRPO reward formula & anti-hacking unit tests (Section 6 Stage 3).**
   - *Defect:* Qualitative ordering ("wrong concise < right longer") without coefficients invites reward hacking (e.g., farming format reward when answer fails, or emitting empty `</think>\n` to dodge length penalty).
   - *Fix:* Lock exact reward:
     - If `unclosed_think` OR `empty_final` OR `ngram_loop`: **`R = -1.0`** (hard floor; never beats anything complete).
     - Else if `verifier_pass == 0`: **`R = 0.0 + 0.05 * format_ok`** (concise wrong gets 0.05; long wrong gets `0.05 - 0.15 * max(0, (tok-4096)/4096)` clipped at `-0.20`).
     - Else (`verifier_pass == 1`): **`R = 1.0 + 0.05 * format_ok - 0.15 * max(0, (tok-2048)/6144)`**, clipped so passing always has **`R ≥ 0.85`** (longest correct `0.85` strictly beats shortest wrong `0.05`, and shortest correct `1.05` beats looping correct `0.85`).
   - *Numeric gate:* Unit test suite asserts **all 6 boundary orderings** + zero gradient on `<tool_response>` and prompt tokens + KL divergence cap `kl_per_token ≤ 0.10` (early stop if exceeded).

8. **Over-engineered Vast.ai distributed strategy & spot/disk billing traps (Section 8).**
   - *Defect:* Plan mentions FSDP/DeepSpeed sharding for 4B LoRA on 4×32 GB 5090s (zero NVLink on RTX 5090 → wasted PCIe all-gather overhead). Also, Vast.ai **bills `--disk 150` GB continuously even when stopped**, and unpinned `unsloth/unsloth` tags can drift off cu128.
   - *Fix:* Use **plain PyTorch DDP** (replicate 8.5 GB bf16 weights per GPU; ~23 GB free on 32 GB 5090) for SFT/DPO, and **4× independent vLLM servers + 4× DDP policy trainer** for 8×5090 GRPO. Pin Docker image by exact `@sha256:...` digest, require `torch.version.cuda >= 12.8`, `get_device_capability() == (12, 0)`, and explicitly `destroy` (never `stop`) idle instances.

---

## (3) Explicit Answers to Section 10 Questions (1–7)

### Q1. Option B (`dev_160` separate disjoint pool) vs Option A (split 624 into `dev_160` + `test_464`)?
**Recommend: Option B — *conditional on hard calibration + template firewall*.**  
Splitting 624 destroys exact comparability with Option 1 (60.19%) and shrinks the final test set to 464 (SE widens from 1.96 pp to 2.25 pp, losing power to verify `<2%` runaway where `n=464` gives 95% CI `0.9%–3.7%` for 9 items). Option B is statistically stronger **if and only if**:
1. Zero shared generator templates/sources between `dev_160` and Stage 1b/2/3 training pools (enforced by Defect #6 firewall: skeleton hash + TF-IDF cosine `< 0.75`).
2. **Untouched Qwen3.5-4B** runs on both `dev_160` and 624 in Stage 0a, and every stratum A–H matches within **±10 pp** (exact overall mean within ±5 pp).
3. If any stratum fails calibration by >10 pp, **freeze Option A's `test_464` fallback** or rebuild that stratum—do not tune against an uncalibrated ruler.
4. Keep `dev_160` **strictly read-only**: `avg@4` evaluation, max **12 selection comparisons per stage** to prevent Goodharting.

### Q2. Unbudgeted audit decode (`max_tokens=16384`) vs `budget=2048` serving decode?
**Recommend: YES—dual-track is mandatory, *with tiered cap 8192 for routine `dev_160` screens and 16384 only for promotion audits*.**  
Running `budget=2048` hides looping mechanically. However, `16384` unbudgeted on `dev_160` is **too expensive for routine sweeps**: if 15% of 160 items (24 items) loop to 16k, that's **393k tokens** (~65 min single-stream at 100 tok/s, ~15–20 min at `--parallel 4`).
- **Routine `dev_160` anti-loop screen:** unbudgeted (`reasoning_budget=0/off`), **`max_tokens=8192`**; report `>4k rate`, `>=8k hit rate`, `empty_final rate`, `ngram_loop rate` (≥4 repeated 8-grams).
- **Promotion audit (only before full 624):** unbudgeted, **`max_tokens=16384`**, checking specifically that `>=8k` loops did *not* merely slide into `8k–16k`!
- **User-facing track:** `reasoning_budget=2048` reported side-by-side (`pass@1`, `p50`, `p95`). Never conflate the two in one gate.

### Q3. Keep Stage 1a (148-row repaired SFT, ~28 steps) or skip straight to RFT?
**Recommend: Compress Stage 1a to a 20–30 min *hygiene/pipeline smoke test* (NOT a 2.5h benchmarked milestone), then go straight to RFT.**  
Math check: 148 rows at `eff_batch=16` = **9 steps/epoch** (and after whole-row `maxlen=4096` filtering, probably **90–110 rows → 5–7 steps/epoch, 15–21 total steps**!). That is far too little gradient exposure to test capability, and **if it takes 2.5 hours, your trainer or eval loop is broken** (444 sequences × 2s = **~15 min**).
- **Keep as a strict plumbing smoke test** (1 epoch + 3-epoch sanity, `lr=3e-5`, verify `-100` masking, chunked CE VRAM ≤14.5 GB, `≥400 tok/s`, loss monotonically drops, adapter merges cleanly to Q8_0 GGUF, 0 broken `</think>` tags).
- **Do NOT** invest hours tuning `lr=1e-5` on 15 steps—skip capability SFT tuning until Stage 2 (1.5k–5k tasks). Proceed to **Stage 1b RFT (`k=8` from untouched base, or Stage 1a adapter *only* if it beats base format hygiene without regressing `dev_160`)**.

### Q4. Cross-family Kimi K3.2 → Qwen3.5-4B teacher traces: pitfalls, `<think>` format, and prompt independence?
**Recommend: Bypass `@preset/`, enforce canonical Qwen `<think>...</think>` blocks synthesized cleanly *only* from concise reasoning, and run *prompt-dropout* during training.**
1. **Specific post-filter rejections:**
   - Reject traces with hidden-preset leaks/meta-policy phrasing ("As an AI harness", "per system instructions", tool names not in Qwen's registry).
   - Reject verbose/circular Kimi thinking: **`len(think) > 2500 tokens`**, **`len(think) / len(final) > 8`** (on non-code tasks), or **≥3 repeated 8-grams**.
   - Reject mismatched tool JSON/XML schemas; verify exact Qwen tokenizer round-trip (`decode(encode(x)) == x`, `<tool_call>`/`<tool_response>` tokens parse cleanly and `<tool_response>` is strictly `-100` masked).
   - Reject **any** trace that fails the programmatic verifier (no exceptions).
2. **`<think>` format:** Do **not** mix bare CoT and `<think>` randomly without signaling. Convert Kimi's *verified, distilled* reasoning summary into Qwen's native **`<think>\n...\n</think>\n`** format so it matches serving behavior (budgeted `2048` thinking) and avoids mode-collapse between thinking/non-thinking templates. Check if Kimi's raw API returns `reasoning` separately from `content`; test both raw `reasoning` (if concise) and condensed summaries on a 20-trace pilot.
3. **Prevent system-prompt dependency (crucial!):** Apply **stochastic system-prompt dropout** during SFT/RFT: **50% minimal/canonical prompt, 30% empty system prompt, 20% randomized benign paraphrases** of the tool/format instruction. Never tie formatting strictly to one verbose system string.

### Q5. DPO negative construction & `maxlen=4096` for unclosed/looping `rejected` vs concise-wrong?
**Recommend: Balanced dual-bucket pairs + loss-masked loop onset + length-control (RPO/SimPO), *never* naive truncated-sequence DPO.**
- **Pair composition (exact target):**
  - **≥50% Bucket A — Complete verified-wrong (`chosen` & `rejected` both have closed `</think>` + EOS):** prefer length-matched (`|len_r - len_c| / len_c ≤ 0.5`). Teaches *correctness* without rewarding brevity.
  - **≤50% Bucket B — On-policy runaway/loop (`rejected` lacks clean final or loops ≥4 repeated 8-grams):** take **full natural prefix up to 4096**, compute the **exact token index `t_loop`** where repetition/meta-loop begins (or `min(t_div, 256)` where `chosen` and `rejected` diverge), and set **`label = -100` on shared/valid prefix tokens `[0..t_loop-1]`**, applying negative DPO gradient **only** to the offending loop/runaway tokens `[t_loop..4096]`! (If `rejected` is truncated at 4096, mask the EOS slot—never teach the model that an arbitrary cutoff token is the wrong token; teach it the *loop continuation* is bad.)
- **Loss config:** `beta=0.1`, **length-normalized per-sequence average logp (`avg_logp`)** or **SimPO ablation**, **plus `rpo_alpha=0.1` NLL anchor on `chosen`**. Log `mean_logp_chosen` drift (`≤ 0.15 nats/tok` drop) and `Bucket A` vs `Bucket B` win accuracy separately.

### Q6. Rent 8×5090 for Stage 2, or keep Stage 2 local/4×5090 and reserve 8×5090 for Stage 3 GRPO?
**Recommend: Keep Stage 2 SFT+DPO on `4×5090` (or local `1×5080` at `≤4k`), and reserve `8×5090` strictly for Stage 3 GRPO.**  
Why:
- **Stage 2 (4B LoRA bf16, 1.5k–5k tasks = ~5k–15k trajectories, mean ~2.5k tokens ≈ 25M tokens/epoch):**
  - On **local 1×5080** (at ~1.5k–2.5k tok/s with chunked CE + `seq≤4k`), 1 epoch ≈ **3–4.5 hours**, 2 epochs ≈ **6–9 hours** ($0!). Only **8k–16k long-context** SFT exceeds 16 GB comfortably.
  - On **`4×5090` on-demand DDP** ($1.87–$2.67/hr, 4×32 GB, **no NVLink needed for 80 MB LoRA grads**), 2 epochs at 8k context takes **~1.5–3 hours ≈ $3–$8**!
  - Renting `8×5090` ($3.95–$6.62/hr) for Stage 2 LoRA SFT buys mostly idle time and setup overhead for **2–4× the price of 4×5090** (or $0 local).
- **Stage 3 (GRPO, `G=8`, 1k–5k prompts × 4k–16k seq):** RLVR is **rollout-bound** (~75–85% of wall time is generation). `8×5090` lets you pin **4 GPUs as independent vLLM rollout servers + 4 GPUs as DDP policy trainer**, saturating compute cleanly (~4–12h ≈ **$16–$79** on-demand, or spot `min_bid` with per-step checkpointing).
- **Budget rule:** Spend **$0** on Vast until Stage 1c passes on local 1×5080; then rent **`4×5090` first** for Stage 2 only if 8k context is needed, and **`8×5090` only for Stage 3**.

### Q7. Highest-risk assumption still over-fitted to legacy 624 / 32-item subset to test first for $0?
**Highest-risk assumption: That *untouched zero-shot Qwen3.5-4B* (with clean prompt & `budget=2048` / unbudgeted decode) is weaker than Option 1's 60.19% AND that its primary failure mode on 624 is looping rather than capability/tool-call deficits.**  
We have **never measured zero-shot Qwen3.5-4B** on either the 32-item sweep or full 624! Every comparison in v3 assumes Option 1 (`60.19%` / `65.04%` fixed-575) is a floor and that anti-loop DPO recovers large gains. If untouched Qwen3.5-4B already scores **68–73%** zero-shot (meaning old Opt 1 *damaged* it by 8–12 pp, just like Opt 2/3 damaged it to 53%!), then **your Stage 2 gate (`≥72%`) is accidentally just recovering base capability**, and your true bottleneck is **tool-use / `lookup_cwe_graph` / hard multi-step reasoning (RFT+GRPO)**, *not* SFT formatting or runaway loops!
- **Exact $0 test (run FIRST, Day 1):** Benchmark untouched `Qwen3.5-4B` Q8_0 GGUF on **624** (at `budget=2048` AND check unbudgeted runaway rate on stratified `dev_160`) with pinned SHA-256 and 0 unscored. Record **exact failure taxonomy** (`wrong_answer` vs `empty_loop` vs `tool_format_error` vs `refusal_veto`) before designing a single Stage 1b/1c dataset.

---

## (4) Amended Stage 0–4 Execution Table

| Stage | Key Commands / Config Changes | HW & Est. Duration | Est. Cost | Numeric Pass Gate | Kill / Escalation Rule |
|---|---|---|---|---|---|
| **0 — Zero-shot anchor + GPU smoke** | Untouched `Qwen3.5-4B` bf16→Q8_0 (pinned SHA-256); full `624` (`budget=2048`, 0 unscored); `dev_160` calibrated (3-prompt A/B: empty/`h4`/`h5`, `avg@4` + unbudgeted 8k audit); 20-step bf16 `seq=4096` chunked-CE smoke test (`chunk=512`). | `1×5080` · **4–6h** | **$0** | 0 unscored; `dev_160` strata within ±10 pp of 624; smoke `peak_vram ≤ 14.5 GB`, `≥400 tok/s`; `max\|logp_diff\| < 1e-3`. | Abort if chunked CE OOMs or falls back to slow eager fp32 (<200 tok/s); fix Triton/`causal_conv1d` first. |
| **1a — SFT plumbing smoke (compressed)** | `dataset_v4` whole-row filtered `≤4096`; `eff_batch=16`, `lr=3e-5`, bf16 LoRA `r=16`, random shuffle, prompt dropout 50/30/20, `kg_align_weight=0.0`; merge→Q8_0 verify. | `1×5080` · **0.5–1h** | **$0** | Smooth loss; `peak_vram ≤ 14.5 GB`; 0 broken `</think>`; `dev_160` within **−2 pp** of base (plumbing only). | Halt & audit `-100` masking / chat template if drop `>2 pp` or broken thinking tags. Do NOT tune `lr` here. |
| **1b — Verifier RFT/STaR pilot** | `k=8` rollouts (`budget=2048`, `temp=0.7`) on 250–350 disjoint train tasks + `lookup_cwe_graph`; shortest clean pass + 30% replay; train LoRA `r=16`, `lr=2e-5`, `eff_batch=16`, `ep=2`, `maxlen=4096`. | `1×5080` · **3–5h** | **$0** *(teacher $0 unless triggered)* | `dev_160` `avg@4`: **≥+3.0 pp** vs base (or ≥+2 pp & p95 −25%), vetos ≤ base. | If `<35%` tasks yield ≥1 pass at `k=8` OR Δ `<+1.0 pp`, trigger Kimi **direct model** on `pass@8==0` subset (**20-trace pilot first**, `max_tokens=8192`, cap **$3**). |
| **1c — Anti-loop DPO pilot** | Reuse 1b rollouts; **≥50% length-matched complete-wrong + ≤50% prefix-masked loop negatives**; offline ref logprobs; split-grad DPO `beta=0.1` (`avg_logp` norm) + `rpo_alpha=0.1`, `lr=5e-6`, `ep=1`. | `1×5080` · **1.5–2.5h** | **$0** | Unbudgeted 8k `dev_160`: runaway cut **≥50% rel** (≤6% obs); p95 −40%; `avg@4` non-regression (≥−0.5 pp); `mean_logp_chosen` drop ≤0.15; promote check passes 16k audit + McNemar **`p<0.05`** (vs base) → run full `624`. | Discard adapter if `avg@4` drops **`>2.0 pp`** OR passing-item mean tokens drop `<0.6×` base (shallow guessing). |
| **2 — Data-factory SFT + DPO scale** | 1.5k–5k verified tasks (5k–15k trajectories, 20–30% general replay, KG balanced sampling, 50/30/20 prompt dropout, selective Kimi direct on hard tail ≤$25 pilot). **Plain DDP** (no FSDP!). | `1×5080` (≤4k, **6–10h**, $0) OR **`4×5090` DDP** (≤8k, **2–4h**, **$4–$11**) | **$0–$36** (incl. ≤$25 Kimi) | Full `624`: **≥ max(base+10 pp, 72%)**, veto `<2%`, unbudgeted 16k runaway **`<2%` (≤12/624)**, general suite drop ≤1.5 pp. | Stop Kimi batch if verifier pass `<40%` or cost `>1.25×` G19; destroy Vast host immediately after artifact pull. |
| **3 — GRPO / RLVR (learners frontier)** | 1k–5k prompts (`0.1 < p < 0.8`), `G=8`, exact reward (`-1.0` loop/empty; `0.05` wrong-short; `0.85–1.05` right), `kl≤0.10`, assistant-only mask. **4× vLLM rollout + 4× DDP trainer**. | **`8×5090`** (pinned cu128 digest) · **4–12h** | **$16–$79** on-demand *(or spot w/ ckpt)* | Unseen held-out verifier pool: **≥+5.0 pp** over Stage 2, unbudgeted 16k runaway **`<2%`**, KL stable. | Kill run if `kl_per_token > 0.10`, reward variance collapses to 0, or empty/short-wrong hack ratio `>1%` (verify unit tests). |
| **4 — Modular specialist LoRAs** | r=16 adapters (~80–160 MB each) for SWE/SQL/regex/tool-use/sec-specializations; metadata-routed or TIES-merged + replay stabilization. | `1×5080` or `4×5090` · **per domain** | **$0–$15/domain** | Each domain clears its own calibrated `dev_160` gate (`p<0.05`) AND **≤1.5 pp drop** on prior domains & `624`. | Reject/re-weight merge if any prior domain drops `>1.5 pp`; keep adapter routed separately instead. |

---

## (5) Minimal First-72-Hour Checklist (`1× RTX 5080`, `$0` Local Compute, `$0` API)

**Hours 0–16 (Day 1): Ground truth & kernel sanity**
- [ ] Pin untouched `Qwen3.5-4B` bf16 SHA-256 + convert to Q8_0 GGUF; pin `artifact_hash` and verifier script SHA-256.
- [ ] Run **20-step bf16 `seq=4096` smoke test** with chunked CE (`chunk=512`) and assistant-only `-100` unit tests (including `<tool_response>` masking). Record `peak_vram` (gate `≤14.5 GB`), `tok/s` (gate `≥400`), and `max|logp_chunked - logp_ref| < 1e-3`.
- [ ] Run untouched **Qwen3.5-4B zero-shot** on full **624** (`budget=2048`, 0 unscored, `--parallel` tuned for 16 GB). Classify failures: `{wrong, empty_loop, tool_err, veto}`.

**Hours 16–40 (Day 2): Build calibrated `dev_160`, settle prompt, smoke Stage 1a**
- [ ] Finalize Option B `dev_160` (template firewall: 0 KG-taskgen templates, skeleton SHA-256 dedup, TF-IDF cosine `<0.75`).
- [ ] Run **zero-shot Qwen3.5-4B** on `dev_160` comparing `{empty, h4_hel_prim, h5_c5prompt}` (`avg@4` + unbudgeted 8k audit). Check strata calibration vs 624 (`±10 pp`) and lock the single winning system prompt (default to empty if margin `<3.0 pp`).
- [ ] Build & unit-test `lookup_cwe_graph(id)` (<50 ms p95, no fabricated mitigations) and run compressed **Stage 1a plumbing smoke** (`dataset_v4`, ≤1h, Q8_0 merge check).

**Hours 40–72 (Day 3): Stage 1b local RFT pilot & Stage 1c prep**
- [ ] Launch local `k=8` rollouts on 250–350 disjoint verified train tasks (including `lookup_cwe_graph` tool tasks) from winning zero-shot/1a checkpoint (`budget=2048`, `temp=0.7`). Log `pass@8`, tokens, failure taxonomy.
- [ ] Check trigger: if `<35%` pass rate, freeze exact `pass@8==0` prompt list and generate a **dry-run G19 cost preview** for the **direct `moonshotai/kimi-k3.2-flash`** 20-trace pilot (no `--execute` yet).
- [ ] Train Stage 1b RFT adapter (`lr=2e-5`, 2 epochs, shortest-clean + 30% replay) and evaluate `dev_160` `avg@4` + unbudgeted 8k. Pre-build Stage 1c dual-bucket DPO pairs (`≥50%` concise-wrong, `≤50%` prefix-masked loop) and pass offline-vs-live `logp_ref` parity unit test (`<1e-3`).

**End of Hour 72 Decision:** Go/no-go on Stage 1c DPO (~2h local) and owner approval for the `$3` 20-trace direct-Kimi probe if needed. **Zero Vast credits spent yet.**
