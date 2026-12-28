# Helium closure verification review — Plan v3.1

- Model `google/gemini-helium` | service_tier `None` | finish_reason `stop` | elapsed `69.9s`
- Billed API cost: `$0.0698175`
- Reviewed plan: `sec-training/docs/FRONTIER_SECURITY_PLAN_V3_1_2026-12-27.md`

---

Plan v3.1 closes **6 of 8** prior defects (with **D4** fail-closed pending owner ToS disposition), leaves **2 minor statistical/math precision items open** (**D2** test choice on continuous `avg@4`; **D5** asymmetric prefix masking in Bucket B DPO), and notes one unnumbered mapping check (**D7**). The separate-per-domain architecture is sound—strictly superior to TIES merging at 4B—and the deferred MoE top-2 active-parameter math needs a ~+25–30% upward correction. **Stage 0 verdict: GO** (local `1×5080`, `$0` API) once the 6 work items merge with two quick checks.

---

### 1. Prior Defects Closure Verification (D1–D8)

*(Note: Plan v3.1 cites D1–D6 and D8 explicitly; D7 is not tagged by number in section headers and is audited against the remaining v3.0 gaps.)*

| ID | Status | One-line Justification / Exact Remaining Fix |
|---|---|---|
| **D1** | **CLOSED** | 3 git-pinned prompt candidates evaluated on calibrated `dev_160` (`avg@4`), non-empty locked only if **≥+3.0 pp** over runner-up (else empty/minimal), plus 50/30/20 prompt dropout. |
| **D2** | **STILL OPEN** *(minor)* | Power, `avg@4`, runaway caps (`≤6%` on `dev_160`, `<2%` only on 624), 3 decode tracks, and 12-comparison ledger are fixed—**but exact McNemar is only valid for binary pairs, not continuous `avg@4` item means ∈ {0, 0.25, 0.5, 0.75, 1.0}**. **Fix:** use paired bootstrap / permutation (or Wilcoxon signed-rank) on `avg@4` per-item deltas; reserve exact McNemar strictly for binary `temp=0.0` or majority-vote outcomes. |
| **D3** | **CLOSED** | Chunked CE (`chunk=512`), sequential DPO `chosen`/`rejected` backward, cached `logp_ref` parity `<1e-3`, and 20-step `sm_120` gate (`≤14.5 GB`, `≥400 tok/s`) close the OOM/fallback risk. *(Implementation check: ensure chunked CE does **not** retain all 8 `[512, 248320]` fp32 logit graphs in VRAM for backward—recompute per chunk or accumulate per-chunk gradients; the 20-step smoke will catch this immediately.)* |
| **D4** | **CLOSED** *(owner ToS gate deferred)* | Drops opaque `@preset` wrapper for verified direct `moonshotai/kimi-k3.2-flash` (123 prompt tokens, separate `reasoning`, `$0.30/$1.20` per M), fixes full-5k cost estimate (`$48–$55`), enforces `$3 → $25` pilot gates + post-filters, and sets **`tos_sft_allowed_verified=false` fail-closed** pending Moonshot written authorization on §3.2(5) or explicit owner `--ack-tos` (plus OpenRouter upstream provider terms). |
| **D5** | **STILL OPEN** *(minor, non-blocking for Stage 0)* | Bucket A/B split, `rpo_alpha=0.1`, `avg_logp`, and collapse guards are strong—**but in Bucket B, masking `[0..t_loop-1]` on `rejected` only while taking `avg_logp` over the full `chosen` sequence creates asymmetric averaging** (easy prefix tokens boost `avg_logp(chosen)` vs pure loop suffix tokens in `avg_logp(rejected)`, inflating initial margin). **Fix:** apply the same `[0..t_div-1]` prefix mask to **both** `chosen` and `rejected` inside the DPO ratio for Bucket B pairs (while retaining the full `chosen` NLL anchor via `rpo_alpha`), and verify on a Bucket-B unit test before Stage 1c runs. |
| **D6** | **CLOSED** | Option B held-out `dev_160`, `template_id` disjointness, skeleton SHA-256 = 0 collisions, TF-IDF `<0.75`, `±10 pp` stratum / `±5 pp` overall base calibration, pinned GGUF/verifier hashes, and `0 unscored` rule are complete. *(Implementation note: strip shared boilerplate/tool-schema headers before TF-IDF cosine so boilerplate neither triggers false positives nor masks real duplicates.)* |
| **D7** | **CLOSED** *(unnumbered in v3.1)* | v3.1 does not tag `D7` by ID, so verify against your v3.0 commit ledger—all substantive remaining checks (zero-shot 624 audit, `kg_alignment_loss` epistemic correction, GRPO locked reward with all 6 strict orderings verified numerically, `<tool_response>` logit-perturbation zero-loss test, and `kl_per_token ≤ 0.10` stop) are present and mathematically consistent. |
| **D8** | **CLOSED** | `$0` Vast before Stage 1c passes locally, `4×5090` plain DDP (no premature `8×5090` or FSDP) for Stage 2 8k, `8×5090` 4-rollout/4-trainer topology for Stage 3 GRPO only, `@sha256:` pinned Docker cu128+, `destroy` (not `stop`) enforcement, and `$0` balance explicit-GO lock are all correct. *(Note: local Stage 2 `1.5k–2.5k tok/s` estimate may run slower under DeltaNet/checkpointing; Stage 0 smoke gives the real number.)* |

---

### 2. Evaluation: Separate Per-Domain Models vs Multi-LoRA / TIES Merge

**Overall verdict: Architecturally sound and strictly better than TIES-merging a 4B model across heterogeneous domains.** Independent checkpoints eliminate cross-domain destructive interference, merge sign-conflict tuning, and silent prior-domain regression, while keeping single-model serving at `~4.2–4.5 GB` Q8_0 (0 VRAM stacking).

**Four concrete flaws/gaps to fix before scaling beyond Security:**

1. **Multi-domain task blind spot & swap latency (Evaluation gap):**
   - Real tasks rarely stay in one bucket (e.g., fixing an SQLi bug in Python using `lookup_cwe_graph`, unit tests, and a structured JSON report hits all 4 domains). A purely config-declared single-domain route + isolated per-domain batteries **never measures end-to-end composite performance**.
   - Hot-swapping `~4.5 GB` GGUFs mid-trace evicts KV cache and adds seconds of reload latency. (Note: **2** Q8_0 4B models ≈ `8.6–9.0 GB` actually fit simultaneously resident in 16 GB if needed later.)
   - **Fix:** retain the 30% general/tool/report replay inside every domain run so `security` handles its own patches/reports without mid-turn swaps, and add a small composite multi-domain eval suite before building Domain 2+.
2. **Compute-order duplication:**
   - Running Stages `1a → 1b → 1c → 2 → 3` from raw base 4 times repeats identical anti-loop and chat/tool-format learning.
   - **Fix:** complete **Security end-to-end first** to validate the whole ladder. When starting Domains 2–4, A/B initializing from **untouched base** vs **Security's Stage 1c anti-loop/format checkpoint** (or a lightweight shared tool-hygiene adapter) on each domain's `dev_160`.
3. **Always save unmerged bf16 LoRA adapters (`~100–300 MB`) alongside every Q8_0 GGUF:**
   - Because all runs already use bf16 LoRA, keeping unmerged adapters costs negligible disk and preserves free access to `llama.cpp --lora` runtime adapter switching (zero full-model swap) and future upcycling experiments.
4. **Missing batteries for Domains 2–4:**
   - Only `security` has a calibrated `dev_160` + `624` confirmation split. Domains 2–4 currently lack defined battery sizes, firewall specs, and calibrated thresholds—without `N ≥ 400–600` confirmation splits, `<2%` runaway claims remain unresolvable. Freeze each domain's battery **before** training it.

---

### 3. Critical Review: FFN-Only Shared-Attention Giant MoE Later Math

*(Using Q8_0 = `34/32 = 1.0625 B/param`, `vocab = 248,320`, typical `d_model = 2,560`, `M ≈ 4.20B` total dense params ≈ `4.46 GB` Q8_0. Exact `config.json` values should be logged in Stage 0.)*

- **Embedding share (`vocab=248,320`, `d=2560`):** `E = 248,320 × 2,560 = 0.636B` (**15%** tied) or `1.27B` (**30%** untied).
- **Realistic N=4 totals & active params** (`S = shared non-FFN`, `F = 1 domain FFN bank`, router weights `<1M` negligible):

| Assumption | `f_FFN` of non-embed | Shared `S` | 1× `F` | **N=4 Total** (× base / Q8_0) | **Top-1 Active** | **Top-2 Active** (× base / Q8_0) |
|---|---|---|---|---|---|---|
| **Tied** (`E=0.64B`, `T=3.56B`) | `60%` | `2.06B` | `2.14B` | `10.61B` (`2.53×` / **11.27 GB**) | `4.20B` (`1.00×` / `4.46 GB`) | **`6.34B` (`1.51×` / `6.73 GB`)** |
| **Tied** (`E=0.64B`, `T=3.56B`) | `70%` | `1.71B` | `2.49B` | `11.68B` (`2.78×` / **12.41 GB**) | `4.20B` (`1.00×` / `4.46 GB`) | **`6.69B` (`1.59×` / `7.11 GB`)** |
| **Tied** (pure-GQA SwiGLU ref: ~78%*) | `78%` | `1.42B` | `2.78B` | `12.53B` (`2.98×` / **13.31 GB**) | `4.20B` (`1.00×` / `4.46 GB`) | **`6.98B` (`1.66×` / `7.41 GB`)** |
| **Untied** (`E=1.27B`, `T=2.93B`) | `65%` | `2.30B` | `1.90B` | `9.91B` (`2.36×` / **10.53 GB**) | `4.20B` (`1.00×` / `4.46 GB`) | **`6.11B` (`1.45×` / `6.49 GB`)** |

*\*Reference: a 36-layer `d=2560, d_ff=9728` SwiGLU block alone holds `2.69B` params; hybrid Gated DeltaNet widens projections and pulls `f_FFN` closer to `60–72%`.*

**Corrections to v3.1 arithmetic & feasibility:**
1. **Top-2 active estimate is ~25–30% too low.** v3.1 claimed `~1.0–1.4×` (`~4.5–5.5 GB` Q8_0 active). Adding a **second full-width dense FFN** yields **`~1.51–1.66×` (`~6.3–7.0B` active / `6.7–7.4 GB` Q8_0 active)** for tied embeddings (still `6.5 GB` even if untied). On a 16 GB RTX 5080 (~960 GB/s memory bandwidth), theoretical decode ceiling drops from **`~215 tok/s` → `~130–143 tok/s` (~35–40% slower)** before MoE routing/gather overhead.
2. **16 GB RTX 5080 residency verdict: borderline/fragile at `batch=1`, NO for `--parallel 4` or long traces.** With OS/CUDA overhead leaving `~14.2–15.0 GB` usable, **`11.3–12.6 GB`** Q8_0 weights leaves only **`~1.6–3.2 GB`** for hybrid DeltaNet state + full-attention KV cache + `vocab=248k` prompt-eval logit/ubatch scratch. `batch=1, ≤8k` may squeak in if tied Q8_0 lands `≤12.0 GB`; `--parallel 4` or `16k–32k` traces will spill or OOM (and adding an always-active shared expert adds `~+2.1–2.6 GB`, instantly exceeding 16 GB).
3. **Critical architectural flaw—diverging attention/DeltaNet weights:** v3.1 trains LoRA on **all 7 linear projections** per domain. Grafting 4 independently-adapted FFN banks onto one attention trunk breaks hidden-state alignment—and averaging Gated DeltaNet decay/gate matrices (`A_log`, `dt_bias`, `conv1d`) frequently destabilizes recurrent dynamics. Any serious MoE requires either freezing the shared trunk during domain runs or running a substantial post-assembly recovery fine-tune.
4. **Router collapse & GGUF export risk:** `top-1/2 of 4` *full-width* domain FFNs either collapses onto one broad expert (`security`/`code`) or degrades into a 12 GB wrapper around 4 separate models (strictly worse than keeping standalone 4.5 GB GGUFs). True upcycled MoEs typically split dense FFNs into **fine-grained sub-experts** (`top-2` of 8–16 smaller experts). Also verify explicitly that your pinned `llama.cpp` commit supports a **hybrid Gated DeltaNet + MoE** architecture (`qwen35moe` tensor names/metadata), not just standard `qwen3moe`.

Keep MoE **explicitly deferred** exactly as gated; it does not threaten per-domain delivery.

---

### 4. Final Go/No-Go Verdict: Stage 0 Launch

**GO FOR STAGE 0** *(local `1×5080`, `$0` API, `$0` Vast)* once the 6 work items pass their merge gates (G39 + isolated worktrees, `ops/signing.py` untouched).

Neither open minor defect (**D2**, **D5**) nor Moonshot ToS (**D4**) blocks Stage 0—Stage 0 is pure read-only ground-truth evaluation plus a 20-step synthetic smoke test. Execute with these 3 lightweight actions:
1. **Patch D2 in `dev160-eval-harness` at/before merge:** use paired bootstrap/permutation for continuous `avg@4` deltas; keep exact McNemar for binary outcomes only.
2. **Confirm chunked-CE backward doesn't retain `[seq, vocab]` intermediates** in `sft-repair-exp1` (verified immediately by `--smoke-20step` hitting `≤14.5 GB` and `≥400 tok/s`).
3. **Log base `Qwen3.5-4B` `config.json` dimensions, `tie_word_embeddings`, exact Q8_0 bytes, and `LICENSE` SHA-256** in the Stage 0 manifest (locks real MoE/KV arithmetic and student license provenance).

*(Non-blocking reminder: fix **D5** Bucket B matched-prefix masking before Stage 1c DPO runs; defer any Moonshot authorization / `--ack-tos` / alternate-teacher choice unless Stage 1b hits `<35%` solvability.)*
