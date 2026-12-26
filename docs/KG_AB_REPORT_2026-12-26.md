# KG-Embed-Curriculum A/B Experiment — 2026-12-26

Spec: `work` repo `specs/kg-embed-curriculum/spec.md` (folded on close). Gated implementation commit: `9ebefb1`.

## Controlled design
- Shared inputs across Arm A and Arm B: `dataset_v4` train (148 rows) and holdout (29 rows) —
  `dataset_sha256 = 650595a48ae2394f7a84dcdfc9ef832b167edc87b2382f9093f170ed6ac26cc4`, `holdout_sha256 = 33e488c9a5b550650de74dd7c618529e346a3aaf4961a89f65378a7ca7a56c23`.
- Same hyperparameters (lr 1e-4, 2 epochs max, batch 1, maxlen 1024, seed 51, lora r16 alpha32 dropout 0.05,
  `max_steps: 0` non-smoke) and pure bf16 (`UNSLOTH_LORA_BASE_INT8=0`; verified zero `int8 LoRA base` in logs,
  merged safetensors 690 BF16 + 48 F32 tensors).
- Arm A: KG hub-curriculum batch ordering only (`kg_align_weight = 0.0`).
- Arm B: **identical epoch-0 curriculum batch order** (`identical_epoch0_order_AB = true`) + training-only
  KG alignment loss (`kg_align_weight = 0.2`).
- Baseline: earlier pure-bf16 random-shuffle run on the exact same dataset/holdout (`7f3d5414...`).
- Registry status: both runs `smoke: false`, `max_steps: 0`, `verdict: PENDING` (NOT promoted).

## Results (holdout cross-entropy)
| Run | best_eval_loss | steps (of 296) | mean_train_loss (CE) | mean_kg_align_loss | tuple_hash (short) |
|---|---|---|---|---|---|
| Baseline pure-bf16 random | 0.693752 | 240 | 0.6094 | 0.0 | `7f3d5414` |
| Arm A (KG curriculum only) | 0.767272 | 200 | 0.6903 | 0.0 | `38eb1d6d` |
| Arm B (curriculum + KG align) | 0.775231 | 200 | 0.6948 | 0.6939 | `10da08c9` |

## Honest interpretation (holdout loss only — NOT a capability verdict)
- Neither KG arm improved fixed-holdout cross-entropy over the pure-bf16 random baseline (baseline 0.69375 vs A 0.76727, B 0.77523).
- Both KG runs early-stopped at step 200 after 3 rising evals following a best around step 140/160 — hub-similarity-ordered curriculum front-loaded higher-score (hub-similar) items and back-loaded peripheral items; combined with tiny 148-row set this worsened late-epoch generalization on the random holdout.
- Capability (security task quality, tool use, serving tok/s) has NOT been measured yet: that requires running the `sec-battery` held-out battery and serving-gate benchmark against the saved adapters/merged models and comparing against baseline before any promotion. Local artifacts live on E:\sec-training\adapter_qwen35_kg_arm_a|b and merged_qwen35_kg_arm_a|b.
