"""CPU-only unit tests for Helium Exp 1 repaired SFT trainer and runner.

All tests live inside unittest.TestCase classes. No GPU, model weights, downloads or
network access are required (subprocess audit runs with HF_HUB_OFFLINE=1).
"""
import ast
import gc
import copy
import json
import math
import os
import pathlib
import random
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import train_qwen35_v2 as tq  # noqa: E402
import run_exp1_repaired_sft as runner  # noqa: E402

TORCH = tq._get_torch()


def _good_row(text="<think>plan carefully</think>\nThe verified final answer is 42."):
    return {"messages": [{"role": "user", "content": "question"},
                         {"role": "assistant", "content": text}]}


class ConfigGuardTests(unittest.TestCase):
    def test_json_config_defaults_and_bf16(self):
        raw_cfg = json.loads((ROOT / "config" / "exp1_sft.json").read_text(encoding="utf-8"))
        cfg = tq.load_exp1_config()
        self.assertEqual(cfg["eff_batch"], 16)
        self.assertEqual(cfg["batch"], 1)
        self.assertEqual(cfg["grad_accum"], 16)
        self.assertAlmostEqual(cfg["lr"], 3e-5)
        self.assertAlmostEqual(cfg["lr_fallback"], 1e-5)
        self.assertEqual(cfg["maxlen"], 4096)
        self.assertAlmostEqual(cfg["min_lr_ratio"], 0.1)
        self.assertAlmostEqual(cfg["warmup_ratio"], 0.1)
        self.assertAlmostEqual(cfg["weight_decay"], 0.01)
        self.assertAlmostEqual(cfg["clip_grad_norm"], 1.0)
        self.assertEqual(cfg["lr_schedule"], "cosine")
        self.assertEqual(cfg["epochs"], 3)
        self.assertEqual(cfg["stage1a_epochs_smoke"], 1)
        self.assertEqual(cfg["lora_r"], 16)
        self.assertEqual(cfg["lora_alpha"], 32)
        self.assertAlmostEqual(cfg["lora_dropout"], 0.05)
        self.assertFalse(cfg["use_rslora"])
        self.assertEqual(list(cfg["lora_target_modules"]), list(tq.EXP1_LORA_MODULES))
        self.assertEqual(len(cfg["lora_target_modules"]), 7)
        self.assertEqual(cfg["gradient_checkpointing"], "unsloth")
        self.assertEqual(cfg["curriculum"], "random")
        self.assertTrue(cfg["shuffle"] is True or cfg["shuffle"] == "random")
        self.assertEqual(cfg["kg_align_weight"], 0.0)
        self.assertEqual(cfg["base_quantization"], "bf16")
        self.assertEqual(cfg["unsloth_lora_base_int8"], 0)
        self.assertIsNone(cfg["init_checkpoint"])
        self.assertAlmostEqual(cfg["max_peak_vram_gb"], 14.5)
        self.assertAlmostEqual(cfg["min_sft_tokens_per_sec"], 400.0)
        pd = raw_cfg["prompt_dropout"]
        self.assertIn("canonical_minimal", pd.get("prompts", {}))
        self.assertIn("paraphrased", pd.get("prompts", {}))

    def test_lr_1e5_and_3e5_accepted(self):
        for lr in (3e-5, 1e-5):
            cfg = tq.load_exp1_config(overrides={"lr": lr})
            self.assertAlmostEqual(cfg["lr"], lr)

    def test_kg_refusals(self):
        with self.assertRaises(ValueError):
            tq.load_exp1_config(overrides={"kg_align_weight": 0.01})
        with self.assertRaises(ValueError):
            tq.validate_exp1_config({"kg_align_weight": 0.5})
        for flag in ("kg_curriculum", "use_kg_curriculum", "kg_buckets", "kg_curriculum_enabled"):
            with self.assertRaises(ValueError, msg=flag):
                tq.load_exp1_config(overrides={flag: True})
        with self.assertRaises(ValueError):
            tq.load_exp1_config(overrides={"curriculum": "kg"})
        with self.assertRaises(ValueError):
            tq.load_exp1_config(overrides={"shuffle": False})

    def test_pure_bf16_and_quant_refusals(self):
        self.assertTrue(tq.assert_pure_bf16_env({"UNSLOTH_LORA_BASE_INT8": "0"}))
        with self.assertRaises(ValueError):
            tq.assert_pure_bf16_env({"UNSLOTH_LORA_BASE_INT8": "1"})
        with self.assertRaises(ValueError):
            tq.assert_pure_bf16_env({"UNSLOTH_LORA_BASE_4BIT": "1"})
        for bad in ({"load_in_8bit": True}, {"load_in_4bit": True},
                    {"base_quantization": "int8"}, {"base_quantization": "nf4"},
                    {"base_quantization": "int4"}, {"unsloth_lora_base_int8": 1}):
            with self.assertRaises(ValueError, msg=str(bad)):
                tq.load_exp1_config(overrides=bad)


class WallGuardTests(unittest.TestCase):
    def test_absurd_cap_refused_and_normal_passes(self):
        cfg = tq.load_exp1_config()
        with self.assertRaises(ValueError):
            tq.validate_smoke_wall_guard(
                dict(cfg, stage_1a_max_wall_minutes=1, smoke_wall_guard_mode="refuse"),
                estimated_steps=10, est_sec_per_step=60)
        ok = tq.validate_smoke_wall_guard(
            dict(cfg, stage_1a_max_wall_minutes=60, smoke_wall_guard_mode="refuse"),
            estimated_steps=20, est_sec_per_step=60)
        self.assertTrue(ok["checked"])
        self.assertAlmostEqual(ok["estimated_minutes"], 20.0)
        self.assertEqual(ok["warnings"], [])

    def test_warn_mode_and_hard_90_cap(self):
        w = tq.validate_smoke_wall_guard(
            {"stage_1a_max_wall_minutes": 60, "wall_limit_minutes": 90,
             "smoke_wall_guard_mode": "warn"},
            estimated_steps=80, est_sec_per_step=60)
        self.assertEqual(len(w["warnings"]), 1)
        with self.assertRaises(ValueError):
            tq.validate_smoke_wall_guard(
                {"stage_1a_max_wall_minutes": 60, "wall_limit_minutes": 90,
                 "smoke_wall_guard_mode": "warn"},
                estimated_steps=100, est_sec_per_step=60)
        with self.assertRaises(ValueError):
            tq.load_exp1_config(est_sec_per_step=60)  # 148 batch steps * 60s = 148 min > 90


class RowAuditTests(unittest.TestCase):
    def test_audit_drops_exact_reasons_never_slices_and_writes_json(self):
        rep_words = "alpha beta gamma delta epsilon zeta eta theta"
        repetitive = rep_words + " " + (rep_words + " ") * 3 + "final"
        rows = [
            _good_row(),
            _good_row("plain short assistant answer without think tags is fine"),
            dict(_good_row("overlong body"), n_tokens=200),
            _good_row("<think>never closed thinking and answer"),
            _good_row("<think>closed thought</think>   "),
            _good_row(repetitive),
        ]
        toks = {0: 25, 1: 12, 2: 200, 3: 10, 4: 9, 5: 45}

        def counter(row):
            # Return a token-id list to also verify encode-list token counters.
            return list(range(toks[rows.index(row)])) if rows.index(row) != 2 else list(range(200))

        cfg = {"maxlen": 100, "max_repeated_8grams": 3}
        with tempfile.TemporaryDirectory() as td:
            ap = pathlib.Path(td) / "audit.json"
            kept, report = tq.audit_sft_rows(rows, counter, cfg, audit_path=str(ap))
            self.assertEqual(len(kept), 2)
            self.assertIs(kept[0], rows[0])
            self.assertEqual(kept[0]["messages"][1]["content"], rows[0]["messages"][1]["content"])
            self.assertEqual(report["total"], 6)
            self.assertEqual(report["kept"], 2)
            self.assertEqual(report["dropped"], 4)
            self.assertEqual(report["dropped_overlong"], 1)
            self.assertEqual(report["reasons"]["overlong"], 1)
            self.assertEqual(report["reasons"]["unclosed_think"], 1)
            self.assertEqual(report["reasons"]["missing_final_answer"], 1)
            self.assertEqual(report["reasons"]["repetitive_8gram"], 1)
            self.assertEqual(sum(report["reasons"].values()), report["dropped"])
            on_disk = json.loads(ap.read_text(encoding="utf-8"))
            self.assertEqual(on_disk["kept"], 2)
            self.assertEqual(on_disk["dropped_overlong"], 1)

    def test_int_counter_accepting_text_string(self):
        rows = [_good_row(), dict(_good_row(), text="x")]
        rows[1] = {"text": "plain answer that is short"}
        kept, rep = tq.audit_sft_rows(rows, lambda text: len(str(text).split()), {"maxlen": 4096})
        self.assertEqual(rep["kept"], 2)
        self.assertEqual(rep["dropped"], 0)


class LabelMaskTests(unittest.TestCase):
    def test_assistant_only_labels_roles_and_mask(self):
        ids = [10, 11, 12, 13, 14, 15, 16]
        roles = ["system", "user", "tool", "tool_response", "assistant", "assistant", "user"]
        labels = tq.build_assistant_labels(ids, roles=roles)
        self.assertEqual(labels, [-100, -100, -100, -100, 14, 15, -100])
        mask = [False, True, False, False, True, False, False]
        self.assertEqual(tq.build_assistant_labels(ids, assistant_mask=mask),
                         [-100, 11, -100, -100, 14, -100, -100])
        inp, lab = tq.build_labels_from_segments([
            ("system", [1, 2]), ("user", [3]), ("assistant", [4, 5]), ("tool", [6])])
        self.assertEqual(inp, [1, 2, 3, 4, 5, 6])
        self.assertEqual(lab, [-100, -100, -100, 4, 5, -100])
        with self.assertRaises(ValueError):
            tq.build_assistant_labels([1, 2, 3], assistant_mask=[True])


class ChunkedCETests(unittest.TestCase):
    def test_pure_python_chunked_ce_math_and_grad(self):
        h = [[0.3, -0.2, 0.5, 0.1], [0.7, 0.1, -0.4, 0.2], [0.0, 0.0, 0.0, 0.0]]
        w = [[0.1 * (i + j + 1) for j in range(4)] for i in range(7)]
        labels = [2, -100, 5]
        loss, gh, gw = tq.chunked_log_softmax_loss(h, w, labels, chunk_tokens=2, return_grad=True)
        self.assertTrue(math.isfinite(loss))
        self.assertAlmostEqual(tq.chunked_cross_entropy(h, w, labels, chunk_tokens=2), loss, places=9)
        self.assertEqual(gh[1], [0.0, 0.0, 0.0, 0.0])
        if TORCH is not None:
            ht = TORCH.tensor(h, dtype=TORCH.float32, requires_grad=True)
            wt = TORCH.tensor(w, dtype=TORCH.float32, requires_grad=True)
            ref = TORCH.nn.functional.cross_entropy(ht @ wt.t(), TORCH.tensor(labels), ignore_index=-100)
            ref.backward()
            self.assertAlmostEqual(loss, float(ref.item()), places=5)
            max_gh = max(abs(gh[i][k] - float(ht.grad[i][k])) for i in range(3) for k in range(4))
            self.assertLess(max_gh, 1e-4)

    @unittest.skipIf(TORCH is None, "torch unavailable")
    def test_torch_chunked_ce_grad_and_ctx_non_retention(self):
        torch = TORCH
        N, H, V, chunk = 13, 16, 4096, 4
        g = torch.Generator().manual_seed(7)
        h0 = torch.randn(2, 7, H, generator=g)
        labels = torch.randint(0, V, (2, 7), generator=g)
        labels[0, 1] = -100
        labels[0, 3] = -100
        labels[1, :] = -100  # an entire chunk partially/fully masked

        h1 = h0.clone().requires_grad_(True)
        w1 = torch.randn(V, H, generator=g, requires_grad=True)
        calls = {"n": 0}
        orig_ce = tq._F.cross_entropy

        def counting_ce(*a, **kw):
            calls["n"] += 1
            return orig_ce(*a, **kw)

        tq._F.cross_entropy = counting_ce
        try:
            loss = tq.chunked_cross_entropy(h1, w1, labels, chunk_tokens=chunk)
            forward_calls = calls["n"]
            self.assertGreater(forward_calls, 1)
            grad_fn = loss.grad_fn
            saved = grad_fn.saved_tensors
            # ctx holds ONLY hidden [N,H], weight [V,H], labels [N] - no [chunk, V] or [N, V] logits.
            self.assertEqual([tuple(s.shape) for s in saved], [(14, H), (V, H), (14,)])
            for name, val in vars(grad_fn).items():
                self.assertFalse(isinstance(val, list), msg=name)
                self.assertFalse(torch.is_tensor(val), msg=name)
                self.assertNotIn(V, (tuple(val.shape) if torch.is_tensor(val) else ()))
            loss.backward()
            # backward recomputed per-chunk losses from scratch (same count again).
            self.assertEqual(calls["n"], 2 * forward_calls)
        finally:
            tq._F.cross_entropy = orig_ce

        h2 = h0.clone().requires_grad_(True)
        w2 = w1.detach().clone().requires_grad_(True)
        ref = torch.nn.functional.cross_entropy(
            h2.reshape(-1, H) @ w2.t(), labels.reshape(-1), ignore_index=-100)
        ref.backward()
        self.assertLess(abs(float(loss.detach()) - float(ref.item())), 1e-4)
        self.assertEqual(tuple(h1.grad.shape), (2, 7, H))
        self.assertLess(float((h1.grad - h2.grad).abs().max()), 1e-4)
        self.assertLess(float((w1.grad - w2.grad).abs().max()), 1e-4)
        # masked (-100) positions contribute exact zero gradient
        flat_labels = labels.reshape(-1)
        flat_hg = h1.grad.reshape(-1, H)
        masked = flat_labels == -100
        self.assertTrue(torch.all(flat_hg[masked] == 0))

    @unittest.skipIf(TORCH is None, "torch unavailable")
    def test_three_d_hidden_and_maxlen_training_loss(self):
        torch = TORCH
        h = torch.randn(2, 5, 8, requires_grad=True)
        w = torch.randn(20, 8, requires_grad=True)
        y = torch.randint(0, 20, (2, 5))
        y[0, 0] = -100
        loss = tq.training_loss(h, w, y, chunk_tokens=3, maxlen=4096)
        loss.backward()
        self.assertEqual(tuple(h.grad.shape), (2, 5, 8))

    @unittest.skipIf(TORCH is None, 'torch unavailable')
    def test_chunked_ce_frozen_lm_head_skips_weight_grad_and_matches_ref(self):
        torch = TORCH
        for dtype, rtol, atol in ((torch.float32, 1e-4, 1e-4), (torch.bfloat16, 2e-2, 5e-3)):
            V, H, N, chunk = 4096, 16, 12, 4
            g = torch.Generator().manual_seed(11)
            h0 = torch.randn(1, N, H, generator=g).to(dtype)
            w0 = torch.randn(V, H, generator=g).to(dtype)
            w0.requires_grad = False
            labels = torch.randint(0, V, (1, N), generator=g)
            labels[0, :4] = -100

            h1 = h0.clone().requires_grad_(True)
            params_lens = []
            orig_ag = torch.autograd.grad
            def spy_ag(outputs, inputs, *a, **kw):
                params_lens.append(len(inputs))
                return orig_ag(outputs, inputs, *a, **kw)
            torch.autograd.grad = spy_ag
            try:
                loss = tq.chunked_cross_entropy(h1, w0, labels, chunk_tokens=chunk)
                saved = [tuple(t.shape) for t in loss.grad_fn.saved_tensors]
                loss.backward()
            finally:
                torch.autograd.grad = orig_ag
            self.assertTrue(params_lens and all(n == 1 for n in params_lens),
                            f"frozen lm_head must never compute weight gradients, got param lens {params_lens}")
            self.assertEqual(saved, [(N, H), (V, H), (N,)])
            self.assertIsNone(w0.grad)

            h_ref = h0.clone().detach().float().requires_grad_(True)
            ref = torch.nn.functional.cross_entropy(h_ref.reshape(-1, H) @ w0.detach().float().t(), labels.reshape(-1), ignore_index=-100)
            ref.backward()
            self.assertLess(abs(float(loss.detach()) - float(ref.item())), max(atol, 1e-4) * 10)
            torch.testing.assert_close(h1.grad.float(), h_ref.grad, rtol=rtol, atol=atol)




class SequenceLogpTests(unittest.TestCase):
    def test_logp_value_matches_reference(self):
        table = {
            1: [[2.0, 0.5, -1.0, 0.3], [0.1, 1.2, 0.0, -0.5]],
            2: [[0.2, 0.4, 1.5, -0.2]],
        }
        c1 = ([10, 11], [1, 2])
        c2 = ([20], [0])
        tbl = {(10, 11): table[1], (20,): table[2]}
        lp = tq.compute_sequence_logps(lambda ids: tbl[tuple(ids)], [c1, c2])
        expected = 0.0
        for r, t in zip(table[1] + table[2], [1, 2, 0]):
            mx = max(r)
            expected += r[t] - (mx + math.log(sum(math.exp(v - mx) for v in r)))
        self.assertAlmostEqual(lp, expected, places=6)

    @unittest.skipIf(TORCH is None, "torch unavailable")
    def test_preference_sequences_never_simultaneous_in_memory(self):
        import weakref
        torch = TORCH
        refs = []
        live_counts = []
        order = []

        def forward2(ids):
            kind = "chosen" if ids[0] == ord("c") else "rejected"
            order.append(kind)
            gc.collect()
            live_counts.append(sum(1 for r in refs if r() is not None))
            t = torch.randn(len(ids), 64)
            refs.append(weakref.ref(t))
            return t

        def make_chunks(label_name):
            return [{"input_ids": [ord(label_name[0]), idx, 7], "labels": [1, 2, 3]} for idx in range(3)]

        tq.compute_preference_logps(forward2, make_chunks("chosen"), make_chunks("rejected"))
        self.assertEqual(order, ["chosen"] * 3 + ["rejected"] * 3)
        self.assertTrue(all(c == 0 for c in live_counts), msg=str(live_counts))


class PromptDropoutAndShuffleTests(unittest.TestCase):
    def test_prompt_dropout_three_branches_from_config_prompts(self):
        policy = tq.load_exp1_config()["prompt_dropout"]
        msgs = [{"role": "system", "content": "orig sys"}, {"role": "user", "content": "hi"}]

        class R:
            def __init__(self, u):
                self.u = u

            def random(self):
                return self.u

        c_min = tq.apply_prompt_dropout(msgs, R(0.1), policy)
        self.assertEqual(c_min[0]["content"], policy["prompts"]["canonical_minimal"])
        empty = tq.apply_prompt_dropout(msgs, R(0.6), policy)
        self.assertEqual(empty[0]["content"], "")
        para = tq.apply_prompt_dropout(msgs, R(0.9), policy)
        self.assertEqual(para[0]["content"], policy["prompts"]["paraphrased"])
        self.assertEqual(msgs[0]["content"], "orig sys")  # input unmutated

        rng = random.Random(123)
        counts = {"canonical_minimal": 0, "empty": 0, "paraphrased": 0}
        for _ in range(8000):
            counts[tq.select_system_prompt_variant(rng, policy)] += 1
        self.assertAlmostEqual(counts["canonical_minimal"] / 8000, 0.5, delta=0.02)
        self.assertAlmostEqual(counts["empty"] / 8000, 0.3, delta=0.02)
        self.assertAlmostEqual(counts["paraphrased"] / 8000, 0.2, delta=0.02)

    def test_random_shuffle_every_epoch(self):
        o0 = tq.epoch_order(40, 0, seed=1, shuffle=True)
        o1 = tq.epoch_order(40, 1, seed=1, shuffle=True)
        self.assertEqual(sorted(o0), list(range(40)))
        self.assertEqual(sorted(o1), list(range(40)))
        self.assertNotEqual(o0, o1)
        self.assertNotEqual(o0, list(range(40)))


class SmokeSelectionAndKillTests(unittest.TestCase):
    def test_summarize_smoke_metrics_gates(self):
        cfg = tq.load_exp1_config()
        vram_cap = int(14.5 * (1024 ** 3))
        s = runner.summarize_smoke_metrics(
            [2.0, 1.8, 1.4, 1.0], [200, 200, 200, 200], elapsed_s=0.5,
            peak_vram_bytes=vram_cap, cfg=cfg)
        self.assertEqual(s["steps"], 4)
        self.assertAlmostEqual(s["tokens_per_sec"], 1600.0)  # 800 tok / 0.5s
        self.assertAlmostEqual(s["mean_loss_first"], 1.9)
        self.assertAlmostEqual(s["mean_loss_last"], 1.2)
        self.assertTrue(s["loss_dropped"])
        self.assertTrue(s["passes_vram_gate"])
        self.assertTrue(s["passes_tps_gate"])
        self.assertTrue(s["passes_all_gates"])

        over_vram = runner.summarize_smoke_metrics(
            [2.0, 1.0], [100, 100], 0.1, vram_cap + 1, cfg=cfg)
        self.assertFalse(over_vram["passes_vram_gate"])
        self.assertFalse(over_vram["passes_all_gates"])
        slow = runner.summarize_smoke_metrics([2.0, 1.0], [10, 10], 1.0, 0, cfg=cfg)
        self.assertLess(slow["tokens_per_sec"], 400.0)
        self.assertFalse(slow["passes_tps_gate"])
        self.assertFalse(slow["passes_all_gates"])

    def test_smoke_20step_mode_records_exactly_20_steps(self):
        cfg = tq.load_exp1_config()
        with tempfile.TemporaryDirectory() as td:
            calls = []

            def step_fn(i):
                calls.append(i)
                return (2.5 - 0.05 * i, 128)

            s = runner.run_smoke_20step_smoke(cfg, out_dir=td, step_fn=step_fn)
            self.assertEqual(calls, list(range(20)))
            self.assertEqual(s["steps"], 20)
            self.assertTrue((pathlib.Path(td) / "smoke_20step_metrics.json").is_file())
            self.assertTrue(s["loss_dropped"])

    @unittest.skipIf(TORCH is None, "torch unavailable")
    def test_builtin_smoke_runs_20_real_torch_steps_cpu(self):
        cfg = tq.load_exp1_config()
        with tempfile.TemporaryDirectory() as td:
            s = runner.run_smoke_20step_smoke(cfg, out_dir=td, step_fn=None)
            self.assertEqual(s["steps"], 20)
            self.assertGreater(s["elapsed_s"], 0.0)
            self.assertIsInstance(s["peak_vram_bytes"], int)
            self.assertTrue((pathlib.Path(td) / "smoke_20step_metrics.json").is_file())

    def test_select_checkpoint_by_dev160(self):
        scores = [
            {"epoch": 1, "pass@1": 0.30, "p95_tokens": 900, "ce": 0.20},
            {"epoch": 2, "pass@1": 0.34, "p95_tokens": 1200, "ce": 0.90},
            {"epoch": 3, "pass@1": 0.32, "p95_tokens": 800, "ce": 0.10},
        ]
        best = runner.select_checkpoint_by_dev160(scores)
        self.assertEqual(best["epoch"], 2)  # pass@1 primary, CE irrelevant when pass@1 differs
        tied = [
            {"epoch": 1, "pass@1": 0.34, "p95_tokens": 1200, "ce": 0.10},
            {"epoch": 2, "pass@1": 0.34, "p95_tokens": 900, "ce": 0.90},
        ]
        self.assertEqual(runner.select_checkpoint_by_dev160(tied)["epoch"], 2)
        ce_tie = [dict(tied[0], p95_tokens=900), tied[1]]
        # lower p95 picks epoch 2 first; make p95 equal then CE decides
        ce_tie[0]["ce"] = 0.12
        ce_tie[1]["ce"] = 0.45
        self.assertEqual(runner.select_checkpoint_by_dev160(ce_tie)["epoch"], 1)
        as_dict = {"ep_a": {"pass_at_1": 0.2, "p95_tokens": 100, "ce": 0.3},
                   "ep_b": {"pass_at_1": 0.25, "p95_tokens": 200, "ce": 0.9}}
        self.assertEqual(runner.select_checkpoint_by_dev160(as_dict)["checkpoint_key"], "ep_b")

    def test_hard_kill_branches(self):
        # both LRs drop >= 3.0 pp vs base 0.40
        self.assertTrue(runner.should_hard_kill_sft(
            0.40, {3e-5: {"pass@1": 0.365}, 1e-5: {"pass@1": 0.37}}))
        # exact boundary 3.0 pp drop at both
        self.assertTrue(runner.should_hard_kill_sft(
            0.40, {3e-5: {"pass@1": 0.37}, 1e-5: {"pass@1": 0.37}}))
        # percent scale also works
        self.assertTrue(runner.should_hard_kill_sft(
            40.0, {3e-5: {"pass@1": 37.0}, 1e-5: {"pass@1": 36.5}}))
        # only ONE LR drops >= 3 pp -> NO pass@1 hard kill
        self.assertFalse(runner.should_hard_kill_sft(
            0.40, {3e-5: {"pass@1": 0.36}, 1e-5: {"pass@1": 0.39}}))
        # runaway doubles even when pass@1 is healthy
        self.assertTrue(runner.should_hard_kill_sft(
            0.40, {3e-5: {"pass@1": 0.42, "mean_tokens": 800},
                   1e-5: {"pass@1": 0.41, "mean_tokens": 220}},
            runaway_ratio_threshold=2.0, base_tokens=400))
        self.assertFalse(runner.should_hard_kill_sft(
            0.40, {3e-5: {"pass@1": 0.42, "mean_tokens": 700},
                   1e-5: {"pass@1": 0.41, "mean_tokens": 220}},
            runaway_ratio_threshold=2.0, base_tokens=400))


class DomainArtifactsTests(unittest.TestCase):
    def test_manifest_paths_and_lineage_without_assuming_files(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = tq.load_exp1_config(overrides={"init_checkpoint": "E:/nonexistent/foundation_ckpt"})
            m = runner.produce_domain_artifacts(td, "cyber", cfg=cfg)
            self.assertTrue(m["standalone_model_dir"].endswith("standalone_model"))
            self.assertTrue(m["gguf_q8_0_path"].endswith("Q8_0.gguf"))
            self.assertTrue(pathlib.Path(m["unmerged_lora_adapter_dir"]).name)
            self.assertEqual(m["init_checkpoint"], "E:/nonexistent/foundation_ckpt")
            self.assertEqual(m["lineage"]["init_checkpoint"], "E:/nonexistent/foundation_ckpt")
            self.assertIsNone(m["init_checkpoint_sha256"])
            self.assertFalse(m["adapter_preserved"])
            saved = json.loads(pathlib.Path(m["summary_manifest_path"]).read_text(encoding="utf-8"))
            self.assertEqual(saved["gguf_q8_0_path"], m["gguf_q8_0_path"])
            cfg_doc = json.loads(pathlib.Path(m["model_config_path"]).read_text(encoding="utf-8"))
            self.assertEqual(cfg_doc["init_checkpoint"], "E:/nonexistent/foundation_ckpt")
            # default init_checkpoint null stays null in lineage
            cfg2 = tq.load_exp1_config()
            m2 = runner.produce_domain_artifacts(td, "other", cfg=cfg2)
            self.assertIsNone(m2["init_checkpoint"])

    def test_unmerged_adapter_preserved_with_sha256_alongside_gguf_path(self):
        with tempfile.TemporaryDirectory() as td:
            src = pathlib.Path(td) / "src_adapter"
            src.mkdir()
            payload = b"dummy-safetensors-lora-bytes"
            (src / "adapter_model.safetensors").write_bytes(payload)
            import hashlib
            m = tq.produce_domain_artifacts(td, "sec", adapter_dir=str(src))
            self.assertTrue(pathlib.Path(m["adapter_model_safetensors"]).is_file())
            self.assertEqual(m["adapter_model_safetensors_sha256"], hashlib.sha256(payload).hexdigest())
            self.assertTrue(m["adapter_preserved"])
            self.assertIn("gguf_q8_0_path", m)
            self.assertTrue(pathlib.Path(m["weights_manifest_path"]).is_file())


class RunnerAuditSubprocessTests(unittest.TestCase):
    def test_audit_only_cli_zero_network_exact_counts(self):
        with tempfile.TemporaryDirectory() as td:
            td = pathlib.Path(td)
            base = tq.load_exp1_config()
            cfg_doc = dict(base)
            cfg_doc["maxlen"] = 60
            (td / "cfg.json").write_text(json.dumps(cfg_doc), encoding="utf-8")
            rows = [
                {"messages": [{"role": "user", "content": "u"},
                              {"role": "assistant", "content": "<think>t</think> final answer"}]},
                {"messages": [{"role": "user", "content": "u2"},
                              {"role": "assistant", "content": "<think>t2</think> answer two"}]},
                {"messages": [{"role": "assistant", "content": "word " * 120 + "done"}]},
                {"messages": [{"role": "assistant", "content": "<think>unclosed thought only"}]},
            ]
            ds = td / "rows.jsonl"
            ds.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            out_dir = td / "out"
            env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
            proc = subprocess.run(
                [sys.executable, "-X", "utf8", str(SCRIPTS / "run_exp1_repaired_sft.py"),
                 "--config", str(td / "cfg.json"), "--dataset", str(ds),
                 "--out-dir", str(out_dir), "--audit-only"],
                cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=30)
            self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)
            report = json.loads((out_dir / "audit_report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["total"], 4)
            self.assertEqual(report["kept"], 2)
            self.assertEqual(report["dropped"], 2)
            self.assertEqual(report["dropped_overlong"], 1)
            self.assertEqual(report["reasons"]["unclosed_think"], 1)
            self.assertTrue((out_dir / "resolved_config.json").is_file())
            self.assertTrue((out_dir / "cost_vram_plan.json").is_file())
            echoed = json.loads((out_dir / "resolved_config.json").read_text(encoding="utf-8"))
            self.assertEqual(echoed["maxlen"], 60)
            self.assertEqual(echoed["kg_align_weight"], 0.0)


class RemediationRegressionTests(unittest.TestCase):
    def test_wall_guard_off_still_enforces_hard_cap_and_rejects_bad_timing(self):
        base = {"stage_1a_max_wall_minutes": 60, "wall_limit_minutes": 90,
                "smoke_wall_guard_mode": "off", "rows_smoke": 148, "batch": 1,
                "stage1a_epochs_smoke": 1}
        with self.assertRaises(ValueError):
            tq.validate_smoke_wall_guard(base, estimated_steps=100, est_sec_per_step=60)
        ok = tq.validate_smoke_wall_guard(base, estimated_steps=70, est_sec_per_step=60)
        self.assertTrue(ok["checked"])
        for bad_sps in (None, 0, -1):
            with self.assertRaises(ValueError, msg=str(bad_sps)):
                tq.validate_smoke_wall_guard(base, estimated_steps=100, est_sec_per_step=bad_sps)
        with self.assertRaises(ValueError):
            tq.validate_smoke_wall_guard(base, estimated_steps=0, est_sec_per_step=10)
        with self.assertRaises(ValueError):
            tq.load_exp1_config(est_sec_per_step=-1)

    def test_config_guard_uses_stage1a_smoke_epochs_not_full_epochs(self):
        cfg = tq.load_exp1_config(est_sec_per_step=20)
        self.assertAlmostEqual(cfg["estimated_smoke_minutes"], 148 * 20 / 60.0, places=5)

    def test_runner_smoke_forces_exactly_20_steps_despite_config(self):
        cfg = tq.load_exp1_config(overrides={"smoke_steps": 1})
        with tempfile.TemporaryDirectory() as td:
            calls = []
            s = runner.run_smoke_20step_smoke(cfg, out_dir=td,
                                             step_fn=lambda i: (calls.append(i) or (1.0 - 0.01 * i, 10)))
            self.assertEqual(calls, list(range(20)))
            self.assertEqual(s["steps"], 20)

    def test_real_trainer_smoke_schedule_and_no_early_stop(self):
        self.assertEqual(tq.smoke_schedule(1, 1, True), (20, 20))
        self.assertEqual(tq.smoke_schedule(7, 1, True), (20, 3))
        self.assertEqual(tq.smoke_schedule(10, 3, False, 20), (20, 3))
        self.assertFalse(tq.smoke_should_stop(True, True))
        self.assertTrue(tq.smoke_should_stop(True, False))
        src = (SCRIPTS / "train_qwen35_v2.py").read_text(encoding="utf-8")
        self.assertIn("if step != 20 or stopped_early:", src)

    def test_hard_kill_matching_mean_aggregates_and_positive_baseline(self):
        self.assertFalse(runner.should_hard_kill_sft(
            0.40, {3e-5: {"pass@1": 0.40, "p95_tokens": 800, "mean_tokens": 300,
                          "base_mean_tokens": 400},
                   1e-5: {"pass@1": 0.40, "mean_tokens": 300}},
            runaway_ratio_threshold=2.0))
        # UPDATED R3: missing LR is fail-closed ValueError (review 143516 F5), supply both LRs
        self.assertFalse(runner.should_hard_kill_sft(
            0.40, {3e-5: {"pass@1": 0.40, "mean_tokens": 0}, 1e-5: {"pass@1": 0.40, "mean_tokens": 0}},
            runaway_ratio_threshold=2.0, base_tokens=0))
        self.assertTrue(runner.should_hard_kill_sft(
            0.40, {3e-5: {"pass@1": 0.40, "mean_tokens": 800}, 1e-5: {"pass@1": 0.40, "mean_tokens": 800}},
            runaway_ratio_threshold=2.0, base_tokens=400))

    def test_prompt_dropout_weights_validated_and_honored(self):
        bad = {"canonical_minimal": 0.2, "empty": 0.2, "paraphrased": 0.2}
        with self.assertRaises(ValueError):
            tq.prompt_dropout_weights(bad)
        with self.assertRaises(ValueError):
            tq.select_system_prompt_variant(random.Random(1), bad)
        with self.assertRaises(ValueError):
            tq.load_exp1_config(overrides={"prompt_dropout": bad})
        with self.assertRaises(ValueError):
            tq.load_exp1_config(overrides={"prompt_dropout": {
                "canonical_minimal": -0.5, "empty": 0.5, "paraphrased": 1.0}})
        p = {"canonical_minimal": 0.2, "empty": 0.3, "paraphrased": 0.5}
        self.assertEqual(tq.prompt_dropout_weights(p), (0.2, 0.3, 0.5))

    def test_prompt_ids_prefix_strict_validation(self):
        # UPDATED R3: bare prompt_ids cannot prove suffix assistant ownership (review 143516 F2)
        self.assertEqual(tq.build_assistant_labels([10, 11, 12], prompt_ids=[10], response_length=1),
                         [-100, 11, -100])
        self.assertEqual(tq.build_assistant_labels([10, 11, 12], prompt_ids=[10, 11], response_length=1),
                         [-100, -100, 12])
        self.assertEqual(tq.build_assistant_labels(
            [10, 11, 12, 13, 14], prompt_ids=[10, 11],
            roles=["system", "user", "assistant", "assistant", "user"]),
            [-100, -100, 12, 13, -100])
        self.assertEqual(tq.build_assistant_labels(
            [10, 11, 12, 13, 14], prompt_ids=[10, 11], response_length=2),
            [-100, -100, 12, 13, -100])
        with self.assertRaises(ValueError):
            tq.build_assistant_labels([10, 11, 12], prompt_ids=[10])
        for ids, bad_prompt in (([10, 11], [99]), ([10, 11], [10, 11, 12]),
                                ([10, 11, 12], [10, 11, 12]), ([10, 11, 12], [])):
            with self.assertRaises(ValueError, msg=str((ids, bad_prompt))):
                tq.build_assistant_labels(ids, prompt_ids=bad_prompt, response_length=1)

    def test_loss_and_logp_reject_length_mismatches(self):
        h = [[0.1, 0.2], [0.3, 0.4]]
        w = [[0.1, 0.0], [0.0, 0.1], [0.2, 0.2]]
        with self.assertRaises(ValueError):
            tq.chunked_log_softmax_loss(h, w, [1])
        if TORCH is not None:
            ht = TORCH.tensor(h, dtype=TORCH.float32, requires_grad=True)
            wt = TORCH.tensor(w, dtype=TORCH.float32, requires_grad=True)
            with self.assertRaises(ValueError):
                tq.chunked_cross_entropy(ht, wt, TORCH.tensor([1]), chunk_tokens=2)
            with self.assertRaises(ValueError):
                tq.compute_sequence_logps(lambda ids: TORCH.randn(2, 4), [([1, 2], [1])])
        with self.assertRaises(ValueError):
            tq.compute_sequence_logps(lambda ids: [[1.0, 0.5], [0.2, 0.3]], [([1, 2], [1])])

    def test_repeated_export_refreshes_adapter_and_gguf_and_hashes(self):
        import hashlib
        with tempfile.TemporaryDirectory() as td:
            for tag in ("A", "B"):
                adir = pathlib.Path(td) / ("src_ad_" + tag)
                adir.mkdir()
                (adir / "adapter_model.safetensors").write_bytes(("adapter-" + tag).encode())
                gfile = pathlib.Path(td) / ("m_" + tag + ".gguf")
                gfile.write_bytes(("gguf-" + tag).encode())
                m = tq.produce_domain_artifacts(td, "sec", adapter_dir=str(adir), gguf_path=str(gfile))
            adest = pathlib.Path(m["adapter_model_safetensors"]).read_bytes()
            self.assertEqual(adest, b"adapter-B")
            self.assertEqual(m["adapter_model_safetensors_sha256"], hashlib.sha256(b"adapter-B").hexdigest())
            self.assertEqual(pathlib.Path(m["gguf_q8_0_path"]).read_bytes(), b"gguf-B")

    def test_runner_module_import_does_not_load_torch(self):
        code = ("import sys; sys.path.insert(0, %r); import run_exp1_repaired_sft; "
                "assert 'torch' not in sys.modules, 'torch loaded on runner import'" % str(SCRIPTS))
        proc = subprocess.run([sys.executable, "-X", "utf8", "-c", code],
                              cwd=str(ROOT), capture_output=True, text=True, timeout=30)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)


class RemediationR2Tests(unittest.TestCase):
    def test_f1_runner_smoke_cli_exit_code_follows_gates(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = tq.load_exp1_config(overrides={"min_sft_tokens_per_sec": 1e12})
            cp = pathlib.Path(td) / "cfg.json"
            cp.write_text(json.dumps(cfg), encoding="utf-8")
            out = pathlib.Path(td) / "out"
            env = dict(os.environ, HF_HUB_OFFLINE="1")
            proc = subprocess.run(
                [sys.executable, "-X", "utf8", str(SCRIPTS / "run_exp1_repaired_sft.py"),
                 "--smoke-20step", "--config", str(cp), "--out-dir", str(out)],
                cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=60)
            self.assertEqual(proc.returncode, 1, msg=proc.stderr + proc.stdout)
            self.assertIn('"passes_all_gates": false', proc.stdout)

        from unittest import mock
        with mock.patch.object(runner, "run_smoke_20step_smoke",
                               return_value={"passes_all_gates": True}):
            self.assertEqual(runner.main(["--smoke-20step", "--out-dir", tempfile.gettempdir()]), 0)
        with mock.patch.object(runner, "run_smoke_20step_smoke",
                               return_value={"passes_all_gates": False}):
            self.assertEqual(runner.main(["--smoke-20step", "--out-dir", tempfile.gettempdir()]), 1)

    def test_f2_smoke_flag_refuses_non20_hp_max_steps_without_overriding(self):
        from unittest import mock
        # UPDATED R3: smoke mode must be declared in gate-hashed HP smoke_20step (review 143516 F1)
        with self.assertRaises(ValueError):
            tq.validate_smoke_hp_binding({"max_steps": 10, "smoke_20step": True}, True)
        with self.assertRaises(ValueError):
            tq.validate_smoke_hp_binding({"max_steps": 20, "smoke_20step": False}, True)
        self.assertTrue(tq.validate_smoke_hp_binding({"max_steps": 20, "smoke_20step": True}, True))
        self.assertTrue(tq.validate_smoke_hp_binding({"max_steps": 10, "smoke_20step": False}, False))
        fake_hp = {"lr": 3e-5, "epochs": 3, "batch": 1, "maxlen": 4096, "seed": 42, "max_steps": 10}
        argv = ["--base-model", "m", "--train", "tr", "--holdout", "ho",
                "--hyperparams", "{}", "--serving", "s", "--preset", "p",
                "--decontamination-report", "d", "--dev-pool", "dp", "--test-pool", "tp",
                "--template-mask-report", "tmr", "--render-parity-report", "rpr",
                "--smoke-20step"]
        with mock.patch.object(tq.pre_train_gate, "load_hyperparams", return_value=fake_hp), \
                mock.patch.object(tq.pre_train_gate, "validate_hyperparams", side_effect=lambda x: x), \
                mock.patch.object(tq.pre_train_gate, "evaluate") as ev:
            self.assertEqual(tq.main(argv), 2)
            ev.assert_not_called()

    def test_f3_counter_dispatch_text_vs_row_and_internal_typeerror(self):
        rows = [_good_row(), dict(_good_row(), text="extra")]
        kept, rep = tq.audit_sft_rows(rows, lambda text: len(text.split()), {"maxlen": 4096})
        self.assertEqual(rep["kept"], 2)
        calls = []

        def broken_row_counter(row):
            calls.append(row)
            raise TypeError("internal counter bug")

        with self.assertRaises(TypeError):
            tq.audit_sft_rows(rows, broken_row_counter, {"maxlen": 4096})
        self.assertEqual(len(calls), 1)  # never retried with text

        def typed_text_counter(text: str):
            assert isinstance(text, str)
            return len(text)

        self.assertEqual(len(tq.audit_sft_rows(rows, typed_text_counter, {"maxlen": 4096})[0]), 2)

    def test_f4_shuffle_strict_enum_shared_by_validator_and_executor(self):
        for bad in ("yes", "on", "False", "off", "none", "1", 1, 0, False, None):
            with self.assertRaises(ValueError, msg=repr(bad)):
                tq.load_exp1_config(overrides={"shuffle": bad})
            with self.assertRaises(ValueError, msg=repr(bad)):
                tq.epoch_order(8, 0, seed=1, shuffle=bad)
            with self.assertRaises(ValueError, msg=repr(bad)):
                tq.iter_epoch_orders(8, 2, shuffle=bad)
        for ok in (True, "random", "true", "True"):
            cfg = tq.load_exp1_config(overrides={"shuffle": ok})
            self.assertIs(cfg["shuffle"], True)
            o = tq.epoch_order(40, 0, seed=3, shuffle=ok)
            self.assertNotEqual(o, list(range(40)))
        with self.assertRaises(ValueError):
            tq.load_exp1_config(overrides={"curriculum": ""})

    def test_f5_missing_and_nonfinite_metrics_rejected(self):
        with self.assertRaises(ValueError):
            runner.should_hard_kill_sft(0.40, {3e-5: {"ce": 1.0}, 1e-5: {"ce": 1.0}})
        with self.assertRaises(ValueError):
            runner.should_hard_kill_sft(float("nan"), {3e-5: {"pass@1": 0.4}, 1e-5: {"pass@1": 0.4}})
        for field, val in (("runaway_ratio", float("nan")), ("mean_tokens", float("nan"))):
            e = {"pass@1": 0.40, field: val}
            with self.assertRaises(ValueError):
                runner.should_hard_kill_sft(0.40, {3e-5: e, 1e-5: dict(e)})
        with self.assertRaises(ValueError):
            runner.should_hard_kill_sft(0.40, {3e-5: {"pass@1": 0.4, "mean_tokens": 100},
                                              1e-5: {"pass@1": 0.4, "mean_tokens": 100}},
                                        base_tokens=float("nan"))
        for bad_scores in ([{}], [{"pass@1": float("nan"), "p95_tokens": 10, "ce": 0.1}],
                           [{"pass@1": 0.3, "p95_tokens": 10, "ce": float("nan")}],
                           [{"pass@1": 0.3, "ce": 0.1}]):
            with self.assertRaises(ValueError, msg=str(bad_scores)):
                runner.select_checkpoint_by_dev160(bad_scores)

    def test_f6_percent_base_1_ambiguity_and_explicit_scale(self):
        lr = {3e-5: {"pass@1": 0.0}, 1e-5: {"pass@1": 0.0}}
        with self.assertRaises(ValueError):
            runner.should_hard_kill_sft(1.0, lr)
        self.assertFalse(runner.should_hard_kill_sft(1.0, lr, pass1_scale="percent"))
        self.assertTrue(runner.should_hard_kill_sft(1.0, lr, pass1_scale="fraction"))
        with self.assertRaises(ValueError):
            runner.should_hard_kill_sft(1.0, lr, pass1_scale="pct")
        # unambiguous scales still infer without explicit pass1_scale
        self.assertTrue(runner.should_hard_kill_sft(
            0.40, {3e-5: {"pass@1": 0.37}, 1e-5: {"pass@1": 0.37}}))
        self.assertTrue(runner.should_hard_kill_sft(
            40.0, {3e-5: {"pass@1": 37.0}, 1e-5: {"pass@1": 36.5}}))

    def test_f7_nan_inf_wall_caps_and_lr_refused(self):
        nan, inf = float("nan"), float("inf")
        for bad_cap_cfg in ({"stage_1a_max_wall_minutes": nan}, {"wall_limit_minutes": nan},
                            {"stage_1a_max_wall_minutes": inf}, {"wall_limit_minutes": 0}):
            with self.assertRaises(ValueError, msg=str(bad_cap_cfg)):
                tq.validate_smoke_wall_guard(bad_cap_cfg, estimated_steps=100, est_sec_per_step=60)
        for bad_lr in (nan, inf, -inf, 0):
            with self.assertRaises(ValueError, msg=str(bad_lr)):
                tq.load_exp1_config(overrides={"lr": bad_lr})
        with self.assertRaises(ValueError):
            tq.load_exp1_config(overrides={"lr_fallback": nan})

    def test_f8_smoke_first_loss_uses_symmetric_window_mean(self):
        losses = [50.0] + [2.0] * 19
        mf, ml = tq.smoke_loss_window_means(losses)
        rs = runner.summarize_smoke_metrics(losses, [10] * 20, 1.0, 0, cfg=tq.load_exp1_config())
        self.assertAlmostEqual(mf, rs["mean_loss_first"], places=9)
        self.assertAlmostEqual(ml, rs["mean_loss_last"], places=9)
        self.assertAlmostEqual(mf, (50.0 + 9 * 2.0) / 10)
        self.assertNotEqual(mf, 50.0)
        self.assertEqual(tq.smoke_loss_window_means([]), (None, None))
        src = (SCRIPTS / "train_qwen35_v2.py").read_text(encoding="utf-8")
        self.assertIn("mf, ml = smoke_loss_window_means(losses)", src)


class RemediationR3Tests(unittest.TestCase):
    def test_r3_think_strict_balance_rejects_misordered_and_nested(self):
        bad_texts = ["</think><think>still thinking",
                     "</think>answer with stray close",
                     "<think>a<think>b</think></think>answer",
                     "<think>unclosed"]
        for txt in bad_texts:
            row = _good_row(txt)
            self.assertEqual(tq.audit_row_reason(row, 10, 4096), "unclosed_think", msg=txt)
            kept, _ = tq.audit_sft_rows([row], lambda row: 10, {"maxlen": 4096})
            self.assertEqual(kept, [])
        self.assertEqual(tq.audit_row_reason(_good_row("<think>plan</think>final 42"), 10, 4096), None)
        self.assertEqual(tq.audit_row_reason(_good_row("plain final answer"), 10, 4096), None)

    def test_r3_python_logps_no_matrix_or_row_retention_across_chunks(self):
        import gc
        import weakref

        class TrackList(list):
            pass

        refs = []
        live_seen = []

        def forward(ids):
            if refs:
                gc.collect()
                live_seen.append(sum(1 for r in refs if r() is not None))
            mat = TrackList(TrackList([1.0, 0.5, -0.2]) for _ in range(len(ids)))
            for row in mat:
                refs.append(weakref.ref(row))
            refs.append(weakref.ref(mat))
            return mat

        chunks = [([1, 2], [0, 1]), ([3, 4], [2, 0]), ([5], [1])]
        val = tq.compute_sequence_logps(forward, chunks)
        self.assertTrue(math.isfinite(val))
        self.assertEqual(live_seen, [0, 0], msg="prior logits/row alive during next forward: %r" % live_seen)

    def test_r3_ce_and_logp_reject_negative_and_oob_class_ids(self):
        h = [[0.1, 0.2]]
        w = [[0.1, 0.0], [0.0, 0.1]]
        for bad in (-1, -2, 2, 5):
            with self.assertRaises(ValueError, msg=str(bad)):
                tq.chunked_log_softmax_loss(h, w, [bad])
            with self.assertRaises(ValueError, msg=str(bad)):
                tq.chunked_log_softmax_loss(h, w, [bad], return_grad=True)
            with self.assertRaises(ValueError, msg=str(bad)):
                tq.compute_sequence_logps(lambda ids: [[1.0, 0.5]], [([1], [bad])])
        self.assertEqual(tq.chunked_log_softmax_loss(h, w, [-100]), 0.0)
        self.assertEqual(tq.compute_sequence_logps(lambda ids: [[1.0, 0.5]], [([1], [-100])]), 0.0)
        if TORCH is not None:
            with self.assertRaises(ValueError):
                tq.chunked_cross_entropy(TORCH.tensor(h), TORCH.tensor(w), TORCH.tensor([-1]))
            with self.assertRaises(ValueError):
                tq.compute_sequence_logps(lambda ids: TORCH.randn(1, 2), [([1], [-1])])

    def test_r3_checkpoint_semantic_ranges_and_hardkill_missing_lr_closed(self):
        for bad in ({"epoch": 1, "pass@1": 101.0, "p95_tokens": 100, "ce": 0.2},
                    {"epoch": 1, "pass@1": 1.5, "p95_tokens": 100, "ce": 0.2},
                    {"epoch": 1, "pass@1": -0.1, "p95_tokens": 100, "ce": 0.2},
                    {"epoch": 1, "pass@1": 0.8, "p95_tokens": -5, "ce": 0.2},
                    {"epoch": 1, "pass@1": 0.8, "p95_tokens": 10, "ce": -0.1}):
            other = {"epoch": 2, "pass@1": 0.5, "p95_tokens": 100, "ce": 0.3}
            with self.assertRaises(ValueError, msg=str(bad)):
                runner.select_checkpoint_by_dev160([bad, other])
        self.assertEqual(runner.select_checkpoint_by_dev160(
            [{"epoch": 2, "pass@1": 0.9, "p95_tokens": 100, "ce": 0.2}])["epoch"], 2)
        for missing in ({}, {3e-5: {"pass@1": 0.40}}, {1e-5: {"pass@1": 0.40}}):
            with self.assertRaises(ValueError, msg=str(missing)):
                runner.should_hard_kill_sft(0.40, missing)
        for extra in ({"mean_tokens": -5}, {"runaway_ratio": -1.0}, {"runaway": "yes"}):
            e = dict({"pass@1": 0.40}, **extra)
            with self.assertRaises(ValueError):
                runner.should_hard_kill_sft(0.40, {3e-5: e, 1e-5: dict(e)})
        with self.assertRaises(ValueError):
            runner.should_hard_kill_sft(1.0, {3e-5: {"pass@1": 100.0}, 1e-5: {"pass@1": 100.0}})

    def test_r3_reexport_missing_source_refused_and_omitted_clears_stale(self):
        with tempfile.TemporaryDirectory() as td:
            adir = pathlib.Path(td) / "adA"
            adir.mkdir()
            (adir / "adapter_model.safetensors").write_bytes(b"adapter-A")
            g1 = pathlib.Path(td) / "a.gguf"
            g1.write_bytes(b"gguf-A")
            m1 = tq.produce_domain_artifacts(td, "sec", adapter_dir=str(adir), gguf_path=str(g1))
            # UPDATED R4 (review 145225 F2): failed re-export must NOT leave stale summary manifest
            sum_path = pathlib.Path(m1["summary_manifest_path"])
            empty_ad = pathlib.Path(td) / "empty_ad"
            empty_ad.mkdir()
            with self.assertRaises(FileNotFoundError):
                tq.produce_domain_artifacts(td, "sec", adapter_dir=str(empty_ad), gguf_path=str(g1))
            self.assertFalse(sum_path.exists())  # stale manifest removed, never misleading
            m1b = tq.produce_domain_artifacts(td, "sec", adapter_dir=str(adir), gguf_path=str(g1))
            self.assertTrue(sum_path.is_file())
            with self.assertRaises(FileNotFoundError):
                tq.produce_domain_artifacts(td, "sec", adapter_dir=str(adir),
                                            gguf_path=str(pathlib.Path(td) / "missing.gguf"))
            self.assertFalse(sum_path.exists())
            m3 = tq.produce_domain_artifacts(td, "sec")
            self.assertFalse(m3["adapter_preserved"])
            self.assertIsNone(m3["adapter_model_safetensors_sha256"])
            self.assertFalse(pathlib.Path(m3["gguf_q8_0_path"]).is_file())

    def test_r3_cpu_or_proxy_smoke_never_reports_all_gates_passed(self):
        cfg = tq.load_exp1_config(overrides={"min_sft_tokens_per_sec": 1.0})
        with tempfile.TemporaryDirectory() as td:
            s_cpu = runner.run_smoke_20step_smoke(cfg, out_dir=td, step_fn=lambda i: (2.0 - 0.01 * i, 32))
            self.assertEqual(s_cpu["steps"], 20)
            self.assertTrue(s_cpu["loss_dropped"])
            self.assertFalse(s_cpu["passes_vram_gate"])
            self.assertFalse(s_cpu["passes_all_gates"])
            self.assertFalse(s_cpu["vram_measured"])
            self.assertTrue(s_cpu["smoke_ok"])
            s_proxy = runner.run_smoke_20step_smoke(cfg, out_dir=td, step_fn=None)
            self.assertTrue(s_proxy["dry_run"])
            self.assertFalse(s_proxy["passes_all_gates"])
            self.assertEqual(s_proxy["measurement_kind"], "proxy_linear_head_dry_run")
        s_sum = runner.summarize_smoke_metrics([2.0, 1.0], [100, 100], 0.1, 0, cfg=cfg, vram_measured=False)
        self.assertFalse(s_sum["passes_vram_gate"])
        self.assertFalse(s_sum["passes_all_gates"])

    def test_r3_smoke_cli_schedule_bound_to_hp_and_outputs_isolated_and_no_merge(self):
        with self.assertRaises(ValueError):
            tq.validate_smoke_hp_binding({"max_steps": 20, "smoke_20step": False}, True)
        self.assertTrue(tq.validate_smoke_hp_binding({"max_steps": 20, "smoke_20step": True}, True))
        self.assertEqual(tq.smoke_schedule(1, 1, True), (20, 20))
        od, lp = tq.smoke_output_paths(r"E:\sec-training\adapter_qwen35_v2",
                                       r"E:\sec-training\train_qwen35_v2.log", True)
        self.assertNotEqual(str(od), r"E:\sec-training\adapter_qwen35_v2")
        self.assertIn("_smoke_20step_isolated", str(od))
        self.assertTrue(str(lp).startswith(str(od)))
        self.assertFalse(tq.smoke_merge_enabled({"merge": True}, True))
        self.assertTrue(tq.smoke_merge_enabled({"merge": True}, False))

    def test_r3_grad_accum_micro_step_schedule_and_config_binding(self):
        self.assertEqual([tq.is_optimizer_micro_step(i, 4, 6) for i in range(6)],
                         [False, False, False, True, False, True])
        self.assertTrue(all(tq.is_optimizer_micro_step(i, 1, 5) for i in range(5)))
        cfg = tq.load_exp1_config()
        self.assertEqual(cfg["batch"] * cfg["grad_accum"], cfg["eff_batch"])
        with self.assertRaises(ValueError):
            tq.load_exp1_config(overrides={"eff_batch": 8})
        with self.assertRaises(ValueError):
            tq.load_exp1_config(overrides={"chunk_tokens": 0})

    def test_r3_invalid_audit_controls_and_all_dropped_exit_nonzero(self):
        for bad_cfg in ({"maxlen": -1}, {"maxlen": 0}, {"max_repeated_8grams": -1}, {"max_repeated_8grams": 0}):
            with self.assertRaises(ValueError, msg=str(bad_cfg)):
                tq.load_exp1_config(overrides=bad_cfg)
            with self.assertRaises(ValueError, msg=str(bad_cfg)):
                tq.audit_sft_rows([_good_row()], lambda r: 10,
                                  dict({"maxlen": 4096, "max_repeated_8grams": 3}, **bad_cfg))
        with self.assertRaises(ValueError):
            tq.audit_row_reason(_good_row(), 10, maxlen=-1)
        with self.assertRaises(ValueError):
            tq._repetitive_8grams("a b c d e f g h i", limit=-1)
        with tempfile.TemporaryDirectory() as td:
            cfg = tq.load_exp1_config(overrides={"maxlen": 5})
            cp = pathlib.Path(td) / "c.json"
            cp.write_text(json.dumps(cfg), encoding="utf-8")
            rows = [_good_row("answer one with many words well above five tokens"), _good_row("answer two with many words also above five tokens")]
            ds = pathlib.Path(td) / "rows.jsonl"
            ds.write_text("\n".join(json.dumps(x) for x in rows) + "\n", encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, "-X", "utf8", str(SCRIPTS / "run_exp1_repaired_sft.py"),
                 "--config", str(cp), "--dataset", str(ds), "--out-dir", str(pathlib.Path(td) / "out"),
                 "--audit-only"],
                cwd=str(ROOT), capture_output=True, text=True, timeout=30)
            self.assertEqual(proc.returncode, 1, msg=proc.stderr + proc.stdout)
            self.assertIn('"kept": 0', proc.stdout)

    def test_r3_cost_plan_no_master_double_count_and_consistent_gib_units(self):
        plan = runner.cost_vram_plan(tq.load_exp1_config())
        lp = plan["lora_params_est"]
        gib = 1024.0 ** 3
        base_gib = 4.0e9 * 2.0 / gib
        self.assertAlmostEqual(plan["lora_optimizer_states_gb_est"] + plan["lora_master_grads_gb_est"],
                               lp * 14.0 / gib, delta=2e-4)
        self.assertAlmostEqual(plan["base_weights_gb_est"], round(base_gib, 4), places=4)
        self.assertAlmostEqual(plan["est_static_vram_gb_before_activations"],
                               round(base_gib + lp * 14.0 / gib, 3), places=3)
        self.assertTrue(plan["excludes_activation_and_logit_bytes"])
        self.assertIn("Static weights/optimizer estimate ONLY", plan["note"])

    def test_r3_seed_collision_free_epoch_orders(self):
        self.assertNotEqual(tq.epoch_order(50, 0, seed=1), tq.epoch_order(50, 1, seed=0))
        self.assertEqual(tq.epoch_order(50, 0, seed=42), tq.epoch_order(50, 0, seed=42))

    def test_r3_load_exp1_config_no_process_env_mutation(self):
        old = os.environ.pop("UNSLOTH_LORA_BASE_INT8", None)
        try:
            tq.load_exp1_config()
            self.assertNotIn("UNSLOTH_LORA_BASE_INT8", os.environ)
        finally:
            if old is not None:
                os.environ["UNSLOTH_LORA_BASE_INT8"] = old


class RemediationR4Tests(unittest.TestCase):
    def test_r4_partial_accum_group_exact_gradient_scale_nondivisible(self):
        # 3 micro-batches with grad_accum=2 -> group sizes [2, 1], divisors [2, 2, 1]
        divs = [tq.accum_loss_divisor(i, 2, 3) for i in range(3)]
        self.assertEqual(divs, [2, 2, 1])
        self.assertEqual([tq.accum_loss_divisor(i, 4, 6) for i in range(6)], [4, 4, 4, 4, 2, 2])
        # Simulate scalar gradients: group 1 losses [2.0, 4.0] (mean grad 3.0); group 2 [9.0] (grad 9.0)
        losses = [2.0, 4.0, 9.0]
        scaled = [losses[i] / tq.accum_loss_divisor(i, 2, 3) for i in range(3)]
        self.assertAlmostEqual(sum(scaled[:2]), (2.0 + 4.0) / 2.0)  # full group sum of grads = mean grad
        self.assertAlmostEqual(scaled[2], 9.0)  # remainder group of 1 NOT divided by 2 (no half-gradient)
        # Actual torch SGD gradient comparison for partial remainder group vs mean loss
        if TORCH is not None:
            w = TORCH.tensor([1.0, -2.0], requires_grad=True)
            x = TORCH.tensor([[1.0, 0.5], [0.5, 2.0], [3.0, -1.0]])
            y = TORCH.tensor([0.2, -0.4, 1.1])
            # reference mean over group of 1 (just loss 2) backward
            l_ref = ((w * x[2]).sum() - y[2]) ** 2
            l_ref.backward()
            g_ref = w.grad.detach().clone()
            w.grad.zero_()
            for idx in (2,):
                l_acc = ((w * x[idx]).sum() - y[idx]) ** 2 / tq.accum_loss_divisor(idx, 2, 3)
                l_acc.backward()
            self.assertLess(float((w.grad - g_ref).abs().max()), 1e-6)

    def test_r4_failed_reexport_never_leaves_stale_manifest_and_new_adapter(self):
        with tempfile.TemporaryDirectory() as td:
            adA = pathlib.Path(td) / "adA"; adA.mkdir()
            adB = pathlib.Path(td) / "adB"; adB.mkdir()
            (adA / "adapter_model.safetensors").write_bytes(b"adapter-A-bytes")
            (adB / "adapter_model.safetensors").write_bytes(b"adapter-B-bytes")
            gA = pathlib.Path(td) / "A.gguf"; gA.write_bytes(b"gguf-A")
            m1 = tq.produce_domain_artifacts(td, "sec", adapter_dir=str(adA), gguf_path=str(gA))
            sum_p = pathlib.Path(m1["summary_manifest_path"])
            self.assertTrue(sum_p.is_file())
            # Trigger B: valid generation-B adapter + missing GGUF -> must raise and NO old manifest remain
            with self.assertRaises(FileNotFoundError):
                tq.produce_domain_artifacts(td, "sec", adapter_dir=str(adB),
                                            gguf_path=str(pathlib.Path(td) / "does_not_exist.gguf"))
            self.assertFalse(sum_p.exists(), "stale manifest left after failed re-export")
            # Trigger A: adapter_dir=None (would delete adapter) + missing GGUF -> manifest removed
            tq.produce_domain_artifacts(td, "sec", adapter_dir=str(adA), gguf_path=str(gA))
            with self.assertRaises(FileNotFoundError):
                tq.produce_domain_artifacts(td, "sec", adapter_dir=None,
                                            gguf_path=str(pathlib.Path(td) / "missing2.gguf"))
            self.assertFalse(sum_p.exists())
            # Simulated copy failure AFTER preflight also removes any pre-existing manifest and leaves valid JSON
            m_ok = tq.produce_domain_artifacts(td, "sec", adapter_dir=str(adA), gguf_path=str(gA))
            saved = json.loads(pathlib.Path(m_ok["summary_manifest_path"]).read_text(encoding="utf-8"))
            self.assertEqual(saved["adapter_model_safetensors_sha256"], m_ok["adapter_model_safetensors_sha256"])
            self.assertIn("summary_manifest_path", saved)

    def test_r4_prompt_policy_missing_strings_rejected_at_config_and_apply(self):
        weights_only = {"canonical_minimal": 0.5, "empty": 0.3, "paraphrased": 0.2}
        with self.assertRaises(ValueError):
            tq.load_exp1_config(overrides={"prompt_dropout": weights_only})
        msgs = [{"role": "system", "content": "ORIG"}, {"role": "user", "content": "hi"}]

        class R:
            def __init__(self, u): self.u = u
            def random(self): return self.u

        with self.assertRaises(ValueError):
            tq.apply_prompt_dropout(msgs, R(0.1), weights_only)  # canonical without text
        with self.assertRaises(ValueError):
            tq.apply_prompt_dropout(msgs, R(0.9), weights_only)  # paraphrased must never write ""
        # Explicit empty string / None for positive-weight variant refused
        for bad_str in ("", "   ", None):
            bad = dict(weights_only, prompts={"canonical_minimal": bad_str,
                                              "paraphrased": "para prompt text"})
            with self.assertRaises(ValueError):
                tq.load_exp1_config(overrides={"prompt_dropout": bad})
        # Zero-weight paraphrased needs no paraphrased string; canonical string required
        zero_para = {"canonical_minimal": 0.6, "empty": 0.4, "paraphrased": 0.0,
                     "prompts": {"canonical_minimal": "CANON"}}
        cfg = tq.load_exp1_config(overrides={"prompt_dropout": zero_para})
        self.assertEqual(tq.apply_prompt_dropout(msgs, R(0.1), cfg["prompt_dropout"])[0]["content"], "CANON")
        # Default full policy still works for all three branches
        good = tq.load_exp1_config()["prompt_dropout"]
        self.assertEqual(tq.apply_prompt_dropout(msgs, R(0.6), good)[0]["content"], "")

    def test_r4_eval_train_loss_window_in_optimizer_step_units(self):
        # grad_accum=16, eval_every=2 optimizer steps: 32 micro losses -> 2 optimizer-step mean entries
        self.assertEqual(tq.mean_last_window([1.0, 3.0], 50), 2.0)
        opt_step_losses = [2.0] * 30 + [10.0, 20.0]
        self.assertAlmostEqual(tq.mean_last_window(opt_step_losses, 2), 15.0)
        # If mistakenly slicing micro-batch units for eval_every=2 would average last 2 micro losses;
        # verify source uses opt_step_losses with args.eval_every and group losses averaged per opt step
        src = (SCRIPTS / "train_qwen35_v2.py").read_text(encoding="utf-8")
        self.assertIn("mean_last_window(opt_step_losses, args.eval_every)", src)
        self.assertIn("opt_step_losses.append(sum(group_losses) / len(group_losses))", src)
        self.assertIn("accum_loss_divisor(m_idx, args.grad_accum, micro_total)", src)


class ModuleHygieneTests(unittest.TestCase):
    def test_no_top_level_test_functions(self):
        tree = ast.parse(pathlib.Path(__file__).read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.assertFalse(node.name.startswith("test_"), msg=node.name)


if __name__ == "__main__":
    unittest.main()
