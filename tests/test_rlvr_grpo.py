import ast
import copy
import json
import math
import pathlib
import subprocess
import sys
import time
import unittest

try:
    import torch
except ModuleNotFoundError as _exc:
    if _exc.name != "torch":
        raise
    torch = None

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import train_rlvr_grpo as trainer  # noqa: E402
from ops import rlvr_rewards as rr  # noqa: E402


def make_trace(think_closed=True, final_answer="answer", token_count=1024, text="clean output tokens"):
    return {
        "think_closed": think_closed,
        "final_answer": final_answer,
        "token_count": token_count,
        "text": text,
    }


class TestRLVRConfigAndBand(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = trainer.load_config()

    def test_config_defaults_and_g47_reward_weights(self):
        self.assertEqual(self.config["difficulty_band"], {"lower": 0.1, "upper": 0.8})
        self.assertEqual(self.config["group_size"], 8)
        self.assertAlmostEqual(self.config["max_kl_per_token"], 0.10)
        self.assertAlmostEqual(self.config["clip_eps"], 0.2)
        self.assertAlmostEqual(self.config["advantage_epsilon"], 1e-6)
        trainer.validate_config(self.config)
        trace = make_trace(token_count=100)
        r_default = rr.composite_reward(trace, 0, self.config)
        self.assertAlmostEqual(r_default, 0.05)
        modified = copy.deepcopy(self.config)
        modified["reward"]["format_bonus"] = 0.25
        self.assertAlmostEqual(rr.composite_reward(trace, 0, modified), 0.25)
        bad = copy.deepcopy(self.config)
        bad["difficulty_band"] = {"lower": 0.8, "upper": 0.1}
        with self.assertRaises(ValueError):
            trainer.validate_config(bad)

    def test_difficulty_band_strict_boundaries(self):
        rates = [0.0, 0.1, 0.10001, 0.45, 0.79999, 0.8, 1.0]
        prompts = [{"id": i, "pass_rate": r} for i, r in enumerate(rates)]
        kept = rr.select_difficulty_band(prompts, self.config)
        self.assertEqual([p["pass_rate"] for p in kept], [0.10001, 0.45, 0.79999])

    def test_zero_variance_group_filter(self):
        groups = [[0.2, 0.2, 0.2], [-1.0, 0.05, 0.9], [0.7, 0.7]]
        self.assertEqual(rr.filter_zero_variance_groups(groups, self.config), [[-1.0, 0.05, 0.9]])
        cfg = copy.deepcopy(self.config)
        cfg["drop_zero_variance"] = False
        self.assertEqual(rr.filter_zero_variance_groups(groups, cfg), groups)

    def test_vram_safety_gate_accept_and_refuse(self):
        self.assertTrue(trainer.check_vram_safety(self.config, 16, 8192)["allowed"])
        refused = trainer.check_vram_safety(self.config, 16, 16384)
        self.assertFalse(refused["allowed"])
        chunked = copy.deepcopy(self.config)
        chunked["chunked_ce"] = True
        self.assertTrue(trainer.check_vram_safety(chunked, 16, 16384)["allowed"])
        self.assertTrue(trainer.check_vram_safety(self.config, 24, 16384)["allowed"])


class TestCompositeReward(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = trainer.load_config()

    def test_exact_formula_and_six_orderings(self):
        rc = self.config["reward"]
        shortest_right = rr.composite_reward(make_trace(token_count=1024), 1, self.config)
        longest_right = rr.composite_reward(make_trace(token_count=8192), 1, self.config)
        shortest_wrong = rr.composite_reward(make_trace(token_count=1024), 0, self.config)
        long_wrong = rr.composite_reward(make_trace(token_count=8192), 0, self.config)
        very_long_wrong = rr.composite_reward(make_trace(token_count=32768), 0, self.config)
        loop_text = " ".join(["a", "b", "c", "d", "e", "f", "g", "h"] * 4)
        loop = rr.composite_reward(make_trace(token_count=32, text=loop_text), 1, self.config)
        empty_final = rr.composite_reward(make_trace(final_answer="   "), 1, self.config)
        unclosed = rr.composite_reward(make_trace(think_closed=False), 1, self.config)

        self.assertAlmostEqual(shortest_right, 1.05)
        self.assertGreaterEqual(longest_right, 0.85)
        self.assertAlmostEqual(shortest_wrong, 0.05)
        self.assertEqual(loop, -1.0)
        self.assertEqual(empty_final, -1.0)
        self.assertEqual(unclosed, -1.0)

        self.assertGreater(shortest_right, longest_right)
        self.assertGreater(longest_right, shortest_wrong)
        self.assertGreater(shortest_wrong, long_wrong)
        self.assertGreater(long_wrong, loop)
        self.assertGreater(shortest_wrong, loop)
        self.assertGreater(long_wrong, empty_final)
        self.assertGreater(long_wrong, unclosed)
        self.assertEqual(empty_final, rc["hard_floor"])
        self.assertEqual(unclosed, rc["hard_floor"])

        expected_right = max(rc["pass_floor"], 1.0 + rc["format_bonus"] - rc["pass_len_penalty"]
                             * max(0.0, (8192 - rc["pass_len_threshold"]) / rc["pass_len_scale"]))
        self.assertAlmostEqual(longest_right, expected_right)
        expected_wrong = max(rc["wrong_floor"], rc["format_bonus"]
                             - rc["wrong_len_penalty"]
                             * max(0.0, (8192 - rc["wrong_len_threshold"]) / rc["wrong_len_scale"]))
        self.assertAlmostEqual(long_wrong, expected_wrong)
        self.assertAlmostEqual(very_long_wrong, rc["wrong_floor"])

        runaway_correct = rr.composite_reward(make_trace(token_count=32768), 1, self.config)
        self.assertGreater(shortest_right, shortest_wrong)
        self.assertGreater(shortest_right, runaway_correct)
        self.assertGreater(shortest_right, -1.0)
        self.assertEqual(runaway_correct, rc["pass_floor"])

    def test_ngram_loop_threshold_from_config(self):
        three_repeats = " ".join(["w1", "w2", "w3", "w4", "w5", "w6", "w7", "w8"] * 3)
        self.assertFalse(rr.detect_ngram_loop(three_repeats, self.config))
        four_repeats = three_repeats + " w1 w2 w3 w4 w5 w6 w7 w8"
        self.assertTrue(rr.detect_ngram_loop(four_repeats, self.config))


class TestGRPOAndKL(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = trainer.load_config()

    def test_kl_guard_and_early_stop(self):
        ok = rr.kl_guard(0.05, self.config)
        self.assertFalse(ok["should_stop"])
        self.assertFalse(ok["abort"])
        self.assertFalse(trainer.should_stop_training(0.05, self.config))
        at_cap = rr.kl_guard(0.10, self.config)
        self.assertFalse(at_cap["should_stop"])
        high = rr.kl_guard(0.20, self.config)
        self.assertTrue(high["should_stop"])
        self.assertTrue(high["abort"])
        self.assertTrue(trainer.should_stop_training(0.20, self.config))

    @unittest.skipIf(torch is None, 'torch optional dependency not installed')
    def test_grpo_advantage_hand_computed(self):
        rewards = torch.tensor([[1.0, 2.0, 3.0, 4.0], [-1.0, 0.0, 1.0, 2.0]], dtype=torch.float64)
        eps = 1e-6
        adv = rr.grpo_advantage(rewards, eps)
        for row_idx in range(2):
            vals = [rewards[row_idx, j].item() for j in range(4)]
            mean = sum(vals) / len(vals)
            var = sum((v - mean) ** 2 for v in vals) / len(vals)
            std = math.sqrt(var)
            for j, v in enumerate(vals):
                self.assertAlmostEqual(adv[row_idx, j].item(), (v - mean) / (std + eps), places=5)

    @unittest.skipIf(torch is None, 'torch optional dependency not installed')
    def test_clipped_surrogate_with_kl_hand_computed_and_backward(self):
        ratios = [0.5, 1.0, 1.5, 1.4]
        advs = [1.2, -0.7, 2.0, -1.5]
        clip_eps = 0.2
        kl_coef = 0.1
        kl_div = 0.35
        old = torch.zeros(1, len(ratios), dtype=torch.float64)
        lp = torch.tensor([[math.log(r) for r in ratios]], dtype=torch.float64, requires_grad=True)
        advantages = torch.tensor([advs], dtype=torch.float64)
        loss = rr.clipped_surrogate_loss(lp, old, advantages, clip_eps, kl_coef, kl_div)
        terms = []
        for r, a in zip(ratios, advs):
            clipped = min(max(r, 1.0 - clip_eps), 1.0 + clip_eps)
            terms.append(min(r * a, clipped * a))
        expected = -(sum(terms) / len(terms)) + kl_coef * kl_div
        self.assertAlmostEqual(loss.item(), expected, places=5)
        loss.backward()
        self.assertIsNotNone(lp.grad)
        self.assertTrue(torch.isfinite(lp.grad).all())

    @unittest.skipIf(torch is None, 'torch optional dependency not installed')
    def test_masked_policy_loss_perturbation_and_tiny_backward(self):
        torch.manual_seed(0)
        batch, seq, vocab = 12, 8, 20
        logits = torch.randn(batch, seq, vocab, dtype=torch.float64, requires_grad=True)
        labels = torch.randint(0, vocab, (batch, seq))
        mask = torch.ones(batch, seq, dtype=torch.bool)
        mask[:, 0:3] = False
        mask[:, 5:7] = False
        labels_masked = labels.clone()
        labels_masked[~mask] = -100
        old_lp = torch.randn(batch, seq, dtype=torch.float64) * 0.1
        adv = torch.randn(batch, seq, dtype=torch.float64)

        t0 = time.perf_counter()
        loss1 = rr.masked_policy_loss(logits, labels_masked, mask, adv, old_lp, 0.2, 0.05, 0.03)
        loss1.backward()
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 5.0)

        perturbed = logits.detach().clone()
        perturbed[~mask] += 25.0
        labels_perturbed = labels_masked.clone()
        labels_perturbed[~mask] = 7
        loss2 = rr.masked_policy_loss(perturbed, labels_perturbed, mask, adv, old_lp, 0.2, 0.05, 0.03)
        self.assertLess(abs(loss1.item() - loss2.item()), 1e-6)
        self.assertIsNotNone(logits.grad)
        self.assertTrue(torch.equal(logits.grad[~mask], torch.zeros_like(logits.grad[~mask])))
        self.assertTrue(torch.isfinite(logits.grad[mask]).all())

    def test_pipeline_wiring_and_build_pipeline_helpers(self):
        pipe = trainer.build_pipeline(self.config)
        self.assertEqual(pipe["group_size"], 8)
        self.assertFalse(pipe["kl_guard"](0.05)["should_stop"])
        self.assertTrue(pipe["kl_guard"](0.2)["should_stop"])

    def test_no_module_level_test_functions_and_cli_dry_run(self):
        tree = ast.parse(pathlib.Path(__file__).read_text(encoding="utf-8"))
        top_tests = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")]
        self.assertEqual(top_tests, [])
        proc = subprocess.run(
            [sys.executable, "-X", "utf8", str(ROOT / "scripts" / "train_rlvr_grpo.py"), "--dry-run-plan"],
            cwd=str(ROOT), capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        plan = json.loads(proc.stdout.strip())
        self.assertEqual(plan["group_size"], 8)
        self.assertEqual(plan["difficulty_band"], {"lower": 0.1, "upper": 0.8})
        self.assertAlmostEqual(plan["max_kl_per_token"], 0.10)


class TestTier2AuditRegressions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = trainer.load_config()

    def test_finding1_pipeline_filters_bind_config(self):
        pipe = trainer.build_pipeline(self.config)
        prompts = [{"id": 1, "pass_rate": 0.1}, {"id": 2, "pass_rate": 0.5},
                   {"id": 3, "pass_rate": 0.8}, {"id": 4, "pass_rate": 0.45}]
        kept = pipe["select_difficulty_band"](prompts)
        self.assertEqual([p["id"] for p in kept], [2, 4])
        groups = [[0.3, 0.3], [0.1, 0.9]]
        self.assertEqual(pipe["filter_zero_variance_groups"](groups), [[0.1, 0.9]])
        cfg = copy.deepcopy(self.config)
        cfg["drop_zero_variance"] = False
        pipe2 = trainer.build_pipeline(cfg)
        self.assertEqual(pipe2["filter_zero_variance_groups"](groups), groups)

    def test_finding2_only_explicit_pass_enters_pass_branch(self):
        trace = make_trace(token_count=1024)
        pass_reward = rr.composite_reward(trace, True, self.config)
        self.assertAlmostEqual(pass_reward, 1.05)
        self.assertAlmostEqual(rr.composite_reward(trace, 1, self.config), 1.05)
        wrong_reward = rr.composite_reward(trace, 0, self.config)
        self.assertAlmostEqual(wrong_reward, 0.05)
        for bad in (None, "0", "1", 2, -1, 1.0, "yes", False):
            val = rr.composite_reward(trace, bad, self.config)
            self.assertAlmostEqual(val, wrong_reward, msg=f"verifier_pass={bad!r}")
            self.assertLess(val, pass_reward)
        pipe = trainer.build_pipeline(self.config)
        self.assertAlmostEqual(pipe["reward_fn"](trace, None), wrong_reward)

    def test_finding3_nonfinite_kl_config_and_vram_fail_closed(self):
        for bad_kl in (float("nan"), float("inf"), float("-inf")):
            res = rr.kl_guard(bad_kl, self.config)
            self.assertTrue(res["should_stop"])
            self.assertTrue(res["abort"])
        for bad_max in (float("nan"), float("inf"), float("-inf")):
            cfg = copy.deepcopy(self.config)
            cfg["max_kl_per_token"] = bad_max
            res = rr.kl_guard(0.05, cfg)
            self.assertTrue(res["should_stop"])
            self.assertTrue(res["abort"])
            self.assertTrue(trainer.should_stop_training(0.05, cfg))

        numeric_paths = [
            ("reward", "hard_floor"), ("reward", "wrong_floor"), ("reward", "pass_floor"),
            ("reward", "format_bonus"), ("reward", "wrong_len_penalty"),
            ("reward", "pass_len_penalty"), ("reward", "wrong_len_threshold"),
            ("reward", "wrong_len_scale"), ("reward", "pass_len_threshold"),
            ("reward", "pass_len_scale"), ("reward", "ngram_size"),
            ("reward", "ngram_loop_repeats"), (None, "max_kl_per_token"),
            (None, "kl_coef"), (None, "clip_eps"), (None, "advantage_epsilon"),
            (None, "max_seq"),
        ]
        bad_values = [float("nan"), float("inf"), float("-inf"), True, False]
        for section, key in numeric_paths:
            for bv in bad_values:
                cfg = copy.deepcopy(self.config)
                if section:
                    cfg[section][key] = bv
                else:
                    cfg[key] = bv
                with self.assertRaises(ValueError, msg=f"{section}.{key}={bv!r} accepted"):
                    trainer.validate_config(cfg)

        for bad_vram in (float("nan"), float("inf"), float("-inf")):
            self.assertFalse(trainer.check_vram_safety(self.config, bad_vram, 16384)["allowed"])
            self.assertFalse(trainer.check_vram_safety(self.config, 16, bad_vram)["allowed"])
        for bad_cli in (["--vram-gb", "nan"], ["--vram-gb", "inf"], ["--requested-max-seq", "0"]):
            self.assertNotEqual(trainer.main(["--dry-run-plan"] + bad_cli), 0)
        proc = subprocess.run(
            [sys.executable, "-X", "utf8", str(ROOT / "scripts" / "train_rlvr_grpo.py"),
             "--dry-run-plan", "--vram-gb", "nan"],
            cwd=str(ROOT), capture_output=True, text=True, timeout=30,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertEqual(proc.stdout.strip(), "")

    @unittest.skipIf(torch is None, 'torch optional dependency not installed')
    def test_finding4_masked_nans_do_not_poison_loss_or_gradients(self):
        torch.manual_seed(7)
        logits = torch.randn(1, 2, 6, dtype=torch.float64, requires_grad=True)
        labels = torch.tensor([[1, 2]])
        mask = torch.tensor([[False, True]])
        adv = torch.tensor([[float("nan"), 1.5]])
        old_lp = torch.tensor([[float("nan"), -0.2]])
        kl_div = torch.tensor([[float("nan"), 0.05]])
        loss = rr.masked_policy_loss(logits, labels, mask, adv, old_lp, 0.2, 0.1, kl_div)
        self.assertTrue(math.isfinite(loss.item()))
        clean = rr.masked_policy_loss(logits.detach(), labels, mask,
                                      torch.tensor([[0.0, 1.5]]), torch.tensor([[0.0, -0.2]]),
                                      0.2, 0.1, torch.tensor([[0.0, 0.05]]))
        self.assertAlmostEqual(loss.item(), clean.item(), places=9)
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertTrue(torch.equal(logits.grad[~mask], torch.zeros_like(logits.grad[~mask])))
        loss2 = rr.masked_policy_loss(logits.detach(), labels, mask,
                                      torch.tensor([[1.0, 1.0]]), torch.zeros(1, 2, dtype=torch.float64),
                                      0.2, 0.1, torch.tensor([[float("nan"), 0.1]]))
        self.assertTrue(math.isfinite(loss2.item()))

    def test_finding5_chunked_ce_strict_bool(self):
        for bad in ("false", "true", "", 0, 1, None):
            cfg = copy.deepcopy(self.config)
            cfg["chunked_ce"] = bad
            with self.assertRaises(ValueError, msg=f"chunked_ce={bad!r} accepted"):
                trainer.validate_config(cfg)
            res = trainer.check_vram_safety(cfg, 16, 16384)
            self.assertFalse(res["allowed"], msg=f"check_vram_safety allowed chunked_ce={bad!r}")
        cfg_str = copy.deepcopy(self.config)
        cfg_str["chunked_ce"] = "false"
        self.assertFalse(trainer.check_vram_safety(cfg_str, 16, 16384)["allowed"])

    @unittest.skipIf(torch is None, 'torch optional dependency not installed')
    def test_broadcast_seq_and_old_nan_masked_backward_is_finite(self):
        import torch as _torch
        logits = _torch.randn(1, 2, 6, requires_grad=True)
        labels = _torch.tensor([[1, 2]])
        mask = _torch.tensor([[False, False]])
        # Sequence-level [B] NaN advantage on a fully masked sequence
        adv_seq = _torch.tensor([float("nan")])
        old_tok = _torch.zeros(1, 2)
        loss = rr.masked_policy_loss(logits, labels, mask, adv_seq, old_tok, 0.2, 0.0, 0.0)
        self.assertTrue(_torch.isfinite(loss).item())
        loss.backward()
        self.assertIsNotNone(logits.grad)
        self.assertTrue(_torch.isfinite(logits.grad).all().item())
        self.assertEqual(float(logits.grad.abs().sum().item()), 0.0)
        # Broadcastable [B,1] NaN old_logprobs on a partially masked sequence -> masked row NaN never enters gradients
        logits2 = _torch.randn(1, 2, 6, requires_grad=True)
        mask2 = _torch.tensor([[True, False]])
        old_bcast = _torch.tensor([[0.0], [float("nan")]])  # broadcastable [2,1]? use [1,2] with masked second col NaN
        old_bcast = _torch.tensor([[0.0, float("nan")]])
        loss2 = rr.masked_policy_loss(logits2, labels, mask2, _torch.tensor([1.0]), old_bcast, 0.2, 0.0, 0.0)
        self.assertTrue(_torch.isfinite(loss2).item())
        loss2.backward()
        self.assertTrue(_torch.isfinite(logits2.grad).all().item())

    @unittest.skipIf(torch is None, 'torch optional dependency not installed')
    def test_rank1_old_list_adv_and_kl_common_broadcast_consistency(self):
        # F1: rank-1 old_logprobs [B] aligns per sequence (both B!=T and B==T cases)
        torch.manual_seed(3)
        logits_a = torch.randn(2, 3, 6)
        labels_a = torch.tensor([[1, 2, 3], [4, 5, 1]])
        mask_a = torch.tensor([[True, True, True], [True, False, True]])
        loss_old1d = rr.masked_policy_loss(logits_a, labels_a, mask_a, torch.zeros(2, 1), torch.tensor([0.1, 0.2]), 0.2, 0.0, 0.0)
        loss_old2d = rr.masked_policy_loss(logits_a, labels_a, mask_a, torch.zeros(2, 1), torch.tensor([[0.1], [0.2]]), 0.2, 0.0, 0.0)
        self.assertAlmostEqual(float(loss_old1d.item()), float(loss_old2d.item()), places=6)
        logits_eq = torch.randn(2, 2, 6)
        lab_eq = torch.tensor([[1, 2], [3, 4]])
        m_eq = torch.ones(2, 2, dtype=torch.bool)
        l_eq1 = rr.masked_policy_loss(logits_eq, lab_eq, m_eq, torch.zeros(2, 1), torch.tensor([0.1, 0.2]), 0.2, 0.0, 0.0)
        l_eq2 = rr.masked_policy_loss(logits_eq, lab_eq, m_eq, torch.zeros(2, 1), torch.tensor([[0.1], [0.2]]), 0.2, 0.0, 0.0)
        self.assertAlmostEqual(float(l_eq1.item()), float(l_eq2.item()), places=6)
        # F2: Python list advantages [0.1, 0.2] equals tensor [2,1] advantages on [2,3]
        l_list = rr.masked_policy_loss(logits_a, labels_a, mask_a, [0.1, 0.2], torch.zeros(2, 3), 0.2, 0.0, 0.0)
        l_tens = rr.masked_policy_loss(logits_a, labels_a, mask_a, torch.tensor([[0.1], [0.2]]), torch.zeros(2, 3), 0.2, 0.0, 0.0)
        self.assertAlmostEqual(float(l_list.item()), float(l_tens.item()), places=6)
        # F3: rank-1 kl [1] with larger token mask [1,2] broadcasts cleanly (no RuntimeError)
        l_k1 = rr.masked_policy_loss(torch.randn(1, 2, 6), torch.tensor([[1, 2]]), torch.ones(1, 2, dtype=torch.bool),
                                     torch.tensor([[1.0]]), torch.zeros(1, 2), 0.2, 0.5, torch.tensor([0.5]))
        self.assertTrue(torch.isfinite(l_k1).item())
        # F4: reviewer exact reduction-unit case -> KL contribution equals 2.0 (not 1.0)
        lg = torch.randn(2, 3, 6)
        lab = torch.tensor([[1, 2, 3], [4, 5, 0]])
        mk = torch.tensor([[True, False, True]])
        old_z = torch.zeros(2, 3)
        adv_z = torch.ones(2, 3)
        l_coef1 = rr.masked_policy_loss(lg, lab, mk, adv_z, old_z, 0.2, 1.0, torch.tensor([[1.0, 2.0, 3.0]]))
        l_coef0 = rr.masked_policy_loss(lg, lab, mk, adv_z, old_z, 0.2, 0.0, torch.tensor([[1.0, 2.0, 3.0]]))
        self.assertAlmostEqual(float((l_coef1 - l_coef0).item()), 2.0, places=5)

    @unittest.skipIf(torch is None, 'torch optional dependency not installed')
    def test_rank1_length_T_token_vector_and_per_seq_contract_nonvacuous(self):
        torch.manual_seed(5)
        # Exact reviewer contract trigger: B==T=2 advantages [1,3] per-sequence -> masked loss -7/3 (NOT -5/3)
        lg_c = torch.zeros(2, 2, 1)
        lab_c = torch.zeros(2, 2, dtype=torch.long)
        mk_c = torch.tensor([[True, False], [True, True]])
        loss_seq = rr.masked_policy_loss(lg_c, lab_c, mk_c, [1.0, 3.0], torch.zeros(2, 2), 0.2, 0.0, 0.0)
        self.assertAlmostEqual(float(loss_seq.item()), -7.0 / 3.0, places=5)
        # Non-vacuous old_logprobs checks use NONZERO advantages so surrogate ratio depends on old_logprobs
        logits = torch.randn(2, 3, 6)
        labels = torch.tensor([[1, 2, 3], [4, 5, 0]])
        mask = torch.ones(2, 3, dtype=torch.bool)
        adv_nz = torch.ones(2, 3)
        # length T old_logprobs (length 3, B=2 != T=3) broadcasts across batch == explicit [2,3] repeat with nonzero advantages
        l_old_vec = rr.masked_policy_loss(logits, labels, mask, adv_nz, torch.tensor([0.1, 0.2, 0.3]), 0.2, 0.0, 0.0)
        l_old_full = rr.masked_policy_loss(logits, labels, mask, adv_nz, torch.tensor([[0.1, 0.2, 0.3], [0.1, 0.2, 0.3]]), 0.2, 0.0, 0.0)
        self.assertAlmostEqual(float(l_old_vec.item()), float(l_old_full.item()), places=6)
        # Discrimination check: length-B per-sequence interpretation gives DIFFERENT loss from token-vector under nonzero adv
        l_old_as_seq = rr.masked_policy_loss(logits, labels, mask, adv_nz, torch.tensor([0.1, 0.2]), 0.2, 0.0, 0.0)
        l_old_seq_exp = rr.masked_policy_loss(logits, labels, mask, adv_nz, torch.tensor([[0.1], [0.2]]), 0.2, 0.0, 0.0)
        self.assertAlmostEqual(float(l_old_as_seq.item()), float(l_old_seq_exp.item()), places=6)
        self.assertGreater(abs(float(l_old_vec.item()) - float(l_old_seq_exp.item())), 1e-4)
        # List advantages length T=3 on B=2 -> token vector across batch (with nonzero adv non-vacuous check already by list values)
        l_list_t = rr.masked_policy_loss(logits, labels, mask, [0.1, 0.2, 0.3], torch.zeros(2, 3), 0.2, 0.0, 0.0)
        l_ten_t = rr.masked_policy_loss(logits, labels, mask, torch.tensor([[0.1, 0.2, 0.3], [0.1, 0.2, 0.3]]), torch.zeros(2, 3), 0.2, 0.0, 0.0)
        self.assertAlmostEqual(float(l_list_t.item()), float(l_ten_t.item()), places=6)






if __name__ == "__main__":
    unittest.main()
