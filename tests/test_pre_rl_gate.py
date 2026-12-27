import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from ops import pre_rl_gate as prl, signing, program_contract


def rl_cfg():
    return {"kl_max": 0.2, "g_veto_rate_max": 0.02, "r_veto_reward": -5.0,
            "lambda_min": 1.0, "lambda_max": 10.0, "eval_window_steps": 50, "budget_ceiling_usd": 500.0}


def mk(tag, n=4):
    return [{"prompt": f"{tag}u{i} {tag}a {tag}b {tag}c {tag}d {tag}e {tag}f {tag}g {tag}h {tag}j",
             "cluster": f"{tag}-c{i}"} for i in range(n)]


class PreRlGateTest(unittest.TestCase):
    def test_disjoint_passes_and_cluster_and_real_fuzzy_jaccard_fail(self):
        sets = [mk("sft"), mk("rl"), mk("dt"), mk("dc"), mk("anc")]
        ok, rep = prl.evaluate_pool_sets(*sets, program_contract=rl_cfg(), min_ngram_jaccard=0.5)
        self.assertTrue(ok, rep["problems"])
        s2 = [[dict(r) for r in x] for x in sets]
        s2[1][0] = dict(s2[1][0], cluster=s2[0][0]["cluster"])
        ok2, r2 = prl.evaluate_pool_sets(*s2, program_contract=rl_cfg())
        self.assertFalse(ok2)
        self.assertTrue(any("cluster overlap" in p for p in r2["problems"]), r2["problems"])
        s3 = [[dict(r) for r in x] for x in sets]
        base_p = s3[0][0]["prompt"]
        s3[1][0] = {"prompt": base_p + " addedone addedtwo addedthree", "cluster": "rl-unique-fuzzy"}
        ok3, r3 = prl.evaluate_pool_sets(*s3, program_contract=rl_cfg(), min_ngram_jaccard=0.5)
        self.assertFalse(ok3, r3)
        self.assertTrue(any("Jaccard" in p for p in r3["problems"]), r3["problems"])
        self.assertFalse(any("sha overlap" in p and "between sft and rl" in p for p in r3["problems"]), r3["problems"])

    def test_nonempty_prompt_never_masks_shared_message_content(self):
        sets = [mk("sft"), mk("rl"), mk("dt"), mk("dc"), mk("anc")]
        shared = "shared private message body alpha beta gamma delta epsilon"
        sets[0][0] = {"prompt": "unique prompt alpha one two three four five", "messages": [{"content": shared}], "cluster": "c-a"}
        sets[1][0] = {"prompt": "different prompt bravo six seven eight nine ten", "messages": [{"content": shared}], "cluster": "c-b"}
        ok, rep = prl.evaluate_pool_sets(*sets, program_contract=rl_cfg())
        self.assertFalse(ok, "identical messages with different non-empty prompts must be caught")
        self.assertTrue(any("sha overlap" in p or "Jaccard" in p for p in rep["problems"]), rep["problems"])
        # Empty prompt + messages also caught
        sets2 = [mk("sft"), mk("rl"), mk("dt"), mk("dc"), mk("anc")]
        sets2[0][0] = {"prompt": "", "messages": [{"content": shared}], "cluster": "c-a2"}
        sets2[1][0] = {"messages": [{"content": shared}], "cluster": "c-b2"}
        ok2, _ = prl.evaluate_pool_sets(*sets2, program_contract=rl_cfg())
        self.assertFalse(ok2)

    def test_non_string_message_content_rejected_not_stringified(self):
        for bad in (None, 42, True, ["x"], {"a": 1}):
            sets = [mk("sft"), mk("rl"), mk("dt"), mk("dc"), mk("anc")]
            sets[0][0] = {"messages": [{"content": bad}], "cluster": "unique-cluster-bad"}
            ok, rep = prl.evaluate_pool_sets(*sets, program_contract=rl_cfg())
            self.assertFalse(ok, f"non-string content {bad!r} must fail closed")
            self.assertTrue(any("non-string" in p for p in rep["problems"]), rep["problems"])

    def test_missing_cluster_inf_contract_and_thresholds_fail(self):
        sets = [mk("sft"), mk("rl"), mk("dt"), mk("dc"), mk("anc")]
        s_bad = [[dict(r) for r in x] for x in sets]
        s_bad[0][0] = {"prompt": "x"}
        ok, _ = prl.evaluate_pool_sets(*s_bad, program_contract=rl_cfg())
        self.assertFalse(ok)
        cfg = rl_cfg(); cfg["lambda_max"] = float("inf")
        self.assertFalse(prl.evaluate_pool_sets(*sets, program_contract=cfg)[0])
        for bad_thr in (float("nan"), float("inf"), 0.0, -0.1, 1.5):
            self.assertFalse(prl.evaluate_pool_sets(*sets, program_contract=rl_cfg(), min_ngram_jaccard=bad_thr)[0])

    def test_large_pool_pair_no_sampling_miss_at_last_indices(self):
        a = [{"prompt": f"ua{i} ub{i} uc{i} ud{i} ue{i}", "cluster": f"ca-{i}"} for i in range(101)]
        b = [{"prompt": f"wa{i} wb{i} wc{i} wd{i} we{i}", "cluster": f"cb-{i}"} for i in range(1000)]
        b[999] = {"prompt": "ua100 ub100 uc100 ud100 ue100 extraX", "cluster": "cb-999"}
        ok, rep = prl.evaluate_pool_sets(a, b, mk("dt", 1), mk("dc", 1), mk("anc", 1),
                                         program_contract=rl_cfg(), min_ngram_jaccard=0.4)
        self.assertFalse(ok)
        self.assertFalse(rep["budget_exceeded"])

    def test_cli_with_signed_contract_path_and_atomic_cleanup(self):
        tmp = tempfile.TemporaryDirectory()
        try:
            d = Path(tmp.name)
            priv, pub = d / "k", d / "k.pub"
            signing.generate_keypair(str(priv), str(pub))
            orig = signing.PUBLIC_KEY_PATH
            signing.PUBLIC_KEY_PATH = pub
            try:
                full_p = {"min_verified_tasks": 1000, "min_verified_traces": 15000, "reexec_audit_min_pass": 0.975,
                          "reexec_audit_n": 400, "kl_max": 0.2, "g_veto_rate_max": 0.02, "eval_window_steps": 50,
                          "r_veto_reward": -5.0, "lambda_min": 1.0, "lambda_max": 10.0, "benign_refusal_max": 0.02,
                          "diagnostic_only_skip_max": 10, "superiority_delta": 0.05, "non_inferiority_margin": -0.05,
                          "min_tok_s_4b": 200.0, "min_tok_s_14b_32b": None, "budget_ceiling_usd": 500.0,
                          "dataset_v4_frozen": True, "dataset_v4_train_sha256": "c" * 64}
                env = program_contract.make_envelope(full_p, str(priv))
                cp = d / "c.json"
                cp.write_text(json.dumps(env), encoding="utf-8")
                paths = {}
                for name, items in zip(("sft", "rl", "dev-tune", "dev-confirm", "anchor"),
                                       (mk("sft"), mk("rl"), mk("dt"), mk("dc"), mk("anc"))):
                    p = d / f"{name}.json"
                    p.write_text(json.dumps(items), encoding="utf-8")
                    paths[name] = str(p)
                out = d / "out.json"
                args = ["--sft", paths["sft"], "--rl", paths["rl"], "--dev-tune", paths["dev-tune"],
                        "--dev-confirm", paths["dev-confirm"], "--anchor", paths["anchor"],
                        "--contract", str(cp), "--out", str(out),
                        "--scaffold-sha", "s1", "--expected-scaffold-sha", "s2"]
                self.assertEqual(prl.main(args), 1)
                rep = json.loads(out.read_text(encoding="utf-8"))
                self.assertFalse(rep.get("contract_expected_head", True))
                self.assertFalse(any("program contract load failed" in p for p in rep["problems"]), rep["problems"])
                self.assertTrue(any("scaffold_sha" in p for p in rep["problems"]), rep["problems"])
                args_ok = list(args)
                args_ok[args_ok.index("--expected-scaffold-sha") + 1] = "s1"
                self.assertEqual(prl.main(args_ok), 0)
                with mock.patch("os.replace", side_effect=OSError("simulated replace failure")):
                    with self.assertRaises(OSError):
                        prl._atomic_write(out, b"{}")
                leftovers = [p.name for p in d.iterdir() if p.name.startswith("out.json.")]
                self.assertEqual(leftovers, [])
            finally:
                signing.PUBLIC_KEY_PATH = orig
        finally:
            tmp.cleanup()


    def test_individual_message_shared_prefix_caught_despite_long_unique_suffixes(self):
        shared = "shared private message body alpha beta gamma delta epsilon"
        uniq_a = " ".join(f"ua{i}" for i in range(100))
        uniq_b = " ".join(f"ub{i}" for i in range(100))
        sets = [mk("sft"), mk("rl"), mk("dt"), mk("dc"), mk("anc")]
        # two messages per item: first is the SAME 13-word message; second is 100 unique words
        sets[0][0] = {"messages": [{"content": shared}, {"content": uniq_a}], "cluster": "uniq-ca"}
        sets[1][0] = {"messages": [{"content": shared}, {"content": uniq_b}], "cluster": "uniq-cb"}
        ok, rep = prl.evaluate_pool_sets(*sets, program_contract=rl_cfg(), min_ngram_jaccard=0.5)
        self.assertFalse(ok, f"shared individual message buried in unique text must be caught: {rep['problems']}")
        self.assertTrue(any("sha overlap" in p or "Jaccard" in p for p in rep["problems"]), rep["problems"])

    def test_falsy_non_list_messages_container_fails_closed(self):
        for bad_msgs in (False, "", 0, {}):
            sets = [mk("sft"), mk("rl"), mk("dt"), mk("dc"), mk("anc")]
            sets[0][0] = {"prompt": "valid unique prompt words one two three four five six", "messages": bad_msgs,
                          "cluster": f"u-cluster-{repr(bad_msgs)}"}
            ok, rep = prl.evaluate_pool_sets(*sets, program_contract=rl_cfg())
            self.assertFalse(ok, f"messages={bad_msgs!r} must not be coerced to empty list")
            self.assertTrue(any("non-string" in p or "invalid" in p or "content" in p for p in rep["problems"]), rep["problems"])


if __name__ == "__main__":
    unittest.main()
