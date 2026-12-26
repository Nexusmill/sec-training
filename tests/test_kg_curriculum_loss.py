import math
import json
import hashlib
import sys
import sys as _sys_mod
import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "ops"))

import kg_curriculum as kgc
import pre_train_gate as ptg


def _msg_row(text):
    return {"messages": [{"role": "user", "content": text}, {"role": "assistant", "content": "ok"}]}


class CurriculumPureTest(unittest.TestCase):
    def setUp(self):
        self.nodes = ["CAPEC-20", "CWE-1", "CWE-2", "CWE-3"]
        self.names = {
            "CWE-1": "Cross-site Scripting",
            "CWE-2": "SQL Injection",
            "CWE-3": "Buffer Overflow",
            "CAPEC-20": "Script Injection",
        }
        self.emb = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.5, 0.5]]
        self.deg = [2.0, 10.0, 8.0, 4.0]  # hub (top1) = CWE-1

    def test_anchors_exact_id_fallback_and_unknown(self):
        anchors, scores = kgc.row_anchors_and_scores(
            [_msg_row("Tell me about cwe-2 and SQL"), _msg_row("Explain scripting flaws in web apps"),
             _msg_row("Completely unrelated topic without overlap")],
            self.nodes, self.emb, self.names, hub_count=1, node_degrees=self.deg)
        self.assertEqual(anchors[0], ["CWE-2"])
        self.assertIn("CWE-1", anchors[1])  # fallback keyword 'scripting' -> Cross-site Scripting
        self.assertEqual(len(anchors[2]), 1)  # deterministic non-empty fallback for zero-overlap
        for s in scores:
            self.assertTrue(math.isfinite(s))

    def test_order_buckets_1_and_permutation_and_slices(self):
        scores = [0.5, 0.9, 0.1, 0.7, 0.8, 0.2]
        self.assertEqual(kgc.order_from_scores(scores, 0, 51, 1), [1, 4, 3, 0, 5, 2])
        o1 = kgc.order_from_scores(scores, 0, 51, 2)
        o2 = kgc.order_from_scores(scores, 0, 51, 2)
        self.assertEqual(o1, o2)
        self.assertEqual(sorted(o1), list(range(6)))
        pos = {idx: i for i, idx in enumerate(o1)}
        # slice 0 is top-3 {0,2,5}? No: sorted by -score gives [1(0.9),4(0.8),3(0.7)] then [0(0.5),5(0.2),2(0.1)]
        top3 = [1, 4, 3]
        bot3 = [0, 5, 2]
        self.assertLess(max(pos[i] for i in top3), min(pos[i] for i in bot3))
        with self.assertRaises(ValueError):
            kgc.order_from_scores(scores, 0, 51, 0)

    def test_arm_configs_same_curriculum_order(self):
        scores = [0.1, 0.9, 0.4, 0.8, 0.3, 0.7]
        hp_a = {"curriculum": "kg", "curriculum_buckets": 2, "seed": 51, "kg_align_weight": 0.0}
        hp_b = dict(hp_a, kg_align_weight=0.2)
        self.assertEqual(kgc.order_for_epoch(hp_a, scores, 0), kgc.order_for_epoch(hp_b, scores, 0))


@unittest.skipUnless(torch is not None, "torch required")
class AlignmentLossTorchTest(unittest.TestCase):
    def test_alignment_values_and_masked_rows(self):
        h = torch.tensor([[[5.0, 5.0, 5.0], [0.0, 1.0, 0.0], [9.0, 9.0, 9.0], [7.0, 7.0, 7.0]],
                          [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0]]])
        labels = torch.tensor([[-100, 1, -100, -100], [-100, -100, -100, -100]])
        t = torch.tensor([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])  # row0 unmasked pos1 == [0,1,0] -> cos 1
        loss = kgc.kg_alignment_loss(h, labels, t, torch.tensor([1.0, 1.0]))
        self.assertAlmostEqual(float(loss.item()), 0.0, places=5)
        # opposite target -> loss 2 (row1 all-masked ignored despite weight 5)
        t2 = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0]])
        loss2 = kgc.kg_alignment_loss(h, labels, t2, torch.tensor([2.0, 5.0]))  # row1 all-masked ignored
        self.assertAlmostEqual(float(loss2.item()), 2.0, places=4)

    def test_zero_total_weight_backward_and_target_vectors(self):
        h = torch.randn(2, 4, 5, requires_grad=True)
        labels = torch.tensor([[1, 1, -1, -1], [1, -1, -1, -1]])
        labels = labels.masked_fill(labels < 0, -100)
        t = torch.ones(2, 5)
        loss = kgc.kg_alignment_loss(h, labels, t, torch.tensor([0.0, 0.0]))
        self.assertEqual(float(loss.item()), 0.0)
        loss.backward()
        self.assertIsNotNone(h.grad)

        def lookup(s):
            return [len(w) % 5 for w in s.split()]
        embed = torch.arange(25, dtype=torch.float32).reshape(5, 5)
        anchors = [["CWE-1"], ["CWE-1", "CWE-2"]]
        tv = kgc.target_vectors_for_rows(anchors, ["CWE-1", "CWE-2"], {"CWE-1": "Alpha", "CWE-2": "Beta"}, lookup, embed)
        self.assertEqual(tuple(tv.shape), (2, 5))
        tids1 = lookup("CWE-1 Alpha")
        expected0 = embed[tids1].mean(dim=0)
        self.assertTrue(torch.allclose(tv[0], expected0, atol=1e-5))


class HyperparamsKgValidationTest(unittest.TestCase):
    def base(self):
        return {"lr": 1e-4, "epochs": 2, "batch": 1, "maxlen": 1024, "seed": 51}

    def test_legacy_and_invalid_new_fields(self):
        out = ptg.validate_hyperparams(self.base())
        self.assertEqual(out["seed"], 51)
        for bad in ({"curriculum": "bogus"}, {"kg_align_weight": -0.1}, {"kg_align_weight": float("nan")},
                    {"curriculum_buckets": 0}, {"curriculum": "kg"},
                    {"kg_align_weight": 0.2},
                    {"curriculum": "kg", "kg_manifest": "m.json", "kg_manifest_sha256": "xyz"}):
            hp = dict(self.base(), **bad)
            with self.assertRaises(ValueError, msg=f"expected ValueError for {bad}"):
                ptg.validate_hyperparams(hp)

    def test_valid_kg_arm_hp_passes(self):
        hp = dict(self.base(), curriculum="kg", kg_manifest="m.json",
                  kg_manifest_sha256="a" * 64, kg_align_weight=0.2, curriculum_buckets=4)
        self.assertEqual(ptg.validate_hyperparams(hp)["kg_align_weight"], 0.2)



try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipUnless(np is not None, "numpy required for verify_and_load_embeddings")
class VerifyKgManifestTest(unittest.TestCase):
    def test_self_contained_repo_files_only_and_fail_closed(self):
        import tempfile, json, hashlib
        from pathlib import Path
        sys.path.insert(0, str(ROOT / "ops"))
        import build_kg_embeddings as be
        triples = [("CWE-2", "ChildOf", "CWE-1"), ("CWE-1", "related_CAPEC", "CAPEC-1")]
        names = {"CWE-2": "Cross-site Scripting", "CWE-1": "SQL Injection", "CAPEC-1": "Scripting Attack"}
        cfg = {"dim": 2, "self_loop_weight": 1.0, "default_relation_weight": 0.5,
               "relation_weights": {"ChildOf": 1.0, "related_CAPEC": 1.5}}
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)  # holds ONLY the two committed-style JSON files; zero .npy or external paths
            src_dict = be.build_kg_source_dict(triples, names, cfg)
            src_p = td / "kg_source.json"
            src_p.write_text(json.dumps(src_dict), encoding="utf-8")
            V, nodes, degs, bmeta = be.compute_basis_and_evals(triples, names, cfg)
            evals_top = bmeta["top_eigenvalues"]
            man = {"source_file": "kg_source.json", "source_sha256": hashlib.sha256(src_p.read_bytes()).hexdigest(),
                   "embeddings_sha256": hashlib.sha256(V.astype(np.float32).tobytes()).hexdigest(),
                   "top_eigenvalues": evals_top, "effective_dim": bmeta["effective_dim"],
                   "boundary_gap": bmeta["boundary_gap"], "band_tolerance": bmeta["band_tolerance"],
                   "builder_script_sha256": hashlib.sha256(Path(be.__file__).read_bytes()).hexdigest(),
                   "shape": list(V.shape), "dim": 2}
            mp = td / "kg_embeddings_manifest.json"
            raw = (json.dumps(man) + "\n").encode("utf-8")
            mp.write_bytes(raw)
            msha = hashlib.sha256(raw).hexdigest()
            out_man, out_arr = kgc.verify_and_load_embeddings(str(mp), msha)
            self.assertTrue(np.allclose(out_arr, V, atol=1e-6))
            self.assertEqual(out_man["nodes"], nodes)
            self.assertEqual(out_man["node_names"], names)
            self.assertEqual(len(out_man["node_degrees"]), 3)
            # wrong manifest sha -> refuse
            with self.assertRaises(ValueError):
                kgc.verify_and_load_embeddings(str(mp), "0" * 64)
            # traversal source_file name -> refuse even with valid manifest sha
            man_tr = dict(man, source_file="../kg_source.json")
            raw_tr = (json.dumps(man_tr) + "\n").encode("utf-8")
            mp.write_bytes(raw_tr)
            with self.assertRaises(ValueError):
                kgc.verify_and_load_embeddings(str(mp), hashlib.sha256(raw_tr).hexdigest())
            # restore manifest, tamper source file -> source sha mismatch refuses
            mp.write_bytes(raw)
            src_p.write_text(src_p.read_text(encoding="utf-8") + " ", encoding="utf-8")
            with self.assertRaises(ValueError):
                kgc.verify_and_load_embeddings(str(mp), msha)


@unittest.skipUnless(np is not None, "numpy required")
class CommittedKgAndCrossEnvTest(unittest.TestCase):
    def test_real_committed_manifest_and_source_blobs_verify(self):
        man_p = ROOT / "manifests" / "kg" / "kg_embeddings_manifest.json"
        self.assertTrue(man_p.is_file(), f"missing committed {man_p}")
        raw_m = man_p.read_bytes()
        man = json.loads(raw_m.decode("utf-8"))
        src_p = man_p.parent / man["source_file"]
        self.assertTrue(src_p.is_file(), f"missing committed {src_p}")
        self.assertEqual(hashlib.sha256(src_p.read_bytes()).hexdigest(), man["source_sha256"])
        out_man, arr = kgc.verify_and_load_embeddings(str(man_p), hashlib.sha256(raw_m).hexdigest())
        self.assertEqual(tuple(arr.shape), tuple(man["shape"]))
        self.assertGreaterEqual(len(out_man["nodes"]), 1500)
        norms = np.linalg.norm(arr.astype(np.float64), axis=1)
        self.assertTrue(np.all(np.abs(norms - 1.0) < 1e-4))

    def test_eigenvalue_and_builder_sha_integrity_single_path(self):
        import tempfile
        from pathlib import Path
        import json as j
        sys.path.insert(0, str(ROOT / "ops"))
        import build_kg_embeddings as be
        triples = [("CWE-2", "ChildOf", "CWE-1"), ("CWE-1", "PeerOf", "CAPEC-1")]
        names = {"CWE-1": "SQL", "CWE-2": "XSS", "CAPEC-1": "Pat"}
        cfg = {"dim": 2, "self_loop_weight": 1.0, "default_relation_weight": 0.5, "relation_weights": {}}
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            sp = td / "kg_source.json"
            sp.write_bytes(be.serialize_kg_source(be.build_kg_source_dict(triples, names, cfg)))
            V, nodes, degs, bmeta = be.compute_basis_and_evals(triples, names, cfg)
            evals_top = bmeta["top_eigenvalues"]
            b_sha = hashlib.sha256(Path(be.__file__).read_bytes()).hexdigest()
            base_man = {"source_file": "kg_source.json", "source_sha256": hashlib.sha256(sp.read_bytes()).hexdigest(),
                        "embeddings_sha256": "informational-not-byte-gate",
                        "top_eigenvalues": evals_top, "effective_dim": bmeta["effective_dim"],
                        "boundary_gap": bmeta["boundary_gap"], "band_tolerance": bmeta["band_tolerance"],
                        "builder_script_sha256": b_sha,
                        "shape": list(V.shape), "dim": 2}
            mp = td / "m.json"
            # positive: passes even if informational embeddings_sha256 differs (eigenvalue+builder+source govern)
            raw0 = (j.dumps(base_man) + "\n").encode("utf-8")
            mp.write_bytes(raw0)
            _m, arr = kgc.verify_and_load_embeddings(str(mp), hashlib.sha256(raw0).hexdigest())
            self.assertEqual(tuple(arr.shape), (3, 2))
            # wrong top_eigenvalues -> refused (basis-specific invariant)
            bad_ev = dict(base_man, top_eigenvalues=[x + 1.0 for x in evals_top])
            r_ev = (j.dumps(bad_ev) + "\n").encode("utf-8")
            mp.write_bytes(r_ev)
            with self.assertRaises(ValueError):
                kgc.verify_and_load_embeddings(str(mp), hashlib.sha256(r_ev).hexdigest())
            # boundary_gap tampered in manifest -> refuse even with valid manifest sha
            bad_gap = dict(base_man, boundary_gap=(9.99 if base_man["boundary_gap"] is not None else 0.5))
            r_bg = (j.dumps(bad_gap) + "\n").encode("utf-8")
            mp.write_bytes(r_bg)
            with self.assertRaises(ValueError):
                kgc.verify_and_load_embeddings(str(mp), hashlib.sha256(r_bg).hexdigest())
            # NaN boundary_gap in manifest must NOT bypass abs(diff)>=1e-7 check
            for nan_gap in (float("nan"), float("inf")):
                bad_nan = dict(base_man, boundary_gap=nan_gap)
                rn = (j.dumps(bad_nan) + "\n").encode("utf-8")
                mp.write_bytes(rn)
                with self.assertRaises(ValueError):
                    kgc.verify_and_load_embeddings(str(mp), hashlib.sha256(rn).hexdigest())
            # np.allclose broadcast probes: scalar 1.0, length-1 list, and wrong-length list must all refuse
            for bad_evs in (1.0, [1.0], list(evals_top) + [evals_top[-1]]):
                bb = dict(base_man, top_eigenvalues=bad_evs)
                rb = (j.dumps(bb) + "\n").encode("utf-8")
                mp.write_bytes(rb)
                with self.assertRaises(ValueError, msg=f"broadcast probe should fail: {type(bad_evs)} len {len(bad_evs) if isinstance(bad_evs, list) else 'scalar'}"):
                    kgc.verify_and_load_embeddings(str(mp), hashlib.sha256(rb).hexdigest())
            # stale/mismatched builder file on disk -> refused BEFORE calling it (test via builder_path override)
            stale_b = td / "stale_builder.py"
            stale_b.write_text("# stale builder returning ones\n", encoding="utf-8")
            mp.write_bytes(raw0)
            with self.assertRaises(ValueError):
                kgc.verify_and_load_embeddings(str(mp), hashlib.sha256(raw0).hexdigest(), builder_path=stale_b)


class TrainerKgFailFastOrderTest(unittest.TestCase):
    def test_kg_verification_runs_before_registry_record_and_model_load(self):
        t = (ROOT / "scripts" / "train_qwen35_v2.py").read_text(encoding="utf-8")
        call_i = t.index("verify_and_load_embeddings(")
        self.assertLess(call_i, t.index("registry.record("))
        self.assertLess(call_i, t.index("FastLanguageModel.from_pretrained("))


    def test_train_rows_read_once_for_kg_and_examples(self):
        t = (ROOT / "scripts" / "train_qwen35_v2.py").read_text(encoding="utf-8")
        body = t[t.index("def main("):]
        self.assertEqual(body.count("open(args.train"), 1, "args.train must be opened exactly once in main()")


class BucketAndManifestCountTest(unittest.TestCase):
    def test_buckets_much_larger_than_n_is_cheap_and_valid(self):
        out = kgc.order_from_scores([0.9, 0.5, 0.2], 0, 7, 10**9)
        self.assertEqual(sorted(out), [0, 1, 2])

    def test_real_committed_manifest_eigenvalue_count_is_84_not_85(self):
        import json as _j
        m = _j.loads((ROOT / "manifests" / "kg" / "kg_embeddings_manifest.json").read_bytes().decode("utf-8"))
        self.assertEqual(len(m["top_eigenvalues"]), m["effective_dim"])



if __name__ == "__main__":
    unittest.main()
