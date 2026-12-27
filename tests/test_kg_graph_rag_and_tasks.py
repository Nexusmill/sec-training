"""Tests for KG GraphRAG lookup, balanced sampler, cosine helper and task generator.

All tests live inside unittest.TestCase classes (zero top-level test_ functions).
Runnable under both `python -m pytest -q tests/test_kg_graph_rag_and_tasks.py` and
`python tests/test_kg_graph_rag_and_tasks.py` from the worktree root.
"""
import hashlib
import json
import pathlib
import sys
import tempfile
import time
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import ops.kg_graph_rag as kgr  # noqa: E402
import scripts.build_kg_tasks as gen  # noqa: E402

CONFIG_PATH = ROOT / "config" / "kg_graphrag.json"
REQUIRED_LOOKUP_KEYS = ("id", "name", "found", "relations", "node_kind")


from pathlib import Path

class TestConfigValues(unittest.TestCase):
    """Discharges the CHAIR-ruled t1 JSON-parse proof by real json.loads + asserts."""

    def test_config_parses_and_holds_acceptance_values(self):
        raw_text = CONFIG_PATH.read_text(encoding="utf-8")
        data = json.loads(raw_text)
        for section in ("lookup", "sampler", "generator", "cosine"):
            self.assertIn(section, data)
            self.assertIsInstance(data[section], dict)
        lk = data["lookup"]
        self.assertIsInstance(lk["timing_budget_ms"], int)
        self.assertLessEqual(lk["timing_budget_ms"], 50)
        self.assertEqual(lk["timing_budget_ms"], 50)
        self.assertEqual(lk["kg_source_path"], "manifests/kg/kg_source.json")
        self.assertEqual(lk["mitigation_pack"], {"path": None, "sha256": None})
        sc = data["sampler"]
        self.assertGreater(sc["floor"], 0)
        self.assertLess(sc["floor"], sc["ceiling"])
        self.assertEqual(sc["floor"], 0.25)
        self.assertEqual(sc["ceiling"], 4.0)
        gc = data["generator"]
        self.assertEqual(gc["min_hops"], 2)
        self.assertEqual(gc["max_hops"], 4)
        self.assertTrue(gc["decontamination_hashes_path"] is None or isinstance(gc["decontamination_hashes_path"], str))
        cc = data["cosine"]
        for key in ("ngram_n", "lowercase", "token_pattern"):
            self.assertIn(key, cc)
        self.assertNotIn("kg_alignment_loss", raw_text)
        self.assertNotIn("curriculum_buckets", raw_text)


class TestLookupCweGraph(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        kg_file = ROOT / "manifests" / "kg" / "kg_source.json"
        src = json.loads(kg_file.read_text(encoding="utf-8"))
        cls.kg_rels = set(src["rels"])
        cls.kg_nodes = set(src["nodes"])
        cls.cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))

    def test_known_lookup_shape_and_relations(self):
        res = kgr.lookup_cwe_graph("CWE-79")
        for key in REQUIRED_LOOKUP_KEYS:
            self.assertIn(key, res)
        self.assertTrue(res["found"])
        self.assertEqual(res["id"], "CWE-79")
        self.assertTrue(res["name"])
        self.assertEqual(res["node_kind"], "CWE")
        self.assertIsInstance(res["relations"], dict)
        self.assertNotIn("Mitigations", res["relations"])
        self.assertTrue(set(res["relations"]).issubset(self.kg_rels))
        for rel_name, entries in res["relations"].items():
            self.assertIn(rel_name, self.kg_rels)
            self.assertIsInstance(entries, list)
            for e in entries:
                self.assertIn("id", e)
                self.assertIn("name", e)
                self.assertIn(e["id"], self.kg_nodes)

    def test_unknown_and_malformed_ids_never_raise(self):
        for bad in ("CWE-999999", "not-an-id", ""):
            res = kgr.lookup_cwe_graph(bad)
            self.assertFalse(res["found"])
            self.assertEqual(res["relations"], {})

    def test_deterministic_output(self):
        self.assertEqual(kgr.lookup_cwe_graph("CWE-79"), kgr.lookup_cwe_graph("CWE-79"))

    def test_warm_lookup_p95_under_budget(self):
        budget_ms = self.cfg["lookup"]["timing_budget_ms"]
        ids = ["CWE-79", "CWE-89", "CWE-78", "CWE-119", "CWE-20"]
        kgr.lookup_cwe_graph("CWE-79")  # warm
        samples = []
        for i in range(100):
            t0 = time.perf_counter()
            kgr.lookup_cwe_graph(ids[i % len(ids)])
            samples.append((time.perf_counter() - t0) * 1000.0)
        samples.sort()
        p95 = samples[int(0.95 * (len(samples) - 1))]
        self.assertLess(p95, budget_ms)
        self.assertLessEqual(budget_ms, 50.0)
    def test_t2_missing_or_bad_config_raises_not_reported_as_unknown_id(self):
        with self.assertRaises(Exception):
            kgr.lookup_cwe_graph("CWE-79", config_path="/definitely/missing/nonexistent_config_xyz.json")
        res = kgr.lookup_cwe_graph("CWE-99999999")
        self.assertIs(res["found"], False)



class TestMitigationPack(unittest.TestCase):
    def test_mitigation_text_none_unless_hash_pinned(self):
        base_cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        self.assertIsNone(kgr.lookup_cwe_graph("CWE-79")["mitigation_text"])
        with tempfile.TemporaryDirectory() as td:
            tdp = pathlib.Path(td)
            pack = tdp / "pack.json"
            pack.write_text(json.dumps({"CWE-79": "Apply strict input validation and parameterized queries."}), encoding="utf-8")
            good_sha = hashlib.sha256(pack.read_bytes()).hexdigest()
            cases = [
                ({"path": None, "sha256": None}, False),
                ({"path": str(pack), "sha256": good_sha}, True),
                ({"path": str(pack), "sha256": "0" * 64}, False),
            ]
            for idx, (pack_cfg, want) in enumerate(cases):
                cfg = json.loads(json.dumps(base_cfg))
                cfg["lookup"]["mitigation_pack"] = pack_cfg
                cp = tdp / ("cfg_%d.json" % idx)
                cp.write_text(json.dumps(cfg), encoding="utf-8")
                got = kgr.lookup_cwe_graph("CWE-79", config_path=str(cp))["mitigation_text"]
                self.assertEqual(got is not None, want)


class TestSamplerWeights(unittest.TestCase):
    def test_weights_bounded_inverse_to_hub_and_no_order(self):
        cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        floor, ceiling = cfg["sampler"]["floor"], cfg["sampler"]["ceiling"]
        w = kgr.compute_sampling_weights()
        self.assertIsInstance(w, dict)
        self.assertNotIsInstance(w, (list, tuple))
        self.assertTrue(w)
        for k, v in w.items():
            self.assertIsInstance(k, str)
            self.assertIsInstance(v, float)
            self.assertGreaterEqual(v, floor - 1e-9)
            self.assertLessEqual(v, ceiling + 1e-9)
        # Degrees computed independently from kg_source.json edges
        src = json.loads((ROOT / "manifests" / "kg" / "kg_source.json").read_text(encoding="utf-8"))
        nodes = src["nodes"]
        deg = {n: 0 for n in w}
        for a, _b, c in src["edges"]:
            if nodes[a] in deg:
                deg[nodes[a]] += 1
            if nodes[c] in deg:
                deg[nodes[c]] += 1
        rare = min(deg, key=lambda n: deg[n])
        hub = max(deg, key=lambda n: deg[n])
        self.assertGreaterEqual(w[rare], w[hub])
    def test_t2_one_shot_generator_node_ids_materialized_once(self):
        w = kgr.compute_sampling_weights(node_ids=iter(["CWE-79", "CWE-89"]))
        self.assertIn("CWE-79", w)
        self.assertIn("CWE-89", w)
        self.assertGreater(len(w), 1)



class TestCosineHelper(unittest.TestCase):
    def test_pure_python_cosine(self):
        sim = kgr.cosine_similarity("Buffer Overflow via Heap Buffer", "buffer overflow via heap buffer")
        self.assertIsInstance(sim, float)
        self.assertAlmostEqual(sim, 1.0, places=9)
        self.assertEqual(kgr.cosine_similarity("alpha beta", "gamma delta"), 0.0)
        partial = kgr.cosine_similarity("buffer overflow heap", "buffer overflow stack")
        self.assertGreater(partial, 0.0)
        self.assertLess(partial, 1.0)
        src_text = (ROOT / "ops" / "kg_graph_rag.py").read_text(encoding="utf-8")
        self.assertNotIn("import sklearn", src_text)
        self.assertNotIn("from sklearn", src_text)


class TestTaskGeneratorAndCli(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        src = json.loads((ROOT / "manifests" / "kg" / "kg_source.json").read_text(encoding="utf-8"))
        cls.rels = set(src["rels"])
        cls.gmin = cls.cfg["generator"]["min_hops"]
        cls.gmax = cls.cfg["generator"]["max_hops"]

    def test_rows_kg_path_rubric_template_and_decontamination(self):
        rows = gen.build_tasks(10, 11)
        self.assertEqual(len(rows), 10)
        for r in rows:
            kp = r["kg_path"]
            self.assertTrue(all(isinstance(step, list) and len(step) == 3 for step in kp))
            self.assertGreaterEqual(len(kp), self.gmin)
            self.assertLessEqual(len(kp), self.gmax)
            self.assertGreaterEqual(len(kp), 2)
            self.assertLessEqual(len(kp), 4)
            for step in kp:
                self.assertIn(step[1], self.rels)
                self.assertNotEqual(step[1], "Mitigations")
            self.assertTrue(r["prompt"])
            self.assertEqual(r["rubric"]["required_chain"], kp)
            self.assertTrue(r["rubric"]["required_labels"])
            self.assertTrue(r["template_id"])
            self.assertIsInstance(r["skeleton_sha256"], str)
            self.assertEqual(len(r["skeleton_sha256"]), 64)
            int(r["skeleton_sha256"], 16)
            self.assertIs(r["train_only_template"], True)
        # Seed determinism
        self.assertEqual(gen.build_tasks(10, 11), gen.build_tasks(10, 11))
        # Decontamination by supplied prompt hash
        target = hashlib.sha256(rows[0]["prompt"].encode("utf-8")).hexdigest()
        filtered = gen.build_tasks(10, 11, decontam_hashes=[target])
        self.assertNotIn(target, [hashlib.sha256(r["prompt"].encode("utf-8")).hexdigest() for r in filtered])

    def test_cli_jsonl_manifest_determinism_and_negative_count(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = pathlib.Path(td)
            o1, o2 = tdp / "one.jsonl", tdp / "two.jsonl"
            self.assertEqual(gen.main(["--count", "6", "--seed", "4", "--out", str(o1)]), 0)
            self.assertEqual(gen.main(["--count", "6", "--seed", "4", "--out", str(o2)]), 0)
            self.assertEqual(o1.read_bytes(), o2.read_bytes())
            m1 = json.loads(pathlib.Path(str(o1) + ".manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(m1["jsonl_sha256"], hashlib.sha256(o1.read_bytes()).hexdigest())
            self.assertEqual(m1["count"], 6)
            rows = [json.loads(line) for line in o1.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 6)
            # Negative count must fail nonzero and write nothing
            neg = tdp / "neg.jsonl"
            with self.assertRaises(SystemExit) as ctx:
                gen.main(["--count", "-1", "--seed", "1", "--out", str(neg)])
            self.assertNotEqual(ctx.exception.code, 0)
            self.assertFalse(neg.exists())
            self.assertRaises(ValueError, gen.build_tasks, -1, 1)
    def test_t2_malformed_hash_file_fails_closed_and_uppercase_api_normalized(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bad_hashes.json"
            target = "a" * 64
            p.write_text('["' + target, encoding="utf-8")
            with self.assertRaises(ValueError):
                gen._load_hashes(p)
            p2 = Path(td) / "bad.txt"
            p2.write_text("not-a-sha256-hash\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                gen._load_hashes(p2)
        base = gen.build_tasks(1, 11)
        h = hashlib.sha256(base[0]["prompt"].encode("utf-8")).hexdigest().upper()
        rows = gen.build_tasks(5, 11, decontam_hashes=["  " + h + "  "])
        prompts = {r["prompt"] for r in rows}
        self.assertNotIn(base[0]["prompt"], prompts)

    def test_t2_attempt_exhaustion_and_bad_multiplier_fail_without_partial_output(self):
        import tempfile, json as _json
        cfg = gen.load_config(None)
        cfg["generator"]["max_attempts_multiplier"] = 0
        with tempfile.TemporaryDirectory() as td:
            cp = Path(td) / "cfg.json"
            cp.write_text(_json.dumps(cfg), encoding="utf-8")
            out = Path(td) / "out.jsonl"
            with self.assertRaises((ValueError, RuntimeError)):
                gen.build_tasks(1, 0, config_path=str(cp))
            with self.assertRaises((ValueError, RuntimeError)):
                gen.main(["--count", "1", "--seed", "0", "--out", str(out), "--config", str(cp)])
            self.assertFalse(out.exists(), "partial/empty output file must not be written on failure")



if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.argv = [sys.argv[0]]
    unittest.main()
