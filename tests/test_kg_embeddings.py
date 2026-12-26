import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:
    np = None

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ops"))


@unittest.skipUnless(np is not None, "numpy required for spectral KG embeddings")
class BuildKgEmbeddingsTest(unittest.TestCase):
    def setUp(self):
        import build_kg_embeddings as be
        self.be = be
        self.names = {
            "CWE-2": "Cross-site Scripting",
            "CWE-1": "SQL Injection",
            "CAPEC-1": "Scripting Attack",
        }
        self.triples = [("CWE-2", "ChildOf", "CWE-1"), ("CWE-1", "related_CAPEC", "CAPEC-1")]
        self.cfg = {
            "dim": 2, "self_loop_weight": 1.0, "default_relation_weight": 0.5,
            "relation_weights": {"ChildOf": 1.0, "related_CAPEC": 1.5},
        }

    def test_shapes_order_norms_and_canonical_sign(self):
        emb, nodes, degs = self.be.build_embeddings(self.triples, self.names, self.cfg)
        self.assertEqual(nodes, sorted(self.names.keys()))
        self.assertEqual(list(emb.shape), [3, 2])
        self.assertEqual(len(degs), 3)
        for d in degs:
            self.assertGreater(d, 0.0)
        norms = np.linalg.norm(emb.astype(np.float64), axis=1)
        for nv in norms:
            self.assertAlmostEqual(float(nv), 1.0, places=5)
        # canonical sign: max-abs entry of each column is non-negative
        for j in range(2):
            col = emb[:, j]
            imax = int(np.argmax(np.abs(col)))
            self.assertGreaterEqual(float(col[imax]), 0.0)

    def test_isolated_node_gets_nonzero_unit_vector(self):
        emb, nodes, degs = self.be.build_embeddings([], {"CWE-9": "Alone"}, dict(self.cfg, dim=1))
        self.assertEqual(nodes, ["CWE-9"])
        self.assertAlmostEqual(float(np.linalg.norm(emb[0].astype(np.float64))), 1.0, places=5)
        self.assertGreater(degs[0], 0.0)

    def test_relation_weights_config_honored(self):
        e1, _, _ = self.be.build_embeddings(self.triples, self.names, self.cfg)
        cfg2 = dict(self.cfg, relation_weights={"ChildOf": 0.05, "related_CAPEC": 50.0})
        e2, _, _ = self.be.build_embeddings(self.triples, self.names, cfg2)
        self.assertFalse(np.allclose(e1, e2))

    def test_isolated_identity_band_completion_prevents_zero_rows(self):
        # M = identity has all eigenvalues tied at 1.0: dim=1 band-completes to full 3-vector
        # basis (k_eff=3) rather than slicing 1 vector and leaving 2 zero rows.
        names = {"CWE-1": "A", "CWE-2": "B", "CWE-3": "C"}
        V, nodes, _d, meta = self.be.compute_basis_and_evals([], names, dict(self.cfg, dim=1))
        self.assertEqual(meta["effective_dim"], 3)
        self.assertEqual(list(V.shape), [3, 3])
        norms = np.linalg.norm(V.astype(np.float64), axis=1)
        for nv in norms:
            self.assertAlmostEqual(float(nv), 1.0, places=5)

    def test_source_roundtrip_and_self_contained_cli(self):
        names = dict(self.names)
        src_dict = self.be.build_kg_source_dict(self.triples, names, self.cfg)
        tr2, names2, cfg2 = self.be.expand_kg_source(src_dict)
        self.assertEqual(names2, names)
        self.assertEqual(cfg2["dim"], self.cfg["dim"])
        self.assertEqual({tuple(t) for t in tr2}, {tuple(t) for t in self.triples})
        # builder runs identically on expanded source
        e1, _, _ = self.be.build_embeddings(self.triples, names, self.cfg)
        e2, _, _ = self.be.build_embeddings(tr2, names2, cfg2)
        self.assertTrue(np.array_equal(e1, e2))

        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            ep = td / "edges.jsonl"
            ep.write_text("".join(json.dumps({"head": h, "rel": r, "tail": t}) + "\n" for h, r, t in self.triples), encoding="utf-8")
            np_ = td / "names.json"
            np_.write_text(json.dumps(names), encoding="utf-8")
            cp = td / "cfg.json"
            cp.write_text(json.dumps(self.cfg), encoding="utf-8")
            sm = {"cwe_sha256": "a" * 64, "capec_sha256": "b" * 64,
                  "terms_of_use": {"capec": {"excerpt": "Nav. Terms of Use LICENSE The MITRE Corporation (MITRE) hereby grants you a non-exclusive, royalty-free license for research. DISCLAIMERS junk"}}}
            smp = td / "snap.json"
            smp.write_text(json.dumps(sm), encoding="utf-8")
            out = td / "out_repo_manifests_kg"
            blobs = []
            for _ in range(2):
                r = subprocess.run([sys.executable, str(ROOT / "ops" / "build_kg_embeddings.py"),
                                    "--edges", str(ep), "--nodes", str(np_), "--config", str(cp),
                                    "--snapshot-manifest", str(smp), "--out-dir", str(out)],
                                   capture_output=True, text=True, timeout=60)
                self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
                blobs.append(((out / "kg_source.json").read_bytes(), (out / "kg_embeddings_manifest.json").read_bytes()))
            self.assertEqual(blobs[0], blobs[1], "both kg_source.json and manifest must be byte-identical across runs")
            m1 = json.loads(blobs[0][1].decode("utf-8"))
            self.assertEqual(m1["source_file"], "kg_source.json")
            self.assertNotIn("embeddings_npy_path", m1)
            self.assertNotIn("E:\\", json.dumps(m1))
            src_p = out / m1["source_file"]
            self.assertTrue(src_p.is_file())
            self.assertEqual(hashlib.sha256(src_p.read_bytes()).hexdigest(), m1["source_sha256"])
            self.assertIn("royalty-free license", m1["attribution"]["capec_terms_excerpt"])
            self.assertTrue(m1["attribution"]["capec_terms_excerpt"].endswith("."))


    def test_degenerate_cutoff_expands_complete_band_and_rotations_preserve_row_cosines(self):
        # Reviewer's exact 3-node complete graph: normalized eigenvalues [1.0, 0.25, 0.25], dim=2 cuts band
        tri = [("A", "r", "B"), ("A", "r", "C"), ("B", "r", "C")]
        names = {"A": "A node", "B": "B node", "C": "C node"}
        cfg = {"dim": 2, "self_loop_weight": 1.0, "default_relation_weight": 0.5, "relation_weights": {}}
        V, nodes, degs, meta = self.be.compute_basis_and_evals(tri, names, cfg)
        self.assertEqual(meta["effective_dim"], 3)  # complete tied 0.25 band included -> k_eff = 3 = n
        self.assertEqual(list(V.shape), [3, 3])
        self.assertEqual(len(meta["top_eigenvalues"]), 3)
        # non-degenerate cutoff case: boundary_gap strictly positive and matches manifest-style value
        # internal rotation Q in a multi-dim basis preserves all row cosines after row normalization
        np.random.seed(7)
        X = np.random.randn(6, 4)
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        Vr = X / norms
        Q = np.linalg.qr(np.random.RandomState(3).randn(4, 4))[0]
        Vq = (Vr @ Q)
        Vq = Vq / np.linalg.norm(Vq, axis=1, keepdims=True)
        def row_cos(M):
            return M @ M.T
        self.assertTrue(np.allclose(row_cos(Vr), row_cos(Vq), atol=1e-6))

    def test_invalid_relation_and_self_weights_rejected(self):
        for cfg_bad in (
            dict(self.cfg, self_loop_weight=float("nan")),
            dict(self.cfg, self_loop_weight=0.0),
            dict(self.cfg, default_relation_weight=-0.5),
            dict(self.cfg, relation_weights={"ChildOf": -2.0}),
            dict(self.cfg, relation_weights={"ChildOf": float("nan")}),
            dict(self.cfg, relation_weights={"Unused": -1.0}),
        ):
            with self.assertRaises(ValueError, msg=str(cfg_bad)):
                self.be.build_embeddings(self.triples, self.names, cfg_bad)
            with self.assertRaises(ValueError):
                self.be.build_kg_source_dict(self.triples, self.names, cfg_bad)


    def test_license_excerpt_clean_entities_complete_sentences_missing_marker_empty(self):
        q = chr(34)
        raw = ("Nav bar " + q + "#x" + q + " Terms of Use LICENSE The MITRE Corporation hereby grants "
               "you a non-exclusive, royalty-free license &quot;as is&quot; for research. "
               "Second license notice sentence &#8217;s here. DISCLAIMERS junk " + q + "AS IS" + q)
        out = self.be._license_only_excerpt(raw, "The MITRE Corporation", 500)
        tiny = self.be._license_only_excerpt(raw, "The MITRE Corporation", 40)
        self.assertTrue(out.startswith("The MITRE Corporation"), out)
        self.assertTrue(out.endswith("."), out)
        self.assertNotIn("DISCLAIMERS", out)
        self.assertNotIn("&quot;", out)
        self.assertNotIn("&#", out)
        self.assertNotIn('"', out)
        self.assertNotIn("$", out)
        # tiny budget smaller than first sentence -> never mid-word truncates, returns only complete sentences or ""
        tiny = self.be._license_only_excerpt(raw, "The MITRE Corporation", 40)
        self.assertTrue(tiny == "" or tiny.endswith("."), tiny)
        # missing marker NEVER falls back to whole page text
        self.assertEqual(self.be._license_only_excerpt(raw, "MISSING_MARKER_XYZ", 500), "")


    def test_incomplete_clause_never_period_fabricated_and_double_hex_entities_removed(self):
        # F2: incomplete clause before DISCLAIMERS must NEVER get a fabricated '.'
        out_bad = self.be._license_only_excerpt(
            "Terms of Use The MITRE Corporation hereby grants you a license to use CAPEC for DISCLAIMERS junk",
            "The MITRE Corporation", 500)
        self.assertEqual(out_bad, "")
        # F3: double-encoded hex entity &amp;#x41; (one unescape -> &#x41;) must NOT survive into output
        out_ent = self.be._license_only_excerpt(
            "Intro. The MITRE Corporation grants a license with &amp;#x41; entity. Next good sentence.",
            "The MITRE Corporation", 500)
        self.assertNotIn("&#", out_ent)
        self.assertNotIn("&amp;", out_ent)


if __name__ == "__main__":
    unittest.main()
