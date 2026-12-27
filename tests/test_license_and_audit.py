import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from ops import ingest_license_gate as ilg, reexec_audit, signing


class LicenseGateTest(unittest.TestCase):
    def setUp(self):
        self.priv = None
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.pol = self.d / "policy.json"
        self.pol.write_text(json.dumps({
            "train_allowed_spdx": ["MIT", "Apache-2.0", "BSD-3-Clause", "CC0-1.0"],
            "eval_only_extra_spdx": ["CC-BY-4.0"],
            "forbidden_spdx_substrings": ["NC", "AGPL", "GPL-", "SSPL"],
        }), encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def _man(self, wsp="MIT", csp="Apache-2.0"):
        return {"sources": [{"id": "s1", "repo_url": "https://example.invalid/r", "commit_sha": "abc123",
                             "wrapper_spdx": wsp, "components": [{"name": "liba", "spdx": csp}]}]}

    def test_train_and_eval_scopes_and_forbidden(self):
        ok, _ = ilg.evaluate_manifest(self._man(), str(self.pol), scope="train")
        self.assertTrue(ok)
        ok2, _ = ilg.evaluate_manifest(self._man(csp="CC-BY-4.0"), str(self.pol), scope="train")
        self.assertFalse(ok2, "eval-only SPDX must not pass train scope")
        ok3, _ = ilg.evaluate_manifest(self._man(csp="CC-BY-4.0"), str(self.pol), scope="internal_readonly_eval")
        self.assertTrue(ok3, "CC-BY-4.0 allowed for internal_readonly_eval scope")
        for bad in ("CC-BY-NC-4.0", "AGPL-3.0", "GPL-3.0", "UNKNOWN", "NOASSERTION", None, ""):
            okb, rep = ilg.evaluate_manifest(self._man(csp=bad), str(self.pol), scope="train")
            self.assertFalse(okb, f"{bad} must be denied")
            self.assertTrue(rep["problems"])

    def test_missing_components_unknown_scope_and_cli_receipt(self):
        m = self._man()
        m["sources"][0]["components"] = []
        ok, _ = ilg.evaluate_manifest(m, str(self.pol), scope="train")
        self.assertFalse(ok, "empty transitive components fails closed")
        ok2, _ = ilg.evaluate_manifest(self._man(), str(self.pol), scope="bogus")
        self.assertFalse(ok2)
        mp = self.d / "m.json"
        mp.write_text(json.dumps(self._man()), encoding="utf-8")
        out = self.d / "receipt.json"
        rc = ilg.main(["--manifest", str(mp), "--policy", str(self.pol), "--scope", "train", "--out", str(out)])
        self.assertEqual(rc, 0)
        rec = json.loads(out.read_text(encoding="utf-8"))
        self.assertTrue(rec["ok"] and rec["manifest_sha256"])


class WilsonAndAuditTest(unittest.TestCase):
    def test_exact_boundary_values(self):
        self.assertAlmostEqual(reexec_audit.wilson_lower_95(388, 400), 0.9483, places=4)
        self.assertLess(reexec_audit.wilson_lower_95(388, 400), 0.95)
        self.assertAlmostEqual(reexec_audit.wilson_lower_95(389, 400), 0.9514, places=4)
        self.assertAlmostEqual(reexec_audit.wilson_cc_lower_95(389, 400), 0.9499, places=4)
        self.assertAlmostEqual(reexec_audit.wilson_cc_lower_95(390, 400), 0.9530, places=4)
        for bad in ((401, 400), (-1, 400), (1, 0)):
            with self.assertRaises(ValueError):
                reexec_audit.wilson_lower_95(*bad)

    def test_audit_report_verify_signature_and_counts(self):
        tmp = tempfile.TemporaryDirectory()
        try:
            d = Path(tmp.name)
            priv, pub = d / "k", d / "k.pub"
            signing.generate_keypair(str(priv), str(pub))
            orig = signing.PUBLIC_KEY_PATH
            signing.PUBLIC_KEY_PATH = pub
            try:
                contract = {"reexec_audit_n": 400, "reexec_audit_min_pass": 0.975}
                good_doc = reexec_audit.build_signed_report([True] * 390 + [False] * 10, 7, priv)
                ok, probs = reexec_audit.verify_audit_doc(good_doc, contract)
                self.assertTrue(ok, probs)
                # 389/400 passes 97.25% but CC Wilson lower 0.9499 < 0.95 -> fails
                doc389 = reexec_audit.build_signed_report([True] * 389 + [False] * 11, 7, priv)
                ok2, p2 = reexec_audit.verify_audit_doc(doc389, contract)
                self.assertFalse(ok2)
                self.assertTrue(any("Wilson" in p or "pass rate" in p for p in p2), p2)
                # forged signature -> fails
                bad = dict(good_doc, signature="0" * 128)
                ok3, _ = reexec_audit.verify_audit_doc(bad, contract)
                self.assertFalse(ok3)
            finally:
                signing.PUBLIC_KEY_PATH = orig
        finally:
            tmp.cleanup()


def test_evaluate_manifest_raw_bytes_input_exact_hash_and_bad_bytes():
    import hashlib
    with tempfile.TemporaryDirectory() as td:
        pol = Path(td) / "policy.json"
        pol.write_text(json.dumps({
            "train_allowed_spdx": ["MIT", "Apache-2.0"],
            "eval_only_extra_spdx": [],
            "forbidden_spdx_substrings": ["GPL"],
        }), encoding="utf-8")
        man = {"sources": [{"id": "s1", "repo_url": "https://example.invalid/r", "commit_sha": "abc123",
                            "wrapper_spdx": "MIT", "components": [{"name": "liba", "spdx": "MIT"}]}]}
        raw = json.dumps(man).encode("utf-8")
        ok, rep = ilg.evaluate_manifest(raw, str(pol), scope="train")
        assert ok, rep["problems"]
        assert rep["manifest_sha256"] == hashlib.sha256(raw).hexdigest(), rep
        ok_bad, rep_bad = ilg.evaluate_manifest(b"{not valid json", str(pol), scope="train")
        assert not ok_bad and rep_bad["problems"]


if __name__ == "__main__":
    unittest.main()
