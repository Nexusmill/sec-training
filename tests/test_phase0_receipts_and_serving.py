import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from ops import pre_train_gate, signing, reexec_audit, ingest_license_gate, serving_bench_gate, promote_gate


class ReceiptsAndThroughputInteropTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.priv = self.d / "k"
        self.pub = self.d / "k.pub"
        signing.generate_keypair(str(self.priv), str(self.pub))
        self.orig_pub = signing.PUBLIC_KEY_PATH
        signing.PUBLIC_KEY_PATH = self.pub
        self.pol = {"min_verified_traces": 2, "reexec_audit_n": 400, "reexec_audit_min_pass": 0.975}
        self.cfg = {"min_train_rows": 2}
        self.ds = self.d / "ds.jsonl"
        self.ds.write_text('{"a":1}\n{"a":2}\n', encoding="utf-8")
        # Audit outcomes: 390 True + 10 False (400 rows)
        self.aud = reexec_audit.build_signed_report([True] * 390 + [False] * 10, 1, self.priv)
        self.aud_p = self.d / "audit.json"
        self.aud_p.write_text(json.dumps(self.aud), encoding="utf-8")
        # License manifest valid for train (use repo policy file)
        self.lic_man = self.d / "lic.json"
        self.lic_man.write_text(json.dumps({
            "sources": [{"id": "s1", "repo_url": "https://example.invalid/r", "commit_sha": "abc123",
                         "wrapper_spdx": "MIT", "components": [{"name": "c", "spdx": "MIT"}]}]
        }), encoding="utf-8")

    def tearDown(self):
        signing.PUBLIC_KEY_PATH = self.orig_pub
        self.tmp.cleanup()

    def _receipts(self, teacher="local_open_weight", with_clearance=False):
        r = {"reexec_audit_path": str(self.aud_p), "license_manifest_path": str(self.lic_man),
             "teacher_kind": teacher}
        if with_clearance:
            pl = {"permitted_for_training": True, "teacher": "api-x"}
            cl = dict(pl, signature=signing.sign(str(self.priv), signing.canonical_record_bytes(pl)))
            cp = self.d / "clear.json"
            cp.write_text(json.dumps(cl), encoding="utf-8")
            r["legal_clearance_path"] = str(cp)
        rp = self.d / "receipts.json"
        rp.write_text(json.dumps(r), encoding="utf-8")
        return str(rp)

    def test_receipt_verifier_positive_and_fail_closed_cases(self):
        pol = dict(self.pol, license_policy_path=str(Path(pre_train_gate.__file__).resolve().parent.parent / "spec" / "license_policy.json"))
        ok, why = pre_train_gate.verified_sft_receipts_check(str(self.ds), self.cfg, pol, self._receipts())
        self.assertTrue(ok, why)
        ok2, why2 = pre_train_gate.verified_sft_receipts_check(str(self.ds), self.cfg, pol, None)
        self.assertFalse(ok2)
        # min_train_rows below policy floor -> deny
        ok3, why3 = pre_train_gate.verified_sft_receipts_check(str(self.ds), {"min_train_rows": 1}, pol, self._receipts())
        self.assertFalse(ok3)
        # Non-local teacher without signed legal clearance -> deny; with signed clearance -> pass
        ok4, _ = pre_train_gate.verified_sft_receipts_check(str(self.ds), self.cfg, pol, self._receipts(teacher="paid_api"))
        self.assertFalse(ok4)
        ok5, w5 = pre_train_gate.verified_sft_receipts_check(str(self.ds), self.cfg, pol, self._receipts(teacher="paid_api", with_clearance=True))
        self.assertTrue(ok5, w5)

    def test_throughput_producer_consumer_interop_and_ignore_eos_payload(self):
        # Pure report builder from producer used by serving_bench_gate --throughput-ignore-eos
        meas = [{"tok_s": 220.0, "completion_tokens": 512} for _ in range(5)]
        rep = serving_bench_gate.build_ignore_eos_report(
            model_sha="a" * 64, ini_sha="b" * 64, preset="qwen35-4b-cyber-v1",
            min_tok_s=200.0, probe_tokens=512, measurements=meas, base_pass=True)
        self.assertEqual(rep["mode"], "throughput_ignore_eos")
        self.assertTrue(rep["ignore_eos"])
        self.assertNotIn("min_completion_tokens", rep)
        # Consumer promote_gate.check_serving accepts spec-compliant 486-token variant and full 512 variant
        self.assertEqual(promote_gate.check_serving(rep, "a" * 64), [])
        rep_bad = serving_bench_gate.build_ignore_eos_report(
            model_sha="a" * 64, ini_sha="b" * 64, preset="qwen35-4b-cyber-v1",
            min_tok_s=200.0, probe_tokens=512,
            measurements=[{"tok_s": 195.0, "completion_tokens": 512}] + meas[:4], base_pass=True)
        self.assertFalse(rep_bad["pass"])
        self.assertTrue(promote_gate.check_serving(rep_bad, "a" * 64))


if __name__ == "__main__":
    unittest.main()
