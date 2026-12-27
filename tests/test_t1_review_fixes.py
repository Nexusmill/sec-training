import json
import unittest
from unittest import mock

from ops import promote_gate


def valid_tput(**over):
    base = {
        "mode": "throughput_ignore_eos", "pass": True, "ignore_eos": True,
        "model_sha256": "a" * 64, "models_ini_sha256": "6" * 64, "preset": "qwen35-4b-cyber-v1",
        "min_tok_s": 200.0, "n_probes": 5, "probe_tokens": 512,
        "measurements": [{"tok_s": 220.0, "completion_tokens": 486} for _ in range(5)],
    }
    base.update(over)
    return base


class ThroughputAndSnapshotGateTest(unittest.TestCase):
    def test_missing_ignore_eos_rejected(self):
        s = valid_tput()
        s.pop("ignore_eos")
        self.assertTrue(promote_gate.check_serving(s, "a" * 64), "omitted ignore_eos must not pass")

    def test_spec_486_sanity_boundary_passes_and_below_fails(self):
        self.assertEqual(promote_gate.check_serving(valid_tput(), "a" * 64), [])
        m_bad = [{"tok_s": 220.0, "completion_tokens": 485} for _ in range(5)]
        self.assertTrue(promote_gate.check_serving(valid_tput(measurements=m_bad), "a" * 64))

    def test_malformed_or_missing_min_tok_s_rejected(self):
        for bad in ("not-a-number", True, float("nan"), float("inf")):
            s = valid_tput(min_tok_s=bad)
            reasons = promote_gate.check_serving(s, "a" * 64)
            self.assertTrue(any("min_tok_s" in r and "finite" in r for r in reasons), reasons)
        s = valid_tput()
        s.pop("min_tok_s")
        self.assertTrue(promote_gate.check_serving(s, "a" * 64), "missing min_tok_s must not silently pass")

    def test_probe_count_mismatch_rejected(self):
        s = valid_tput(n_probes=5, measurements=[{"tok_s": 220.0, "completion_tokens": 486}])
        self.assertTrue(promote_gate.check_serving(s, "a" * 64))

    def test_contract_pins_read_from_single_verified_snapshot(self):
        args = type("A", (), {})()
        args.tuple_hash = "b" * 64
        args.test_pool = "x"
        args.dev_pool = "y"
        args.verdict = "v"
        args.serving_gate = "s"
        args.export_fidelity = "e"
        args.provenance = "p"
        args.portability_dir = None
        raw_c1 = json.dumps({"test_pool_sha256": "t" * 64, "dev_pool_sha256": "d" * 64}).encode("utf-8")
        raw_c2 = json.dumps({"test_pool_sha256": "u" * 64, "dev_pool_sha256": "e" * 64}).encode("utf-8")
        calls = {"n": 0}
        def fake(rel, path=None, root=None):
            if rel != "spec/dataset_contract.json":
                # Ledger anchor HEAD read also uses verify_file_matches_head — not a dataset contract read
                return json.dumps({"count": 0, "head": "0" * 64}).encode("utf-8")
            calls["n"] += 1
            return raw_c1 if calls["n"] == 1 else raw_c2
        with mock.patch.object(promote_gate, "CONTRACT_PATH", None), \
                mock.patch.object(promote_gate.signing_mod, "verify_file_matches_head", side_effect=fake), \
                mock.patch.object(promote_gate, "_file_sha256", side_effect=lambda p: ("t" * 64 if p == "x" else "d" * 64)), \
                mock.patch.object(promote_gate, "_tuple_known", return_value=(None, "unknown tuple")), \
                mock.patch.object(promote_gate, "_pinned_registry_anchor", return_value=None), \
                mock.patch.object(promote_gate.signing_mod, "require_out_of_band_fingerprint"):
            promote_gate.evaluate(args)
        self.assertEqual(calls["n"], 1, f"contract verified {calls['n']} times; must read ONE immutable snapshot")


    def test_probe_tokens_1_never_allows_zero_completion(self):
        m0 = [{"tok_s": 220.0, "completion_tokens": 0} for _ in range(5)]
        reasons = promote_gate.check_serving(valid_tput(probe_tokens=1, measurements=m0), "a" * 64)
        self.assertTrue(reasons, "probe_tokens=1 with 0 completion tokens must be rejected (floor >= 1)")
        m1 = [{"tok_s": 220.0, "completion_tokens": 1} for _ in range(5)]
        self.assertEqual(promote_gate.check_serving(valid_tput(probe_tokens=1, measurements=m1), "a" * 64), [])

    def test_ledger_transient_io_error_classified_transient_not_domain(self):
        args = type("A", (), {})()
        args.tuple_hash = "b" * 64
        args.test_pool = "x"; args.dev_pool = "y"
        args.verdict = "v"; args.serving_gate = "s"; args.export_fidelity = "e"
        args.provenance = "p"; args.portability_dir = None
        raw_c = json.dumps({"test_pool_sha256": "t" * 64, "dev_pool_sha256": "d" * 64}).encode("utf-8")
        with mock.patch.object(promote_gate, "CONTRACT_PATH", None), \
                mock.patch.object(promote_gate.signing_mod, "verify_file_matches_head", return_value=raw_c), \
                mock.patch.object(promote_gate, "_file_sha256", side_effect=lambda p: ("t" * 64 if p == "x" else "d" * 64)), \
                mock.patch.object(promote_gate, "_tuple_known", return_value=(None, "unknown tuple")), \
                mock.patch.object(promote_gate, "_pinned_registry_anchor", return_value=None), \
                mock.patch.object(promote_gate.signing_mod, "require_out_of_band_fingerprint"), \
                mock.patch.object(promote_gate.override_ledger_mod, "verify_for_gate",
                                  return_value=("io_error", ["override ledger unreadable (I/O error): temporary storage outage"], [], {"diagnostic_only_skip_max": 10})):
            _ok, rep = promote_gate.evaluate(args)
        self.assertTrue(rep["checks"].get("override_ledger"), rep["checks"])
        self.assertTrue(rep["transient_errors"], rep)
        for r in rep["checks"]["override_ledger"]:
            if "unreadable" in r or "I/O" in r:
                self.assertIn(r, rep["transient_errors"], f"ledger I/O reason not in transient_errors: {r}")
                self.assertNotIn(r, rep["domain_failures"], f"ledger I/O reason misclassified as domain failure: {r}")


if __name__ == "__main__":
    unittest.main()
