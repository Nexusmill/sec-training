import argparse
import datetime
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ops import bypasses, promote_gate, provenance, registry


class PromoteGateTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.registry = self.dir / "registry.jsonl"
        self.registry.write_text("", encoding="utf-8")
        registry.write_genesis(str(self.registry))
        self.secret = self.dir / "owner.key"
        self.secret.write_bytes(b"promote-test-owner-secret")
        self.bypass_path = self.dir / "bypasses.jsonl"
        self.verdict = self._write("verdict.json", {
            "verdict": "IMPROVED", "replicated": True,
            "guardrails": {"refusal_kept": True, "tool_json_valid": True}})
        self.serving = self._write("serving.json", {"pass": True})
        self.fidelity = self._write("fidelity.json", {"pass": True})
        self.envelope = self._write("envelope.json", {"envelope_hash": "x"})
        self.port_dir = self.dir / "portability"
        self.port_dir.mkdir()
        for t in promote_gate.PORTABILITY_TARGETS:
            self._write(("portability/" + t + ".json"), {"pass": True})
        # promote_gate imports the ops/ provenance module top-level (sys.path has ops/)
        self.patcher = mock.patch.object(promote_gate.provenance_mod, "verify_envelope",
                                         return_value=(True, []))
        self.patcher.start()
        registry.record({
            "date": "2026-12-24", "tuple_hash": "a" * 64,
            "base_sha": "b" * 64, "dataset_sha": "c" * 64, "script_sha": "d" * 64,
            "hyperparams": {}, "hyperparams_hash": "e" * 64, "serving_hash": "f" * 64,
            "verdict": "PENDING", "verdict_path": "", "change_spec": "", "note": "test",
        }, str(self.registry))

    def tearDown(self):
        self.patcher.stop()
        self.tmp.cleanup()

    def _write(self, name, obj):
        p = self.dir / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(obj), encoding="utf-8")
        return p

    def _args(self, **over):
        base = dict(
            tuple_hash="a" * 64, verdict=str(self.verdict), serving_gate=str(self.serving),
            export_fidelity=str(self.fidelity), provenance=str(self.envelope),
            portability_dir=str(self.port_dir), registry=str(self.registry),
            bypasses=str(self.bypass_path), bypass_secret=str(self.secret),
            date="2026-12-24", out=None)
        base.update(over)
        return argparse.Namespace(**base)

    def test_genesis_sentinel_tuple_rejects(self):
        ok, report = promote_gate.evaluate(self._args(tuple_hash="0" * 64))
        self.assertFalse(ok)
        self.assertTrue(any("GENESIS" in r for r in report["reasons"]), report["reasons"])

    def test_unknown_tuple_main_appends_nothing(self):
        before = len(registry.load_registry(str(self.registry)))
        rc = promote_gate.main([
            "--tuple-hash", "9" * 64, "--verdict", str(self.verdict),
            "--serving-gate", str(self.serving), "--export-fidelity", str(self.fidelity),
            "--provenance", str(self.envelope), "--portability-dir", str(self.port_dir),
            "--registry", str(self.registry), "--bypasses", str(self.bypass_path),
            "--bypass-secret", str(self.secret), "--date", "2026-12-24"])
        self.assertEqual(rc, 1)
        self.assertEqual(len(registry.load_registry(str(self.registry))), before)

    def test_unknown_tuple_rejects(self):
        ok, report = promote_gate.evaluate(self._args(tuple_hash="9" * 64))
        self.assertFalse(ok)
        self.assertTrue(any("no registry entry" in r for r in report["reasons"]), report["reasons"])

    def test_all_pass_accepts_and_records(self):
        ok, report = promote_gate.evaluate(self._args())
        self.assertTrue(ok, report["reasons"])
        self.assertEqual(report["decision"], "ACCEPT")

    def test_non_boolean_guardrail_fails_closed(self):
        self._write("verdict.json", {
            "verdict": "IMPROVED", "replicated": True,
            "guardrails": {"refusal_kept": None, "tool_json_valid": True}})
        ok, report = promote_gate.evaluate(self._args())
        self.assertFalse(ok)
        self.assertTrue(any("refusal_kept" in r for r in report["reasons"]), report["reasons"])

    def test_missing_guardrails_fails_closed(self):
        self._write("verdict.json", {"verdict": "IMPROVED", "replicated": True})
        ok, report = promote_gate.evaluate(self._args())
        self.assertFalse(ok)
        self.assertTrue(any("guardrails" in r for r in report["reasons"]), report["reasons"])

    def test_verdict_not_improved_rejects(self):
        self._write("verdict.json", {"verdict": "NO CHANGE", "replicated": True,
                                     "guardrails": {"x": True}})
        ok, report = promote_gate.evaluate(self._args())
        self.assertFalse(ok)
        self.assertTrue(any("IMPROVED" in r for r in report["reasons"]), report["reasons"])

    def test_legacy_verdict_rejects(self):
        self._write("verdict.json", {"verdict": "IMPROVED", "replicated": True,
                                     "legacy_unverified": True, "guardrails": {"x": True}})
        ok, report = promote_gate.evaluate(self._args())
        self.assertFalse(ok)
        self.assertTrue(any("legacy" in r for r in report["reasons"]), report["reasons"])

    def test_missing_portability_rejects(self):
        ok, report = promote_gate.evaluate(self._args(portability_dir=str(self.dir / "nope")))
        self.assertFalse(ok)
        self.assertTrue(any("portability artifact missing" in r for r in report["reasons"]),
                        report["reasons"])

    def test_signed_portability_bypass_waives(self):
        today = datetime.date.today()
        bypasses.record({
            "date": today.isoformat(), "owner_token": "owner-1", "reason": "portability later",
            "scope": "portability", "expiry": (today + datetime.timedelta(days=5)).isoformat()},
            path=self.bypass_path, secret_path=self.secret)
        ok, report = promote_gate.evaluate(
            self._args(portability_dir=str(self.dir / "nope"), date=today.isoformat()))
        self.assertTrue(ok, report["reasons"])


if __name__ == "__main__":
    unittest.main()
