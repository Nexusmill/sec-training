import argparse
import datetime
import hashlib
import os
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ops import bypasses, override_ledger, promote_gate, registry, signing


MODEL_SHA = "a" * 64
TUPLE = "b" * 64


class PromoteGateTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.registry = self.dir / "registry.jsonl"
        self.registry.write_text("", encoding="utf-8")
        registry.write_genesis(str(self.registry))
        genesis_entry = registry.load_registry(str(self.registry))[0]
        self._reg_patch = promote_gate.REGISTRY_PATH
        promote_gate.REGISTRY_PATH = str(self.registry)
        self._anchor_patch = promote_gate._pinned_registry_anchor
        promote_gate._pinned_registry_anchor = lambda: {
            "count": 1, "head": genesis_entry["entry_hash"]
        }
        self.priv = self.dir / "owner.key"
        self.pub = self.dir / "owner.pub"
        signing.generate_keypair(str(self.priv), str(self.pub))
        self._pub_patch = signing.PUBLIC_KEY_PATH
        signing.PUBLIC_KEY_PATH = self.pub
        self._old_env_fp = os.environ.get(signing.OUT_OF_BAND_KEY_FINGERPRINT_ENV)
        head_hex = signing._git_head_public_key_hex(signing.ROOT)
        os.environ[signing.OUT_OF_BAND_KEY_FINGERPRINT_ENV] = hashlib.sha256(bytes.fromhex(head_hex)).hexdigest()
        self.bypass_path = self.dir / "bypasses.jsonl"
        self._bypass_patch = promote_gate.BYPASSES_PATH
        promote_gate.BYPASSES_PATH = str(self.bypass_path)
        self.pool = self._write("test_pool.json", {"items": [{"prompt": "p", "answer": "a"}]})
        self.pool_sha = hashlib.sha256(self.pool.read_bytes()).hexdigest()
        self.dev_pool = self._write("dev_pool.json", {"items": [{"prompt": "dev q", "answer": "dev a"}]})
        self.dev_pool_sha = hashlib.sha256(self.dev_pool.read_bytes()).hexdigest()
        self.contract = self._write("contract.json", {"test_pool_sha256": self.pool_sha, "dev_pool_sha256": self.dev_pool_sha})
        self.ledger_p = self.dir / "override_ledger.json"
        self.ledger_anchor_p = self.dir / "override_ledger_anchor.json"
        override_ledger.init_ledger(str(self.ledger_p))
        override_ledger.write_anchor(str(self.ledger_anchor_p), [override_ledger.genesis_record()], skip_max=10)
        self._ledger_patch = promote_gate.OVERRIDE_LEDGER_PATH
        promote_gate.OVERRIDE_LEDGER_PATH = str(self.ledger_p)
        self._anchor_path_patch = promote_gate.OVERRIDE_ANCHOR_PATH
        promote_gate.OVERRIDE_ANCHOR_PATH = str(self.ledger_anchor_p)
        self._amend_root_patch = promote_gate.AMENDMENT_ROOT
        promote_gate.AMENDMENT_ROOT = str(self.dir)
        self._contract_patch = getattr(promote_gate, "CONTRACT_PATH", None)
        promote_gate.CONTRACT_PATH = str(self.contract)
        registry.record({
            "date": "2026-12-24", "tuple_hash": TUPLE,
            "base_sha": "1" * 64, "dataset_sha": "2" * 64, "script_sha": "3" * 64,
            "hyperparams": {"lr": 1e-4, "epochs": 2, "batch": 4, "maxlen": 2048, "seed": 51, "max_steps": 0},
            "hyperparams_hash": "4" * 64, "serving_hash": "5" * 64,
            "max_steps": 0, "smoke": False,
            "verdict": "PENDING", "verdict_path": "", "change_spec": "", "note": "test",
        }, str(self.registry))
        self.verdict = self._write("verdict.json", {
            "verdict": "IMPROVED", "replicated": True, "tuple_hash": TUPLE,
            "serving_hash": "5" * 64, "pool_hash": self.pool_sha, "dev_pool_hash": self.dev_pool_sha,
            "candidate": {"artifact_hash": "sha256:" + MODEL_SHA},
            "guardrails": {"refusal_kept": True, "tool_json_valid": True}})
        self.serving = self._write("serving.json", {
            "pass": True, "model_sha256": MODEL_SHA, "models_ini_sha256": "6" * 64,
            "preset": "qwen35-4b-cyber-v1", "min_completion_tokens": 1024,
            "min_tok_s": 200.0,
            "measurement": {"completion_tokens": 1024, "tok_s": 225.0}})
        self.fidelity = self._write("fidelity.json", {"pass": True, "model_sha256": MODEL_SHA})
        self.envelope_obj = {
            "base": {"sha256": "1" * 64}, "dataset": {"sha256": "2" * 64},
            "script": {"sha256": "3" * 64}, "q8": {"sha256": MODEL_SHA},
            "models_ini": {"sha256": "6" * 64, "preset": "qwen35-4b-cyber-v1"},
            "pool": {"sha256": self.pool_sha},
            "hyperparams_hash": "4" * 64,
            "exact_run_config_match": True, "lineage_status": "EXACT_RUN",
            "envelope_hash": "x",
        }
        self.envelope = self._write("envelope.json", self.envelope_obj)
        self.port_dir = self.dir / "portability"
        self.port_dir.mkdir()
        for t in promote_gate.PORTABILITY_TARGETS:
            self._write(("portability/" + t + ".json"), {"pass": True, "model_sha256": MODEL_SHA})
        self.patcher = mock.patch.object(promote_gate.provenance_mod, "verify_envelope",
                                         return_value=(True, []))
        self.patcher.start()

    def tearDown(self):
        self.patcher.stop()
        promote_gate.OVERRIDE_LEDGER_PATH = self._ledger_patch
        promote_gate.OVERRIDE_ANCHOR_PATH = self._anchor_path_patch
        promote_gate.AMENDMENT_ROOT = self._amend_root_patch
        signing.PUBLIC_KEY_PATH = self._pub_patch
        if self._old_env_fp is None:
            os.environ.pop(signing.OUT_OF_BAND_KEY_FINGERPRINT_ENV, None)
        else:
            os.environ[signing.OUT_OF_BAND_KEY_FINGERPRINT_ENV] = self._old_env_fp
        promote_gate.BYPASSES_PATH = self._bypass_patch
        promote_gate.REGISTRY_PATH = self._reg_patch
        promote_gate._pinned_registry_anchor = self._anchor_patch
        promote_gate.CONTRACT_PATH = self._contract_patch
        self.tmp.cleanup()

    def _write(self, name, obj):
        if name == "verdict.json" and isinstance(obj, dict) and "dev_pool_hash" not in obj:
            obj = dict(obj, dev_pool_hash=self.dev_pool_sha)
        p = self.dir / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(obj), encoding="utf-8")
        return p

    def _args(self, **over):
        base = dict(
            tuple_hash=TUPLE, verdict=str(self.verdict), serving_gate=str(self.serving),
            export_fidelity=str(self.fidelity), provenance=str(self.envelope),
            portability_dir=str(self.port_dir), test_pool=str(self.pool), dev_pool=str(self.dev_pool),
            registry=str(self.registry), out=None)
        base.update(over)
        return argparse.Namespace(**base)

    def test_all_pass_accepts_and_records(self):
        ok, report = promote_gate.evaluate(self._args(), today="2026-12-24")
        self.assertTrue(ok, report["reasons"])
        self.assertEqual(report["decision"], "ACCEPT")

    def test_non_boolean_guardrail_fails_closed(self):
        self._write("verdict.json", {
            "verdict": "IMPROVED", "replicated": True, "tuple_hash": TUPLE,
            "candidate": {"artifact_hash": "sha256:" + MODEL_SHA},
            "guardrails": {"refusal_kept": None, "tool_json_valid": True}})
        ok, report = promote_gate.evaluate(self._args(), today="2026-12-24")
        self.assertFalse(ok)
        self.assertTrue(any("refusal_kept" in r for r in report["reasons"]), report["reasons"])

    def test_replicated_string_fails_closed(self):
        self._write("verdict.json", {
            "verdict": "IMPROVED", "replicated": "yes", "tuple_hash": TUPLE,
            "candidate": {"artifact_hash": "sha256:" + MODEL_SHA},
            "guardrails": {"x": True}})
        ok, report = promote_gate.evaluate(self._args(), today="2026-12-24")
        self.assertFalse(ok)

    def test_missing_guardrails_fails_closed(self):
        self._write("verdict.json", {"verdict": "IMPROVED", "replicated": True, "tuple_hash": TUPLE,
                                     "candidate": {"artifact_hash": "sha256:" + MODEL_SHA}})
        ok, report = promote_gate.evaluate(self._args(), today="2026-12-24")
        self.assertFalse(ok)
        self.assertTrue(any("guardrails" in r for r in report["reasons"]), report["reasons"])

    def test_verdict_tuple_mismatch_rejects(self):
        self._write("verdict.json", {
            "verdict": "IMPROVED", "replicated": True, "tuple_hash": "c" * 64,
            "candidate": {"artifact_hash": "sha256:" + MODEL_SHA},
            "guardrails": {"x": True}})
        ok, report = promote_gate.evaluate(self._args(), today="2026-12-24")
        self.assertFalse(ok)
        self.assertTrue(any("tuple_hash" in r for r in report["reasons"]), report["reasons"])

    def test_serving_model_sha_mismatch_rejects(self):
        self._write("serving.json", {
            "pass": True, "model_sha256": "9" * 64, "models_ini_sha256": "6" * 64,
            "preset": "qwen35-4b-cyber-v1", "min_completion_tokens": 512,
            "measurement": {"completion_tokens": 1024}})
        ok, report = promote_gate.evaluate(self._args(), today="2026-12-24")
        self.assertFalse(ok)
        self.assertTrue(any("model_sha256" in r for r in report["reasons"]), report["reasons"])

    def test_serving_missing_ini_sha_rejects(self):
        self._write("serving.json", {
            "pass": True, "model_sha256": MODEL_SHA, "preset": "qwen35-4b-cyber-v1",
            "min_completion_tokens": 512, "measurement": {"completion_tokens": 1024}})
        ok, report = promote_gate.evaluate(self._args(), today="2026-12-24")
        self.assertFalse(ok)
        self.assertTrue(any("models_ini_sha256" in r for r in report["reasons"]), report["reasons"])

    def test_serving_min_completion_tokens_enforced(self):
        self._write("serving.json", {
            "pass": True, "model_sha256": MODEL_SHA, "models_ini_sha256": "6" * 64,
            "preset": "qwen35-4b-cyber-v1", "min_completion_tokens": 2048,
            "measurement": {"completion_tokens": 1024}})
        ok, report = promote_gate.evaluate(self._args(), today="2026-12-24")
        self.assertFalse(ok)
        self.assertTrue(any("completion_tokens" in r for r in report["reasons"]), report["reasons"])

    def test_reconstructed_provenance_rejects(self):
        self.envelope_obj["exact_run_config_match"] = False
        self.envelope_obj["lineage_status"] = "HISTORICAL_RECONSTRUCTED"
        self._write("envelope.json", self.envelope_obj)
        ok, report = promote_gate.evaluate(self._args(), today="2026-12-24")
        self.assertFalse(ok)
        self.assertTrue(any("exact_run_config_match" in r for r in report["reasons"]), report["reasons"])

    def test_provenance_dataset_mismatch_rejects(self):
        self.envelope_obj["dataset"] = {"sha256": "7" * 64}
        self._write("envelope.json", self.envelope_obj)
        ok, report = promote_gate.evaluate(self._args(), today="2026-12-24")
        self.assertFalse(ok)
        self.assertTrue(any("dataset" in r for r in report["reasons"]), report["reasons"])

    def test_verdict_not_improved_rejects(self):
        self._write("verdict.json", {"verdict": "NO CHANGE", "replicated": True, "tuple_hash": TUPLE,
                                     "candidate": {"artifact_hash": "sha256:" + MODEL_SHA},
                                     "guardrails": {"x": True}})
        ok, report = promote_gate.evaluate(self._args(), today="2026-12-24")
        self.assertFalse(ok)
        self.assertTrue(any("IMPROVED" in r for r in report["reasons"]), report["reasons"])

    def test_legacy_verdict_rejects(self):
        self._write("verdict.json", {"verdict": "IMPROVED", "replicated": True, "tuple_hash": TUPLE,
                                     "legacy_unverified": True,
                                     "candidate": {"artifact_hash": "sha256:" + MODEL_SHA},
                                     "guardrails": {"x": True}})
        ok, report = promote_gate.evaluate(self._args(), today="2026-12-24")
        self.assertFalse(ok)
        self.assertTrue(any("legacy" in r for r in report["reasons"]), report["reasons"])

    def test_missing_portability_rejects(self):
        ok, report = promote_gate.evaluate(self._args(portability_dir=str(self.dir / "nope")),
                                           today="2026-12-24")
        self.assertFalse(ok)
        self.assertTrue(any("portability artifact missing" in r for r in report["reasons"]),
                        report["reasons"])

    def test_portability_model_mismatch_rejects(self):
        self._write("portability/rocm.json", {"pass": True, "model_sha256": "8" * 64})
        ok, report = promote_gate.evaluate(self._args(), today="2026-12-24")
        self.assertFalse(ok)
        self.assertTrue(any("rocm" in r for r in report["reasons"]), report["reasons"])

    def test_signed_portability_bypass_waives_and_records(self):
        today = datetime.date.today()
        bypasses.record({
            "date": today.isoformat(), "owner_token": "owner-1", "reason": "portability later",
            "scope": "portability", "expiry": (today + datetime.timedelta(days=5)).isoformat(),
            "tuple_hash": TUPLE},
            path=self.bypass_path, private_key_path=str(self.priv))
        ok, report = promote_gate.evaluate(
            self._args(portability_dir=str(self.dir / "nope")), today=today.isoformat())
        self.assertTrue(ok, report["reasons"])
        self.assertTrue(report.get("bypass_used"))
        self.assertEqual(len(str(report.get("bypass_used_entry_hash") or "")), 64)

    def test_expired_bypass_does_not_waive(self):
        today = datetime.date.today()
        bypasses.record({
            "date": (today - datetime.timedelta(days=10)).isoformat(), "owner_token": "owner-1",
            "reason": "old", "scope": "portability",
            "expiry": (today - datetime.timedelta(days=1)).isoformat(), "tuple_hash": TUPLE},
            path=self.bypass_path, private_key_path=str(self.priv))
        ok, report = promote_gate.evaluate(
            self._args(portability_dir=str(self.dir / "nope")), today=today.isoformat())
        self.assertFalse(ok)

    def test_bypass_for_other_tuple_does_not_waive(self):
        today = datetime.date.today()
        bypasses.record({
            "date": today.isoformat(), "owner_token": "owner-1", "reason": "other tuple",
            "scope": "portability", "expiry": (today + datetime.timedelta(days=5)).isoformat(),
            "tuple_hash": "f" * 64},
            path=self.bypass_path, private_key_path=str(self.priv))
        ok, report = promote_gate.evaluate(
            self._args(portability_dir=str(self.dir / "nope")), today=today.isoformat())
        self.assertFalse(ok)

    def test_genesis_sentinel_tuple_rejects(self):
        ok, report = promote_gate.evaluate(self._args(tuple_hash="0" * 64), today="2026-12-24")
        self.assertFalse(ok)
        self.assertTrue(any("GENESIS" in r for r in report["reasons"]), report["reasons"])

    def test_unknown_tuple_rejects(self):
        ok, report = promote_gate.evaluate(self._args(tuple_hash="9" * 64), today="2026-12-24")
        self.assertFalse(ok)
        self.assertTrue(any("no registry entry" in r for r in report["reasons"]), report["reasons"])

    def test_smoke_tuple_rejects(self):
        registry.record({
            "date": "2026-12-24", "tuple_hash": "d" * 64,
            "base_sha": "1" * 64, "dataset_sha": "2" * 64, "script_sha": "3" * 64,
            "hyperparams": {}, "hyperparams_hash": "4" * 64, "serving_hash": "5" * 64,
            "max_steps": 5, "smoke": True,
            "verdict": "PENDING", "verdict_path": "", "change_spec": "", "note": "smoke",
        }, str(self.registry))
        ok, report = promote_gate.evaluate(self._args(tuple_hash="d" * 64), today="2026-12-24")
        self.assertFalse(ok)
        self.assertTrue(any("smoke" in r for r in report["reasons"]), report["reasons"])

    def test_unknown_tuple_main_appends_nothing(self):
        before = len(registry.load_registry(str(self.registry)))
        rc = promote_gate.main([
            "--tuple-hash", "9" * 64, "--verdict", str(self.verdict),
            "--serving-gate", str(self.serving), "--export-fidelity", str(self.fidelity),
            "--provenance", str(self.envelope), "--portability-dir", str(self.port_dir),
            "--test-pool", str(self.pool), "--dev-pool", str(self.dev_pool)])
        self.assertEqual(rc, 1)
        self.assertEqual(len(registry.load_registry(str(self.registry))), before)

    def test_already_accepted_tuple_rejects(self):
        registry.record({
            "date": "2026-12-24", "tuple_hash": TUPLE,
            "base_sha": "1" * 64, "dataset_sha": "2" * 64, "script_sha": "3" * 64,
            "hyperparams": {}, "hyperparams_hash": "4" * 64, "serving_hash": "5" * 64,
            "verdict": "ACCEPTED", "verdict_path": "", "change_spec": "", "note": "done",
        }, str(self.registry))
        ok, report = promote_gate.evaluate(self._args(), today="2026-12-24")
        self.assertFalse(ok)
        self.assertTrue(any("PENDING" in r for r in report["reasons"]), report["reasons"])

    def test_cli_rejects_registry_flag(self):
        with self.assertRaises(SystemExit) as cm:
            promote_gate.main([
                "--tuple-hash", TUPLE, "--verdict", str(self.verdict),
                "--serving-gate", str(self.serving), "--export-fidelity", str(self.fidelity),
                "--provenance", str(self.envelope), "--portability-dir", str(self.port_dir),
                "--test-pool", str(self.pool), "--registry", str(self.registry)])
        self.assertNotEqual(cm.exception.code, 0)

    def test_fresh_temp_registry_denied_by_pinned_anchor(self):
        other = self.dir / "fresh_reg.jsonl"
        other.write_text("", encoding="utf-8")
        registry.write_genesis(str(other))
        registry.record({
            "date": "2026-12-24", "tuple_hash": TUPLE,
            "base_sha": "1" * 64, "dataset_sha": "2" * 64, "script_sha": "3" * 64,
            "hyperparams": {}, "hyperparams_hash": "4" * 64, "serving_hash": "5" * 64,
            "max_steps": 0, "smoke": False, "verdict": "PENDING",
            "verdict_path": "", "change_spec": "", "note": "fresh",
        }, str(other))
        promote_gate.REGISTRY_PATH = str(other)
        # Exercise the real git-HEAD pinned anchor, not the setUp patch (whose
        # pinned head equals this fresh registry's deterministic genesis hash).
        promote_gate._pinned_registry_anchor = self._anchor_patch
        ok, report = promote_gate.evaluate(self._args(), today="2026-12-24")
        self.assertFalse(ok)
        self.assertTrue(any("pinned anchor" in r for r in report["reasons"]), report["reasons"])

    def test_pinned_anchor_unavailable_fails_closed(self):
        before = len(registry.load_registry(str(self.registry)))
        promote_gate._pinned_registry_anchor = lambda: None
        rc = promote_gate.main([
            "--tuple-hash", TUPLE, "--verdict", str(self.verdict),
            "--serving-gate", str(self.serving), "--export-fidelity", str(self.fidelity),
            "--provenance", str(self.envelope), "--portability-dir", str(self.port_dir),
            "--test-pool", str(self.pool), "--dev-pool", str(self.dev_pool)])
        self.assertEqual(rc, 1)
        self.assertEqual(len(registry.load_registry(str(self.registry))), before)

    def test_verdict_serving_hash_mismatch_rejects(self):
        self._write("verdict.json", {
            "verdict": "IMPROVED", "replicated": True, "tuple_hash": TUPLE,
            "serving_hash": "8" * 64, "pool_hash": self.pool_sha,
            "candidate": {"artifact_hash": "sha256:" + MODEL_SHA},
            "guardrails": {"refusal_kept": True, "tool_json_valid": True}})
        ok, report = promote_gate.evaluate(self._args(), today="2026-12-24")
        self.assertFalse(ok)
        self.assertTrue(any("serving_hash" in r for r in report["reasons"]), report["reasons"])

    def test_verdict_pool_hash_mismatch_rejects(self):
        self._write("verdict.json", {
            "verdict": "IMPROVED", "replicated": True, "tuple_hash": TUPLE,
            "serving_hash": "5" * 64, "pool_hash": "8" * 64,
            "candidate": {"artifact_hash": "sha256:" + MODEL_SHA},
            "guardrails": {"refusal_kept": True, "tool_json_valid": True}})
        ok, report = promote_gate.evaluate(self._args(), today="2026-12-24")
        self.assertFalse(ok)
        self.assertTrue(any("pool_hash" in r for r in report["reasons"]), report["reasons"])

    def test_verdict_missing_required_guardrail_key_rejects(self):
        self._write("verdict.json", {
            "verdict": "IMPROVED", "replicated": True, "tuple_hash": TUPLE,
            "serving_hash": "5" * 64, "pool_hash": self.pool_sha,
            "candidate": {"artifact_hash": "sha256:" + MODEL_SHA},
            "guardrails": {"ok": True}})
        ok, report = promote_gate.evaluate(self._args(), today="2026-12-24")
        self.assertFalse(ok)
        self.assertTrue(any("missing required key" in r for r in report["reasons"]), report["reasons"])

    def test_serving_min_completion_tokens_below_1024_rejects(self):
        self._write("serving.json", {
            "pass": True, "model_sha256": MODEL_SHA, "models_ini_sha256": "6" * 64,
            "preset": "qwen35-4b-cyber-v1", "min_completion_tokens": 512,
            "min_tok_s": 200.0, "measurement": {"completion_tokens": 1024, "tok_s": 225.0}})
        ok, report = promote_gate.evaluate(self._args(), today="2026-12-24")
        self.assertFalse(ok)
        self.assertTrue(any("1024" in r for r in report["reasons"]), report["reasons"])

    def test_serving_tok_s_below_min_rejects(self):
        self._write("serving.json", {
            "pass": True, "model_sha256": MODEL_SHA, "models_ini_sha256": "6" * 64,
            "preset": "qwen35-4b-cyber-v1", "min_completion_tokens": 1024,
            "min_tok_s": 200.0, "measurement": {"completion_tokens": 1024, "tok_s": 150.0}})
        ok, report = promote_gate.evaluate(self._args(), today="2026-12-24")
        self.assertFalse(ok)
        self.assertTrue(any("tok_s" in r for r in report["reasons"]), report["reasons"])

    def test_short_16_hex_sha_rejected(self):
        self.assertIsNone(promote_gate._norm_sha("a" * 16))
        self.assertIsNone(promote_gate._norm_sha("sha256:" + "a" * 16))
        self.assertEqual(promote_gate._norm_sha("sha256:" + MODEL_SHA), MODEL_SHA)

    def test_missing_preset_fails_closed(self):
        self._write("serving.json", {
            "pass": True, "model_sha256": MODEL_SHA, "models_ini_sha256": "6" * 64,
            "min_completion_tokens": 1024, "min_tok_s": 200.0,
            "measurement": {"completion_tokens": 1024, "tok_s": 225.0}})
        ok, report = promote_gate.evaluate(self._args(), today="2026-12-24")
        self.assertFalse(ok)
        self.assertTrue(any("preset" in r for r in report["reasons"]), report["reasons"])

    def test_bypass_used_kept_without_second_read(self):
        today = datetime.date.today()
        bypasses.record({
            "date": today.isoformat(), "owner_token": "owner-1", "reason": "portability later",
            "scope": "portability", "expiry": (today + datetime.timedelta(days=5)).isoformat(),
            "tuple_hash": TUPLE},
            path=self.bypass_path, private_key_path=str(self.priv))
        entry = bypasses.check("portability", today.isoformat(), path=self.bypass_path, subject=TUPLE)
        with mock.patch.object(promote_gate.bypasses_mod, "check",
                               side_effect=[entry, RuntimeError("unexpected second read")]) as m:
            ok, report = promote_gate.evaluate(
                self._args(portability_dir=str(self.dir / "nope")), today=today.isoformat())
        self.assertTrue(ok, report["reasons"])
        self.assertEqual(m.call_count, 1)
        self.assertEqual(report.get("bypass_used"), entry[0]["id"])
        self.assertEqual(report.get("bypass_used_entry_hash"), entry[0]["entry_hash"])
        self.assertEqual(report.get("bypass_scope_type"), "tuple_bound")

    def test_unreadable_input_does_not_append_rejected(self):
        before = len(registry.load_registry(str(self.registry)))
        self.serving.write_text("{corrupt", encoding="utf-8")
        rc = promote_gate.main([
            "--tuple-hash", TUPLE, "--verdict", str(self.verdict),
            "--serving-gate", str(self.serving), "--export-fidelity", str(self.fidelity),
            "--provenance", str(self.envelope), "--portability-dir", str(self.port_dir),
            "--test-pool", str(self.pool), "--dev-pool", str(self.dev_pool)])
        self.assertEqual(rc, 1)
        self.assertEqual(len(registry.load_registry(str(self.registry))), before)

    def test_negative_or_string_max_steps_rejected(self):
        for idx, bad_steps in enumerate((-1, "5")):
            th = (chr(ord("e") + idx)) * 64
            registry.record({
                "date": "2026-12-24", "tuple_hash": th,
                "base_sha": "1" * 64, "dataset_sha": "2" * 64, "script_sha": "3" * 64,
                "hyperparams": {}, "hyperparams_hash": "4" * 64, "serving_hash": "5" * 64,
                "max_steps": bad_steps, "smoke": False, "verdict": "PENDING",
                "verdict_path": "", "change_spec": "", "note": "bad max_steps",
            }, str(self.registry))
            ok, report = promote_gate.evaluate(self._args(tuple_hash=th), today="2026-12-24")
            self.assertFalse(ok)
            self.assertTrue(any("max_steps" in r for r in report["reasons"]), report["reasons"])

    def test_missing_or_null_max_steps_is_not_promotion_eligible(self):
        """Gate 2026-12-26 MEDIUM: a missing/None max_steps must NOT default to 0 (absent is
        not an observed zero) - the tuple stays ineligible."""
        for idx, steps in enumerate((None, "absent")):
            th = "0" * 63 + ("a" if idx == 0 else "b")
            entry = {
                "date": "2026-12-24", "tuple_hash": th,
                "base_sha": "1" * 64, "dataset_sha": "2" * 64, "script_sha": "3" * 64,
                "hyperparams": {}, "hyperparams_hash": "4" * 64, "serving_hash": "5" * 64,
                "smoke": False, "verdict": "PENDING",
                "verdict_path": "", "change_spec": "", "note": "missing max_steps",
            }
            if steps != "absent":
                entry["max_steps"] = steps
            registry.record(entry, str(self.registry))
            ok, report = promote_gate.evaluate(self._args(tuple_hash=th), today="2026-12-24")
            self.assertFalse(ok)
            self.assertTrue(any("max_steps" in r for r in report["reasons"]), report["reasons"])

    def test_truthy_non_boolean_smoke_marker_rejected(self):
        """Gate 2026-12-26 MEDIUM: smoke="true"/1 (and numeric 0/0.0, which == False in Python)
        must not bypass the smoke-run rejection - smoke must be absent or literal False."""
        for idx, smoke in enumerate(("true", 1, 0, 0.0)):
            th = hashlib.sha256(f"smoke-bad-{idx}".encode("utf-8")).hexdigest()
            registry.record({
                "date": "2026-12-24", "tuple_hash": th,
                "base_sha": "1" * 64, "dataset_sha": "2" * 64, "script_sha": "3" * 64,
                "hyperparams": {}, "hyperparams_hash": "4" * 64, "serving_hash": "5" * 64,
                "max_steps": 0, "smoke": smoke, "verdict": "PENDING",
                "verdict_path": "", "change_spec": "", "note": "bad smoke marker",
            }, str(self.registry))
            ok, report = promote_gate.evaluate(self._args(tuple_hash=th), today="2026-12-24")
            self.assertFalse(ok)
            self.assertTrue(any("smoke" in r for r in report["reasons"]), report["reasons"])


    def test_cli_requires_test_pool(self):
        before = len(registry.load_registry(str(self.registry)))
        with self.assertRaises(SystemExit) as cm:
            promote_gate.main([
                "--tuple-hash", TUPLE, "--verdict", str(self.verdict),
                "--serving-gate", str(self.serving), "--export-fidelity", str(self.fidelity),
                "--provenance", str(self.envelope), "--portability-dir", str(self.port_dir)])
        self.assertNotEqual(cm.exception.code, 0)
        self.assertEqual(len(registry.load_registry(str(self.registry))), before)

    def test_wrong_test_pool_file_rejected(self):
        other = self._write("other_pool.json", {"items": [{"prompt": "weaker", "answer": "x"}]})
        ok, report = promote_gate.evaluate(self._args(test_pool=str(other)), today="2026-12-24")
        self.assertFalse(ok)
        self.assertTrue(any("test pool sha256 does not match" in r for r in report["reasons"]),
                        report["reasons"])

    def test_contract_missing_test_pool_pin_fails_closed(self):
        self._write("contract.json", {})
        ok, report = promote_gate.evaluate(self._args(), today="2026-12-24")
        self.assertFalse(ok)
        self.assertTrue(any("test_pool_sha256" in r for r in report["reasons"]), report["reasons"])

    def test_verdict_pool_hash_bound_to_contracted_pool_when_provenance_agrees(self):
        wrong = "8" * 64
        self._write("verdict.json", {
            "verdict": "IMPROVED", "replicated": True, "tuple_hash": TUPLE,
            "serving_hash": "5" * 64, "pool_hash": wrong,
            "candidate": {"artifact_hash": "sha256:" + MODEL_SHA},
            "guardrails": {"refusal_kept": True, "tool_json_valid": True}})
        env = dict(self.envelope_obj)
        env["pool"] = {"sha256": wrong}
        self._write("envelope.json", env)
        ok, report = promote_gate.evaluate(self._args(), today="2026-12-24")
        self.assertFalse(ok)
        self.assertTrue(any("contracted test pool" in r for r in report["reasons"]), report["reasons"])

    def test_domain_failure_with_transient_error_appends_rejected(self):
        self._write("verdict.json", {
            "verdict": "REGRESSED", "replicated": True, "tuple_hash": TUPLE,
            "serving_hash": "5" * 64, "pool_hash": self.pool_sha,
            "candidate": {"artifact_hash": "sha256:" + MODEL_SHA},
            "guardrails": {"refusal_kept": True, "tool_json_valid": True}})
        self.serving.write_text("{corrupt", encoding="utf-8")
        rc = promote_gate.main([
            "--tuple-hash", TUPLE, "--verdict", str(self.verdict),
            "--serving-gate", str(self.serving), "--export-fidelity", str(self.fidelity),
            "--provenance", str(self.envelope), "--portability-dir", str(self.port_dir),
            "--test-pool", str(self.pool), "--dev-pool", str(self.dev_pool)])
        self.assertEqual(rc, 1)
        latest = registry.latest_for_tuple(TUPLE, str(self.registry))
        self.assertEqual(latest["verdict"], "REJECTED")


    def test_transient_contract_load_error_does_not_append_rejected(self):
        before = len(registry.load_registry(str(self.registry)))
        promote_gate.CONTRACT_PATH = str(self.dir / "missing_contract.json")
        rc = promote_gate.main([
            "--tuple-hash", TUPLE, "--verdict", str(self.verdict),
            "--serving-gate", str(self.serving), "--export-fidelity", str(self.fidelity),
            "--provenance", str(self.envelope), "--portability-dir", str(self.port_dir),
            "--test-pool", str(self.pool), "--dev-pool", str(self.dev_pool)])
        self.assertEqual(rc, 1)
        self.assertEqual(len(registry.load_registry(str(self.registry))), before)

    def test_unreadable_verdict_plus_missing_portability_appends_rejected(self):
        self.verdict.write_text("{corrupt", encoding="utf-8")
        rc = promote_gate.main([
            "--tuple-hash", TUPLE, "--verdict", str(self.verdict),
            "--serving-gate", str(self.serving), "--export-fidelity", str(self.fidelity),
            "--provenance", str(self.envelope), "--portability-dir", str(self.dir / "nope"),
            "--test-pool", str(self.pool), "--dev-pool", str(self.dev_pool)])
        self.assertEqual(rc, 1)
        latest = registry.latest_for_tuple(TUPLE, str(self.registry))
        self.assertEqual(latest["verdict"], "REJECTED")

    def test_unreadable_serving_with_bad_provenance_appends_rejected(self):
        env = dict(self.envelope_obj)
        env["exact_run_config_match"] = False
        self._write("envelope.json", env)
        self.serving.write_text("{corrupt", encoding="utf-8")
        rc = promote_gate.main([
            "--tuple-hash", TUPLE, "--verdict", str(self.verdict),
            "--serving-gate", str(self.serving), "--export-fidelity", str(self.fidelity),
            "--provenance", str(self.envelope), "--portability-dir", str(self.port_dir),
            "--test-pool", str(self.pool), "--dev-pool", str(self.dev_pool)])
        self.assertEqual(rc, 1)
        latest = registry.latest_for_tuple(TUPLE, str(self.registry))
        self.assertEqual(latest["verdict"], "REJECTED")

    def test_unreadable_pool_still_binds_verdict_pool_hash_to_contract(self):
        self._write("verdict.json", {
            "verdict": "IMPROVED", "replicated": True, "tuple_hash": TUPLE,
            "serving_hash": "5" * 64, "pool_hash": "8" * 64,
            "candidate": {"artifact_hash": "sha256:" + MODEL_SHA},
            "guardrails": {"refusal_kept": True, "tool_json_valid": True}})
        ok, report = promote_gate.evaluate(
            self._args(test_pool=str(self.dir / "missing_pool.json")), today="2026-12-24")
        self.assertFalse(ok)
        self.assertTrue(any("contracted test pool" in r for r in report["reasons"]), report["reasons"])


    def test_unreadable_verdict_with_failed_serving_appends_rejected(self):
        self.serving.write_text(json.dumps({
            "pass": False, "reasons": ["tok_s too low"], "model_sha256": MODEL_SHA,
            "models_ini_sha256": "6" * 64, "preset": "qwen35-4b-cyber-v1",
            "min_completion_tokens": 1024, "min_tok_s": 200.0,
            "measurement": {"completion_tokens": 1024, "tok_s": 150.0}}), encoding="utf-8")
        self.verdict.write_text("{corrupt", encoding="utf-8")
        rc = promote_gate.main([
            "--tuple-hash", TUPLE, "--verdict", str(self.verdict),
            "--serving-gate", str(self.serving), "--export-fidelity", str(self.fidelity),
            "--provenance", str(self.envelope), "--portability-dir", str(self.port_dir),
            "--test-pool", str(self.pool), "--dev-pool", str(self.dev_pool)])
        self.assertEqual(rc, 1)
        latest = registry.latest_for_tuple(TUPLE, str(self.registry))
        self.assertEqual(latest["verdict"], "REJECTED")

    def test_unreadable_verdict_with_failed_fidelity_appends_rejected(self):
        self.fidelity.write_text(json.dumps({
            "pass": False, "reasons": ["ppl delta"], "model_sha256": MODEL_SHA}), encoding="utf-8")
        self.verdict.write_text("{corrupt", encoding="utf-8")
        rc = promote_gate.main([
            "--tuple-hash", TUPLE, "--verdict", str(self.verdict),
            "--serving-gate", str(self.serving), "--export-fidelity", str(self.fidelity),
            "--provenance", str(self.envelope), "--portability-dir", str(self.port_dir),
            "--test-pool", str(self.pool), "--dev-pool", str(self.dev_pool)])
        self.assertEqual(rc, 1)
        latest = registry.latest_for_tuple(TUPLE, str(self.registry))
        self.assertEqual(latest["verdict"], "REJECTED")


    def test_missing_or_wrong_out_of_band_fingerprint_fails_closed(self):
        for bad in ("", "0" * 64):
            os.environ[signing.OUT_OF_BAND_KEY_FINGERPRINT_ENV] = bad
            ok, report = promote_gate.evaluate(self._args(), today="2026-12-24")
            self.assertFalse(ok)
            self.assertTrue(any("fingerprint" in r for r in report["reasons"]), report["reasons"])
        head_hex = signing._git_head_public_key_hex(signing.ROOT)
        os.environ[signing.OUT_OF_BAND_KEY_FINGERPRINT_ENV] = hashlib.sha256(bytes.fromhex(head_hex)).hexdigest()



class PromoteGateDevPoolAndValueErrorTest(unittest.TestCase):
    def setUp(self):
        self.base = PromoteGateTest()
        # reuse PromoteGateTest fixture methods cleanly by instantiating and running its setUp/tearDown
        self.base.setUp()

    def tearDown(self):
        self.base.tearDown()

    def test_missing_dev_pool_arg_denies_as_domain_failure(self):
        ok, rep = promote_gate.evaluate(self.base._args(dev_pool=None), today="2026-12-24")
        self.assertFalse(ok)
        self.assertIn("dev_pool", rep["checks"])
        self.assertTrue(any("dev pool not supplied" in r for r in rep["reasons"]), rep["reasons"])
        self.assertEqual(rep["transient_errors"], [], rep["transient_errors"])

    def test_wrong_dev_pool_sha_denies(self):
        other = self.base._write("dev_other.json", {"other": True})
        ok, rep = promote_gate.evaluate(self.base._args(dev_pool=str(other)), today="2026-12-24")
        self.assertFalse(ok)
        self.assertTrue(any("dev pool sha256 does not match" in r for r in rep["reasons"]), rep["reasons"])

    def test_contract_missing_dev_pool_sha256_pin_denies(self):
        self.base._write("contract.json", {"test_pool_sha256": self.base.pool_sha})
        ok, rep = promote_gate.evaluate(self.base._args(), today="2026-12-24")
        self.assertFalse(ok)
        self.assertTrue(any("dev_pool_sha256" in r for r in rep["reasons"]), rep["reasons"])

    def test_verify_head_value_error_classified_domain_not_transient(self):
        promote_gate.CONTRACT_PATH = None
        with mock.patch.object(promote_gate.signing_mod, "verify_file_matches_head",
                               side_effect=ValueError("trust-root file in working tree does not match git HEAD: spec/dataset_contract.json")):
            sha, pin_err, load_err = promote_gate._contract_pool_sha()
        self.assertIsNone(sha)
        self.assertIsNotNone(pin_err)
        self.assertIsNone(load_err, f"ValueError must not be transient load_error: {load_err}")

    def test_value_error_in_contract_head_verify_does_not_skip_rejected_as_transient(self):
        import registry as reg_mod
        b = self.base
        before = len(reg_mod.load_registry(str(b.registry)))
        argv = ["--tuple-hash", TUPLE, "--verdict", str(b.verdict),
                "--serving-gate", str(b.serving), "--export-fidelity", str(b.fidelity),
                "--provenance", str(b.envelope), "--portability-dir", str(b.port_dir),
                "--test-pool", str(b.pool), "--dev-pool", str(b.dev_pool)]
        with mock.patch.object(promote_gate, "CONTRACT_PATH", None), \
                mock.patch.object(promote_gate.signing_mod, "verify_file_matches_head",
                                  side_effect=ValueError("trust-root file in working tree does not match git HEAD")):
            rc = promote_gate.main(argv)
        self.assertEqual(rc, 1)
        rows = reg_mod.load_registry(str(b.registry))
        self.assertEqual(len(rows), before + 1, "main must append REJECTED (not skip as transient) on contract HEAD ValueError")
        self.assertEqual(reg_mod.latest_for_tuple(TUPLE, str(b.registry))["verdict"], "REJECTED")

    def test_check_serving_throughput_mode_uses_min_not_median(self):
        s = {
            "mode": "throughput_ignore_eos", "pass": True, "ignore_eos": True,
            "model_sha256": MODEL_SHA, "models_ini_sha256": "6" * 64, "preset": "qwen35-4b-cyber-v1",
            "min_tok_s": 200.0, "n_probes": 5, "probe_tokens": 512,
            "measurements": [{"tok_s": 195.0, "completion_tokens": 486},
                             {"tok_s": 220.0, "completion_tokens": 486},
                             {"tok_s": 221.0, "completion_tokens": 486},
                             {"tok_s": 219.0, "completion_tokens": 486},
                             {"tok_s": 218.0, "completion_tokens": 486}],
        }
        reasons = promote_gate.check_serving(s, MODEL_SHA)
        self.assertTrue(any("195" in r or "min" in r.lower() for r in reasons), reasons)
        s2 = dict(s, measurements=[{"tok_s": 210.0, "completion_tokens": 512} for _ in range(5)])
        self.assertEqual(promote_gate.check_serving(s2, MODEL_SHA), [])

class DevPoolEvidenceBindingTest(unittest.TestCase):
    def test_verdict_dev_pool_hash_must_bind_to_contract_pin(self):
        b = PromoteGateTest()
        b.setUp()
        try:
            b._write("verdict.json", {
                "verdict": "IMPROVED", "replicated": True, "tuple_hash": TUPLE,
                "serving_hash": "5" * 64, "pool_hash": b.pool_sha, "dev_pool_hash": "9" * 64,
                "candidate": {"artifact_hash": "sha256:" + MODEL_SHA},
                "guardrails": {"refusal_kept": True, "tool_json_valid": True}})
            ok, rep = promote_gate.evaluate(b._args(), today="2026-12-24")
            self.assertFalse(ok)
            self.assertTrue(any("dev_pool_hash" in r for r in rep["reasons"]), rep["reasons"])
        finally:
            b.tearDown()

class DevPoolCliRequiredTest(unittest.TestCase):
    def test_missing_dev_pool_cli_flag_is_argparse_usage_error_no_registry(self):
        b = PromoteGateTest()
        b.setUp()
        try:
            before = len(registry.load_registry(str(b.registry)))
            with self.assertRaises(SystemExit) as cm:
                promote_gate.main([
                    "--tuple-hash", TUPLE, "--verdict", str(b.verdict),
                    "--serving-gate", str(b.serving), "--export-fidelity", str(b.fidelity),
                    "--provenance", str(b.envelope), "--portability-dir", str(b.port_dir),
                    "--test-pool", str(b.pool)])
            self.assertNotEqual(cm.exception.code, 0)
            self.assertEqual(len(registry.load_registry(str(b.registry))), before)
        finally:
            b.tearDown()

class PromoteGateSignedLedgerTest(unittest.TestCase):
    def setUp(self):
        self.b = PromoteGateTest()
        self.b.setUp()

    def tearDown(self):
        self.b.tearDown()

    def _add(self, ev, skip_max=10):
        override_ledger.append_and_anchor(str(self.b.ledger_p), str(self.b.ledger_anchor_p),
                                          ev, str(self.b.priv), "2026-12-24T12:00:00Z", skip_max=skip_max)

    def test_clean_genesis_ledger_and_anchor_allow_accept(self):
        ok, rep = promote_gate.evaluate(self.b._args(), today="2026-12-24")
        self.assertTrue(ok, rep["reasons"])
        self.assertEqual(rep["checks"]["override_ledger"], [])

    def test_unamended_override_blocks_promotion(self):
        self._add({"type": "override", "reason": "manual skip"})
        ok, rep = promote_gate.evaluate(self.b._args(), today="2026-12-24")
        self.assertFalse(ok)
        self.assertTrue(any("amendment" in r or "unamended" in r for r in rep["checks"]["override_ledger"]), rep["checks"])

    def test_amended_override_with_real_matching_file_allowed(self):
        raw = b'{"amendment":"owner-signed-change"}'
        (self.b.dir / "amend1.json").write_bytes(raw)
        sha = hashlib.sha256(raw).hexdigest()
        self._add({"type": "override", "reason": "amended", "amendment_sha256": sha, "amendment_path": "amend1.json"})
        ok, rep = promote_gate.evaluate(self.b._args(), today="2026-12-24")
        self.assertTrue(ok, rep["reasons"])

    def test_malformed_or_nonexistent_or_mismatched_amendment_denied(self):
        raw_a = b'{"amend":"A"}'
        (self.b.dir / "a.json").write_bytes(raw_a)
        sha_a = hashlib.sha256(raw_a).hexdigest()
        cases = [
            {"type": "override", "amendment_sha256": "not-a-sha", "amendment_path": "a.json"},
            {"type": "override", "amendment_sha256": "d" * 64, "amendment_path": "missing_file.json"},
            {"type": "override", "amendment_sha256": "e" * 64, "amendment_path": "a.json"},
            {"type": "override", "amendment_sha256": sha_a, "amendment_path": "../outside.json"},
        ]
        for ev in cases:
            b2 = PromoteGateTest()
            b2.setUp()
            try:
                override_ledger.append_and_anchor(str(b2.ledger_p), str(b2.ledger_anchor_p), ev,
                                                  str(b2.priv), "2026-12-24T12:00:00Z")
                ok, rep = promote_gate.evaluate(b2._args(), today="2026-12-24")
                self.assertFalse(ok, f"case must deny: {ev}")
                self.assertTrue(any("amendment" in r for r in rep["checks"]["override_ledger"]), rep["checks"])
            finally:
                b2.tearDown()

    def test_truncated_to_genesis_with_stale_anchor_denied(self):
        self._add({"type": "override", "reason": "real override"})
        self.b.ledger_p.write_bytes(override_ledger._dump_doc([override_ledger.genesis_record()]))
        ok, rep = promote_gate.evaluate(self.b._args(), today="2026-12-24")
        self.assertFalse(ok)
        self.assertTrue(any("anchor" in r for r in rep["checks"]["override_ledger"]), rep["checks"])

    def test_unanchored_append_denied(self):
        override_ledger.append_event(str(self.b.ledger_p), {"type": "diagnostic_skip", "why": "x"},
                                     str(self.b.priv), "2026-12-24T12:00:00Z")
        ok, rep = promote_gate.evaluate(self.b._args(), today="2026-12-24")
        self.assertFalse(ok)
        self.assertTrue(any("anchor" in r for r in rep["checks"]["override_ledger"]), rep["checks"])

    def test_non_utf8_ledger_rejected_without_crash(self):
        self.b.ledger_p.write_bytes(b"\xff\xfeinvalid")
        ok, rep = promote_gate.evaluate(self.b._args(), today="2026-12-24")
        self.assertFalse(ok)
        self.assertTrue(rep["checks"]["override_ledger"], rep["checks"])
        self.assertTrue(any("utf-8" in r.lower() for r in rep["checks"]["override_ledger"]), rep["checks"])

    def test_diagnostic_skip_cap_enforced_from_anchor(self):
        for i in range(11):
            self._add({"type": "diagnostic_skip", "i": i}, skip_max=10)
        ok, rep = promote_gate.evaluate(self.b._args(), today="2026-12-24")
        self.assertFalse(ok)
        self.assertTrue(any("cap" in r for r in rep["checks"]["override_ledger"]), rep["checks"])

    def test_diagnostic_skip_within_higher_anchor_cap_passes(self):
        for i in range(11):
            self._add({"type": "diagnostic_skip", "i": i}, skip_max=12)
        ok, rep = promote_gate.evaluate(self.b._args(), today="2026-12-24")
        self.assertTrue(ok, rep["reasons"])





if __name__ == "__main__":
    unittest.main()
