import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from ops import override_ledger, program_contract, signing


def base_payload():
    return {"min_verified_tasks": 1000, "min_verified_traces": 15000, "reexec_audit_min_pass": 0.975,
            "reexec_audit_n": 400, "kl_max": 0.2, "g_veto_rate_max": 0.02, "eval_window_steps": 50,
            "r_veto_reward": -5.0, "lambda_min": 1.0, "lambda_max": 10.0, "benign_refusal_max": 0.02,
            "diagnostic_only_skip_max": 10, "superiority_delta": 0.05, "non_inferiority_margin": -0.05,
            "min_tok_s_4b": 200.0, "min_tok_s_14b_32b": None, "budget_ceiling_usd": 500.0,
            "dataset_v4_frozen": True, "dataset_v4_train_sha256": "c" * 64}


class ProgramContractUnitTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.priv = self.d / "o.key"
        self.pub = self.d / "o.pub"
        signing.generate_keypair(str(self.priv), str(self.pub))
        self._orig_pub = signing.PUBLIC_KEY_PATH
        signing.PUBLIC_KEY_PATH = self.pub

    def tearDown(self):
        signing.PUBLIC_KEY_PATH = self._orig_pub
        self.tmp.cleanup()

    def _write_env(self, env):
        p = self.d / "c.json"
        p.write_text(json.dumps(env, indent=2), encoding="utf-8")
        return str(p)

    def test_valid_signed_contract_loads(self):
        p = self._write_env(program_contract.make_envelope(base_payload(), str(self.priv)))
        got, err = program_contract.load_program_contract(p, expected_head=False)
        self.assertIsNone(err, err)
        self.assertEqual(got["min_verified_traces"], 15000)
        self.assertIsNone(got["min_tok_s_14b_32b"])

    def test_tampered_payload_after_signing_refused(self):
        env = program_contract.make_envelope(base_payload(), str(self.priv))
        env["payload"]["kl_max"] = 99.0
        _g, err = program_contract.load_program_contract(self._write_env(env), expected_head=False)
        self.assertIsNotNone(err)
        self.assertIn("signature", err)

    def test_missing_or_null_required_numeric_refused(self):
        for key in ("kl_max", "g_veto_rate_max", "r_veto_reward", "lambda_min", "eval_window_steps"):
            bad = base_payload()
            bad.pop(key, None)
            _g, err = program_contract.load_program_contract(
                self._write_env(program_contract.make_envelope(bad, str(self.priv))), expected_head=False)
            self.assertIsNotNone(err, f"missing {key} must fail")
            bad2 = base_payload()
            bad2[key] = None
            _g, err2 = program_contract.load_program_contract(
                self._write_env(program_contract.make_envelope(bad2, str(self.priv))), expected_head=False)
            self.assertIsNotNone(err2, f"null {key} must fail")

    def test_nan_inf_values_refused(self):
        for v in (float("nan"), float("inf")):
            bad = base_payload()
            bad["kl_max"] = v
            _g, err = program_contract.load_program_contract(
                self._write_env(program_contract.make_envelope(bad, str(self.priv))), expected_head=False)
            self.assertIsNotNone(err)


class OverrideLedgerUnitTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.priv = self.d / "o.key"
        self.pub = self.d / "o.pub"
        signing.generate_keypair(str(self.priv), str(self.pub))
        self._orig_pub = signing.PUBLIC_KEY_PATH
        signing.PUBLIC_KEY_PATH = self.pub
        self.ledger = self.d / "ledger.jsonl"
        override_ledger.init_ledger(str(self.ledger))

    def tearDown(self):
        signing.PUBLIC_KEY_PATH = self._orig_pub
        self.tmp.cleanup()

    def test_genesis_and_append_chain_verifies(self):
        ok, reasons, ents = override_ledger.verify_chain(str(self.ledger))
        self.assertTrue(ok, reasons)
        self.assertEqual(len(ents), 1)
        override_ledger.append_event(str(self.ledger), {"type": "diagnostic_skip", "n": 1},
                                     str(self.priv), "2026-12-26T00:00:00Z")
        override_ledger.append_event(str(self.ledger), {"type": "override", "amendment_sha256": "a" * 64},
                                     str(self.priv), "2026-12-26T00:01:00Z")
        ok, reasons, ents = override_ledger.verify_chain(str(self.ledger))
        self.assertTrue(ok, reasons)
        self.assertEqual(len(ents), 3)
        self.assertEqual(ents[2]["prev_hash"], ents[1]["entry_hash"])

    def test_tampered_event_breaks_chain(self):
        override_ledger.append_event(str(self.ledger), {"type": "diagnostic_skip", "n": 1},
                                     str(self.priv), "2026-12-26T00:00:00Z")
        txt = self.ledger.read_text(encoding="utf-8")
        self.ledger.write_text(txt.replace('"n": 1', '"n": 2'), encoding="utf-8")
        ok, reasons, _ = override_ledger.verify_chain(str(self.ledger))
        self.assertFalse(ok)
        self.assertTrue(reasons)

    def test_missing_ledger_fails_closed(self):
        ok, reasons, _ = override_ledger.verify_chain(str(self.d / "nope.jsonl"))
        self.assertFalse(ok)
        self.assertTrue(reasons)


if __name__ == "__main__":
    unittest.main()
