import json
import hashlib
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))

from ops import pre_train_gate, signing, reexec_audit
from test_registry_gate import GateTestCase


def _git_commit_all(repo):
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "upd"], check=True, capture_output=True)


def base_policy(**over):
    p = {"dataset_v4_frozen": True, "dataset_v4_train_sha256": "0" * 64,
         "min_verified_traces": 2, "reexec_audit_n": 400, "reexec_audit_min_pass": 0.975,
         "verified_sft_phase_name": "verified_sft"}
    p.update(over)
    return p


class Phase0DatasetPolicyTest(unittest.TestCase):
    def setUp(self):
        self.b = GateTestCase()
        self.b.setUp()
        self.repo = Path(pre_train_gate.TRUST_ROOT)
        self.pol_path = self.repo / "spec" / "phase0_dataset_policy.json"

    def tearDown(self):
        self.b.tearDown()

    def _write_pol(self, pol, commit=True):
        self.pol_path.write_text(json.dumps(pol, indent=2), encoding="utf-8")
        if commit:
            _git_commit_all(self.repo)

    def test_real_frozen_sha_denied_in_evaluate_and_non_frozen_passes(self):
        ds_sha = hashlib.sha256(self.b.dataset.read_bytes()).hexdigest()
        self._write_pol(base_policy(dataset_v4_train_sha256=ds_sha, dataset_v4_frozen=True))
        ok, rep = pre_train_gate.evaluate(self.b.args)
        self.assertFalse(ok)
        self.assertIn("frozen", rep["reason"])
        # Non-matching dataset sha passes even with freeze enabled
        other_sha = "f" * 64
        self._write_pol(base_policy(dataset_v4_train_sha256=other_sha, dataset_v4_frozen=True))
        ok2, rep2 = pre_train_gate.evaluate(self.b.args)
        self.assertTrue(ok2, rep2["reason"])

    def test_uncommitted_policy_tamper_fails_head_check_in_evaluate(self):
        ds_sha = hashlib.sha256(self.b.dataset.read_bytes()).hexdigest()
        self._write_pol(base_policy(dataset_v4_train_sha256=ds_sha, dataset_v4_frozen=True), commit=True)
        # Tamper worktree policy back to False WITHOUT committing -> HEAD mismatch fail closed
        self._write_pol(base_policy(dataset_v4_frozen=False), commit=False)
        ok, rep = pre_train_gate.evaluate(self.b.args)
        self.assertFalse(ok)
        self.assertIn("policy", rep["reason"])

    def test_verified_sft_missing_receipts_denied_in_evaluate(self):
        cp = self.repo / "spec" / "dataset_contract.json"
        cfg = json.loads(cp.read_text(encoding="utf-8"))
        cfg["phase"] = "verified_sft"
        cp.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        self._write_pol(base_policy(dataset_v4_frozen=False), commit=True)
        args = dict(vars(self.b.args), phase1_receipts=None)
        args_ns = type("A", (), args)()
        ok, rep = pre_train_gate.evaluate(args_ns)
        self.assertFalse(ok)
        self.assertIn("receipt", rep["reason"].lower())


if __name__ == "__main__":
    unittest.main()
