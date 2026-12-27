import datetime
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from ops import pre_train_gate, signing


class ApprovalIntakeWindowTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.repo = self.d / "trustrepo"
        (self.repo / "spec").mkdir(parents=True)
        self.priv = self.d / "owner.key"
        self.pub = self.d / "owner.pub"
        signing.generate_keypair(str(self.priv), str(self.pub))
        pub_hex = self.pub.read_text(encoding="utf-8").strip()
        (self.repo / "spec" / "owner_ed25519_public.key").write_text(pub_hex + "\n", encoding="utf-8")
        for cmd in (["git", "init", "-q", str(self.repo)],
                    ["git", "-C", str(self.repo), "config", "user.email", "t@t"],
                    ["git", "-C", str(self.repo), "config", "user.name", "T"],
                    ["git", "-C", str(self.repo), "add", "spec/owner_ed25519_public.key"],
                    ["git", "-C", str(self.repo), "commit", "-q", "-m", "pin key"]):
            subprocess.run(cmd, check=True, capture_output=True, timeout=30)
        self.artifact = self.d / "cur.jsonl"
        self.artifact.write_bytes(b'{"s":1,"text":"no"}\n')
        art_sha = hashlib.sha256(self.artifact.read_bytes()).hexdigest()
        self.art_sha = art_sha
        self.prov = self.d / "prov.json"
        self.prov.write_text(json.dumps({"artifact_sha256": art_sha}), encoding="utf-8")
        self.prov_sha = hashlib.sha256(self.prov.read_bytes()).hexdigest()
        # Match CI behavior where SEC_OWNER_PUBLIC_KEY_SHA256 pins a specific key hash globally (trust-roots.yml):
        # bind the out-of-band fingerprint env to THIS test's generated public key (raw 32-byte key bytes sha256).
        self._fp_patcher = mock.patch.dict(
            os.environ,
            {signing.OUT_OF_BAND_KEY_FINGERPRINT_ENV: hashlib.sha256(bytes.fromhex(pub_hex)).hexdigest()},
            clear=False,
        )
        self._fp_patcher.start()
        self.addCleanup(self._fp_patcher.stop)

    def tearDown(self):
        self.tmp.cleanup()

    def _write_rec(self, exp_iso):
        rec = {"kind": "owner-approval-curated-refusals", "artifact_sha256": self.art_sha,
               "provenance_sha256": self.prov_sha, "exp": exp_iso, "approved_by": "test"}
        payload = dict(rec)
        rec["sig"] = signing.sign(str(self.priv), signing.canonical_record_bytes(payload))
        p = self.d / f"ap_{exp_iso.replace(':','_')}.json"
        p.write_text(json.dumps(rec), encoding="utf-8")
        return p, rec

    def test_expired_approval_rejected_by_intake_cli_but_dataset_verify_still_ok(self):
        past = (datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ")
        p, rec = self._write_rec(past)
        # Historical dataset verification must still pass (exp is review-acceptance only per v1.2.4)
        got = signing.verify_curated_refusals_approval(p.read_bytes(), self.artifact.read_bytes(),
                                                      self.prov.read_bytes(), self.art_sha, root=self.repo)
        self.assertEqual(got["exp"], past)
        calls = []
        real_fn = signing.approval_review_window_open
        def spy(record, now=None):
            calls.append(True)
            return real_fn(record, now=now)
        with mock.patch.object(signing, "approval_review_window_open", side_effect=spy), \
                mock.patch.object(signing, "ROOT", self.repo):
            rc = pre_train_gate.main(["--review-accept-approval", str(p),
                                      "--approval-artifact", str(self.artifact),
                                      "--approval-provenance", str(self.prov),
                                      "--approval-contract-sha", self.art_sha])
        self.assertEqual(rc, 1)
        self.assertTrue(calls, "production intake must actually call signing.approval_review_window_open")

    def test_open_approval_accepted_by_intake_cli(self):
        fut = (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ")
        p, rec = self._write_rec(fut)
        with mock.patch.object(signing, "ROOT", self.repo):
            rc = pre_train_gate.main(["--review-accept-approval", str(p),
                                      "--approval-artifact", str(self.artifact),
                                      "--approval-provenance", str(self.prov),
                                      "--approval-contract-sha", self.art_sha])
        self.assertEqual(rc, 0)

    def test_bad_signature_denied_by_intake_even_inside_window(self):
        fut = (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ")
        p, rec = self._write_rec(fut)
        rec["sig"] = "0" * 128
        p.write_text(json.dumps(rec), encoding="utf-8")
        with mock.patch.object(signing, "ROOT", self.repo):
            with self.assertRaises(ValueError):
                pre_train_gate.review_accept_owner_approval(p, self.artifact, self.prov, self.art_sha)

    def test_cli_rejects_caller_supplied_root_flag(self):
        fut = (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ")
        p, _rec = self._write_rec(fut)
        with self.assertRaises(SystemExit) as cm:
            pre_train_gate.main(["--review-accept-approval", str(p),
                                  "--approval-artifact", str(self.artifact),
                                  "--approval-provenance", str(self.prov),
                                  "--approval-contract-sha", self.art_sha,
                                  "--root", str(self.repo)])
        self.assertNotEqual(cm.exception.code, 0)


    def test_mismatched_out_of_band_fingerprint_denied_even_for_valid_signature(self):
        # Security regression: out-of-band env pin is ACTUALLY enforced (not silently ignored by test env patch).
        rec_path, _rec = self._write_rec((datetime.datetime.now(datetime.timezone.utc)
                                          + datetime.timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ"))
        wrong_sha = ("0" if self.pub.read_text(encoding="utf-8").strip()[:1] != "0" else "1") * 64
        with mock.patch.dict(os.environ, {signing.OUT_OF_BAND_KEY_FINGERPRINT_ENV: wrong_sha}, clear=False):
            with self.assertRaises(ValueError):
                signing.verify_curated_refusals_approval(
                    rec_path.read_bytes(), self.artifact.read_bytes(),
                    self.prov.read_bytes(), self.art_sha, root=self.repo)


if __name__ == "__main__":
    unittest.main()
