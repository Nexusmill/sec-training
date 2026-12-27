#!/usr/bin/env python3
"""Tests for git-HEAD and out-of-band fingerprint verification of the owner Ed25519 public key."""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ops import signing


def _init_git_repo(repo_dir: Path, key_hex: str) -> Path:
    key_path = repo_dir / "spec" / "owner_ed25519_public.key"
    key_path.parent.mkdir(parents=True, exist_ok=True)
    key_path.write_text(key_hex + "\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(repo_dir)], check=True)
    subprocess.run(
        ["git", "-C", str(repo_dir), "config", "user.email", "test@example.com"],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(repo_dir), "config", "user.name", "Test"],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(repo_dir), "add", "spec/owner_ed25519_public.key"],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(repo_dir), "commit", "-q", "-m", "pin owner key"],
        check=True,
    )
    return key_path


class TestOwnerPublicKeyTrustRoot(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self._orig_root = signing.ROOT
        self._orig_pub = signing.PUBLIC_KEY_PATH
        self._orig_env = os.environ.get(signing.OUT_OF_BAND_KEY_FINGERPRINT_ENV)
        os.environ.pop(signing.OUT_OF_BAND_KEY_FINGERPRINT_ENV, None)

        self.priv_a = self.dir / "owner_a.key"
        self.pub_a = self.dir / "owner_a.pub"
        self.pub_a_hex = signing.generate_keypair(str(self.priv_a), str(self.pub_a))

        self.priv_b = self.dir / "owner_b.key"
        self.pub_b = self.dir / "owner_b.pub"
        self.pub_b_hex = signing.generate_keypair(str(self.priv_b), str(self.pub_b))

        self.msg = b"change-spec:allow-retry:2026-12-24"
        self.sig_a = signing.sign(str(self.priv_a), self.msg)
        self.sig_b = signing.sign(str(self.priv_b), self.msg)

    def tearDown(self):
        signing.ROOT = self._orig_root
        signing.PUBLIC_KEY_PATH = self._orig_pub
        if self._orig_env is None:
            os.environ.pop(signing.OUT_OF_BAND_KEY_FINGERPRINT_ENV, None)
        else:
            os.environ[signing.OUT_OF_BAND_KEY_FINGERPRINT_ENV] = self._orig_env
        self.tmp.cleanup()

    def test_worktree_key_substitution_refused(self):
        repo = self.dir / "repo"
        key_path = _init_git_repo(repo, self.pub_a_hex)
        # Overwrite worktree key with a different valid Ed25519 public key.
        key_path.write_text(self.pub_b_hex + "\n", encoding="utf-8")
        signing.ROOT = repo
        signing.PUBLIC_KEY_PATH = key_path

        with self.assertRaises(ValueError) as ctx:
            signing.load_public_key()
        self.assertIn("git HEAD", str(ctx.exception))
        self.assertFalse(signing.verify(self.msg, self.sig_b))
        self.assertFalse(signing.verify(self.msg, self.sig_a))

    def test_git_head_failure_fails_closed(self):
        repo = self.dir / "not_a_git_repo"
        key_path = repo / "spec" / "owner_ed25519_public.key"
        key_path.parent.mkdir(parents=True, exist_ok=True)
        key_path.write_text(self.pub_a_hex + "\n", encoding="utf-8")
        signing.ROOT = repo
        signing.PUBLIC_KEY_PATH = key_path

        with self.assertRaises(ValueError):
            signing.load_public_key()
        self.assertFalse(signing.verify(self.msg, self.sig_a))

    def test_git_show_nonzero_exit_fails_closed(self):
        repo = self.dir / "repo_git_err"
        key_path = _init_git_repo(repo, self.pub_a_hex)
        signing.ROOT = repo
        signing.PUBLIC_KEY_PATH = key_path

        fake = subprocess.CompletedProcess(
            args=["git"], returncode=128, stdout="", stderr="fatal: bad HEAD"
        )
        with mock.patch("ops.signing.subprocess.run", return_value=fake):
            with self.assertRaises(ValueError):
                signing.load_public_key()
            self.assertFalse(signing.verify(self.msg, self.sig_a))

    def test_out_of_band_fingerprint_mismatch_refused(self):
        repo = self.dir / "repo_fp_bad"
        key_path = _init_git_repo(repo, self.pub_a_hex)
        signing.ROOT = repo
        signing.PUBLIC_KEY_PATH = key_path
        os.environ[signing.OUT_OF_BAND_KEY_FINGERPRINT_ENV] = hashlib.sha256(
            bytes.fromhex(self.pub_b_hex)
        ).hexdigest()

        with self.assertRaises(ValueError) as ctx:
            signing.load_public_key()
        self.assertIn("fingerprint", str(ctx.exception))
        self.assertFalse(signing.verify(self.msg, self.sig_a))

    def test_out_of_band_fingerprint_malformed_refused(self):
        repo = self.dir / "repo_fp_malformed"
        key_path = _init_git_repo(repo, self.pub_a_hex)
        signing.ROOT = repo
        signing.PUBLIC_KEY_PATH = key_path
        os.environ[signing.OUT_OF_BAND_KEY_FINGERPRINT_ENV] = "not-a-sha256"

        with self.assertRaises(ValueError):
            signing.load_public_key()
        self.assertFalse(signing.verify(self.msg, self.sig_a))

    def test_git_head_and_fingerprint_match_accepted(self):
        repo = self.dir / "repo_ok"
        key_path = _init_git_repo(repo, self.pub_a_hex)
        signing.ROOT = repo
        signing.PUBLIC_KEY_PATH = key_path
        os.environ[signing.OUT_OF_BAND_KEY_FINGERPRINT_ENV] = hashlib.sha256(
            bytes.fromhex(self.pub_a_hex)
        ).hexdigest()

        self.assertEqual(signing._git_head_public_key_hex(repo), self.pub_a_hex)
        self.assertTrue(signing.verify(self.msg, self.sig_a))
        self.assertFalse(signing.verify(self.msg, self.sig_b))

    def test_real_repo_public_key_matches_head(self):
        signing.ROOT = self._orig_root
        signing.PUBLIC_KEY_PATH = self._orig_pub
        head_hex = signing._git_head_public_key_hex(self._orig_root)
        key = signing.load_public_key()
        if isinstance(key, ec.EllipticCurvePublicKey):
            pub_hex = key.public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo).hex()
        else:
            pub_hex = key.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw).hex()
        self.assertEqual(pub_hex, head_hex)


class TestSpecTrustRoots(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.repo = self.dir / "repo"
        spec = self.repo / "spec"
        spec.mkdir(parents=True, exist_ok=True)
        self.contract = spec / "dataset_contract.json"
        self.refusals = spec / "curated_refusals_v2.jsonl"
        self.approval = spec / "curated_refusals_v2_owner_approval.json"
        self.provenance = spec / "curated_refusals_v2_provenance.json"
        self.contract.write_bytes(b'{"share_tolerance": 0.15}\n')
        self.refusals.write_bytes(b'{"id": "r1", "prompt": "p", "answer": "a"}\n')
        self.approval.write_bytes(b'{"kind": "owner-approval-curated-refusals"}\n')
        self.provenance.write_bytes(b'{"artifact": "curated_refusals_v2.jsonl"}\n')
        subprocess.run(["git", "init"], cwd=str(self.repo), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=str(self.repo), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.name", "Test"], cwd=str(self.repo), check=True, capture_output=True)
        subprocess.run(["git", "add", "spec/dataset_contract.json", "spec/curated_refusals_v2.jsonl",
                        "spec/curated_refusals_v2_owner_approval.json", "spec/curated_refusals_v2_provenance.json"],
                       cwd=str(self.repo), check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", "seed trust roots"], cwd=str(self.repo), check=True, capture_output=True)

    def tearDown(self):
        self.tmp.cleanup()

    def test_matching_trust_roots_accepted(self):
        out = signing.verify_trust_roots(root=self.repo)
        self.assertIn("spec/dataset_contract.json", out)
        self.assertIn("spec/curated_refusals_v2.jsonl", out)
        self.assertIn("spec/curated_refusals_v2_owner_approval.json", out)
        self.assertIn("spec/curated_refusals_v2_provenance.json", out)

    def test_worktree_modified_approval_refused(self):
        self.approval.write_bytes(b'{"kind": "tampered"}\n')
        with self.assertRaises(ValueError):
            signing.verify_file_matches_head("spec/curated_refusals_v2_owner_approval.json", root=self.repo)

    def test_worktree_modified_contract_refused(self):
        self.contract.write_bytes(b'{"share_tolerance": 0.99}\n')
        with self.assertRaises(ValueError) as ctx:
            signing.verify_file_matches_head("spec/dataset_contract.json", root=self.repo)
        self.assertIn("git HEAD", str(ctx.exception))
        with self.assertRaises(ValueError):
            signing.verify_trust_roots(root=self.repo)

    def test_worktree_modified_refusals_refused(self):
        self.refusals.write_bytes(b'{"id": "r1", "prompt": "tampered", "answer": "a"}\n')
        with self.assertRaises(ValueError) as ctx:
            signing.verify_file_matches_head("spec/curated_refusals_v2.jsonl", root=self.repo)
        self.assertIn("git HEAD", str(ctx.exception))

    def test_override_path_tampered_contract_refused(self):
        alt = self.dir / "alt_contract.json"
        alt.write_bytes(b'{"share_tolerance": 0.50}\n')
        with self.assertRaises(ValueError) as ctx:
            signing.verify_file_matches_head(
                "spec/dataset_contract.json", path=alt, root=self.repo
            )
        self.assertIn("git HEAD", str(ctx.exception))

    def test_crlf_checkout_matches_lf_head(self):
        self.contract.write_bytes(b'{"share_tolerance": 0.15}\r\n')
        head = signing.verify_file_matches_head("spec/dataset_contract.json", root=self.repo)
        self.assertEqual(head, b'{"share_tolerance": 0.15}\n')

    def test_git_head_failure_fails_closed(self):
        fake = subprocess.CompletedProcess(
            args=["git"], returncode=128, stdout=b"", stderr=b"fatal: bad HEAD"
        )
        with mock.patch("ops.signing.subprocess.run", return_value=fake):
            with self.assertRaises(ValueError) as ctx:
                signing.verify_file_matches_head("spec/dataset_contract.json", root=self.repo)
        self.assertIn("git show HEAD:", str(ctx.exception))

    def test_missing_file_fails_closed(self):
        missing = self.dir / "missing.json"
        with self.assertRaises(ValueError) as ctx:
            signing.verify_file_matches_head(
                "spec/dataset_contract.json", path=missing, root=self.repo
            )
        self.assertIn("missing", str(ctx.exception))

    def test_real_repo_trust_roots_match_head(self):
        out = signing.verify_trust_roots(root=REPO_ROOT)
        self.assertEqual(set(out.keys()), set(signing.TRUST_ROOT_FILES))


if __name__ == "__main__":
    unittest.main()
