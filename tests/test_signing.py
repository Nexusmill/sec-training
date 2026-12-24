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
        self.assertEqual(key.public_bytes_raw().hex(), head_hex)


if __name__ == "__main__":
    unittest.main()
