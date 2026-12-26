#!/usr/bin/env python3
"""Owner signatures (Ed25519) verified against a pinned public key.

Round-4 Helium CRITICAL: an HMAC verified against a caller-supplied
--owner-secret let any operator forge owner approvals and bypasses. Signatures
are now asymmetric: the owner holds the Ed25519 private key OUTSIDE the
repository (~/.nexusmill/sec-owner-ed25519.key), and every gate verifies with
the committed public key spec/owner_ed25519_public.key, verified against
git HEAD (and optional out-of-band fingerprint env SEC_OWNER_PUBLIC_KEY_SHA256).
There is no CLI override for the verification key; tests patch
PUBLIC_KEY_PATH to a non-default path in-process.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import subprocess
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

ROOT = Path(__file__).resolve().parent.parent
PUBLIC_KEY_PATH = ROOT / "spec" / "owner_ed25519_public.key"
DEFAULT_OWNER_KEY = Path.home() / ".nexusmill" / "sec-owner-ed25519.key"
OUT_OF_BAND_KEY_FINGERPRINT_ENV = "SEC_OWNER_PUBLIC_KEY_SHA256"


def _git_head_public_key_hex(root: Path, rel_path: str = "spec/owner_ed25519_public.key") -> str:
    """Read the committed owner public key from git HEAD; fail closed on any error."""
    try:
        r = subprocess.run(
            ["git", "-C", str(root), "show", f"HEAD:{rel_path}"],
            capture_output=True,
            text=True,
            timeout=15,
        )
    except Exception as exc:
        raise ValueError(f"cannot read owner public key from git HEAD: {exc}") from exc
    if r.returncode != 0:
        err = (r.stderr or "").strip()
        raise ValueError(f"git show HEAD:{rel_path} failed: {err or r.returncode}")
    head_hex = r.stdout.strip().lower()
    if len(head_hex) != 64:
        raise ValueError("git HEAD owner public key must be 64 hex chars")
    try:
        bytes.fromhex(head_hex)
    except ValueError as exc:
        raise ValueError("git HEAD owner public key must be valid hex") from exc
    return head_hex


TRUST_ROOT_FILES = (
    "spec/dataset_contract.json",
    "spec/curated_refusals_v2.jsonl",
)


def _git_head_file_bytes(root: Path, rel_path: str) -> bytes:
    """Read the committed bytes of `rel_path` from git HEAD; fail closed on any error."""
    try:
        r = subprocess.run(
            ["git", "-C", str(root), "show", f"HEAD:{rel_path}"],
            capture_output=True,
            timeout=15,
        )
    except Exception as exc:
        raise ValueError(f"cannot read {rel_path} from git HEAD: {exc}") from exc
    if r.returncode != 0:
        err = (r.stderr or b"").decode("utf-8", errors="replace").strip()
        raise ValueError(f"git show HEAD:{rel_path} failed: {err or r.returncode}")
    return r.stdout


def verify_file_matches_head(rel_path: str, path=None, root: Path | None = None) -> bytes:
    """Verify a worktree trust-root file matches git HEAD; raise ValueError on mismatch or error.

    Normalizes CRLF to LF before comparing SHA-256 digests so clean Windows
    checkouts of LF HEAD blobs match, while any content change is refused.
    """
    base = Path(root) if root is not None else ROOT
    target = Path(path) if path is not None else base / rel_path
    if not target.is_file():
        raise ValueError(f"trust-root file missing: {target}")
    try:
        actual = target.read_bytes()
    except OSError as exc:
        raise ValueError(f"trust-root file unreadable: {target}: {exc}") from exc
    head = _git_head_file_bytes(base, rel_path)
    actual_sha = hashlib.sha256(actual.replace(b"\r\n", b"\n")).hexdigest()
    head_sha = hashlib.sha256(head.replace(b"\r\n", b"\n")).hexdigest()
    if not hmac.compare_digest(actual_sha, head_sha):
        raise ValueError(
            f"trust-root file in working tree does not match git HEAD: {rel_path}"
        )
    return head


def verify_trust_roots(root: Path | None = None) -> dict[str, bytes]:
    """Verify spec/dataset_contract.json and spec/curated_refusals_v2.jsonl match git HEAD."""
    return {rel: verify_file_matches_head(rel, root=root) for rel in TRUST_ROOT_FILES}


def _check_out_of_band_fingerprint(key_bytes: bytes) -> None:
    """When SEC_OWNER_PUBLIC_KEY_SHA256 is set, require sha256(raw pubkey bytes) to match."""
    expected = os.environ.get(OUT_OF_BAND_KEY_FINGERPRINT_ENV, "").strip().lower()
    if not expected:
        return
    if len(expected) != 64:
        raise ValueError(f"{OUT_OF_BAND_KEY_FINGERPRINT_ENV} must be 64 hex chars")
    try:
        bytes.fromhex(expected)
    except ValueError as exc:
        raise ValueError(f"{OUT_OF_BAND_KEY_FINGERPRINT_ENV} must be valid hex") from exc
    actual = hashlib.sha256(key_bytes).hexdigest()
    if not hmac.compare_digest(actual, expected):
        raise ValueError("owner public key does not match out-of-band fingerprint")


def load_public_key(path=None):
    p = Path(path) if path else PUBLIC_KEY_PATH
    default_key = ROOT / "spec" / "owner_ed25519_public.key"
    if not p.is_file():
        raise ValueError(f"owner public key missing: {p}")
    text = p.read_text(encoding="utf-8").strip().lower()
    if len(text) != 64:
        raise ValueError("owner public key must be 64 hex chars (raw Ed25519 public key)")
    try:
        key_bytes = bytes.fromhex(text)
    except ValueError as exc:
        raise ValueError("owner public key must be 64 hex chars (raw Ed25519 public key)") from exc
    if p.resolve() == default_key.resolve():
        head_hex = _git_head_public_key_hex(ROOT)
        if not hmac.compare_digest(text, head_hex):
            raise ValueError(
                f"owner public key in working tree does not match git HEAD: {p}"
            )
        key_bytes = bytes.fromhex(head_hex)
        _check_out_of_band_fingerprint(key_bytes)
    return Ed25519PublicKey.from_public_bytes(key_bytes)


def verify(message: bytes, signature_hex) -> bool:
    """True only when `signature_hex` is a valid Ed25519 signature of `message`
    under the pinned owner public key. Any failure returns False (fail closed)."""
    if not isinstance(signature_hex, str) or len(signature_hex) != 128:
        return False
    try:
        sig = bytes.fromhex(signature_hex)
        load_public_key().verify(sig, message)
        return True
    except Exception:
        return False


def load_private_key(path=None):
    p = Path(path) if path else DEFAULT_OWNER_KEY
    if not p.is_file():
        raise ValueError(f"owner private key missing: {p}")
    data = p.read_bytes()
    try:
        key = serialization.load_pem_private_key(data, password=None)
        if not isinstance(key, Ed25519PrivateKey):
            raise ValueError("owner private key is not an Ed25519 key")
        return key
    except ValueError:
        text = data.decode("utf-8", "replace").strip()
        if len(text) == 64:
            return Ed25519PrivateKey.from_private_bytes(bytes.fromhex(text))
        raise ValueError("owner private key unreadable (expect PKCS8 PEM or 64-hex seed)")


def sign(private_key_path, message: bytes) -> str:
    """Owner-side signing: returns the 128-hex Ed25519 signature of `message`."""
    return load_private_key(private_key_path).sign(message).hex()


def generate_keypair(private_key_path=None, public_key_path=None):
    """Create a fresh keypair: private key outside the repo (0600 where the OS
    allows), public key written to the pinned path (committed)."""
    priv_path = Path(private_key_path) if private_key_path else DEFAULT_OWNER_KEY
    key = Ed25519PrivateKey.generate()
    pem = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    priv_path.parent.mkdir(parents=True, exist_ok=True)
    priv_path.write_bytes(pem)
    try:
        os.chmod(priv_path, 0o600)
    except Exception:
        pass
    pub = key.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw
    ).hex()
    out = Path(public_key_path) if public_key_path else PUBLIC_KEY_PATH
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(pub + "\n", encoding="utf-8")
    return pub
