#!/usr/bin/env python3
"""Owner signatures (Ed25519) verified against a pinned public key.

Round-4 Helium CRITICAL: an HMAC verified against a caller-supplied
--owner-secret let any operator forge owner approvals and bypasses. Signatures
are now asymmetric: the owner holds the Ed25519 private key OUTSIDE the
repository (~/.nexusmill/sec-owner-ed25519.key), and every gate verifies with
the committed public key spec/owner_ed25519_public.key. There is no CLI
override for the verification key; tests patch PUBLIC_KEY_PATH in-process.
"""
from __future__ import annotations

import os
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

ROOT = Path(__file__).resolve().parent.parent
PUBLIC_KEY_PATH = ROOT / "spec" / "owner_ed25519_public.key"
DEFAULT_OWNER_KEY = Path.home() / ".nexusmill" / "sec-owner-ed25519.key"


def load_public_key(path=None):
    p = Path(path) if path else PUBLIC_KEY_PATH
    if not p.is_file():
        raise ValueError(f"owner public key missing: {p}")
    text = p.read_text(encoding="utf-8").strip()
    if len(text) != 64:
        raise ValueError("owner public key must be 64 hex chars (raw Ed25519 public key)")
    return Ed25519PublicKey.from_public_bytes(bytes.fromhex(text))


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
