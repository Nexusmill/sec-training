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

import datetime
import hashlib
import hmac
import json
import os
import subprocess
from pathlib import Path

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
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
    if (len(head_hex) < 64 or len(head_hex) > 2048 or len(head_hex) % 2 != 0
            or any(c not in "0123456789abcdef" for c in head_hex)):
        raise ValueError("git HEAD owner public key must be even-length hex (32-byte raw Ed25519 or P-384 SPKI DER)")
    try:
        bytes.fromhex(head_hex)
    except ValueError as exc:
        raise ValueError("git HEAD owner public key must be valid hex") from exc
    return head_hex


TRUST_ROOT_FILES = (
    "spec/dataset_contract.json",
    "spec/curated_refusals_v2.jsonl",
    "spec/curated_refusals_v2_owner_approval.json",
    "spec/curated_refusals_v2_provenance.json",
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

    try:
        key_bytes = bytes.fromhex(text)
    except ValueError:
        raise ValueError("owner public key must be hex (32-byte raw Ed25519 or P-384 SPKI DER)") from None
    if p.resolve() == default_key.resolve():
        head_hex = _git_head_public_key_hex(ROOT)
        if not hmac.compare_digest(text, head_hex):
            raise ValueError(
                f"owner public key in working tree does not match git HEAD: {p}"
            )
        _check_out_of_band_fingerprint(key_bytes)
    if len(key_bytes) == 32:
        return Ed25519PublicKey.from_public_bytes(key_bytes)
    try:
        k = serialization.load_der_public_key(key_bytes)
    except Exception as exc:
        raise ValueError(f"owner public key hex is not valid SPKI DER: {exc}") from exc
    if not isinstance(k, ec.EllipticCurvePublicKey) or not isinstance(k.curve, ec.SECP384R1):
        raise ValueError("non-Ed25519 owner public key must be an ECDSA P-384 (SECP384R1) SPKI key")
    return k


def verify(message: bytes, signature_hex) -> bool:
    """True only when signature_hex verifies under the pinned owner public key.

    Key type is bound to the pinned key BYTES (32-byte Ed25519 raw or P-384 SPKI DER), never taken
    from the untrusted record, so no algorithm-confusion downgrade is possible. ECDSA P-384 verifies
    DER-encoded SHA384withECDSA signatures over canonical message bytes; Ed25519 verifies 128-hex raw.
    Any failure returns False (fail closed)."""
    try:
        key = load_public_key()
        if isinstance(key, ec.EllipticCurvePublicKey):
            if (not isinstance(signature_hex, str) or len(signature_hex) < 16
                    or len(signature_hex) > 1024 or len(signature_hex) % 2 != 0
                    or any(c not in "0123456789abcdefABCDEF" for c in signature_hex)):
                return False
            key.verify(bytes.fromhex(signature_hex), message, ec.ECDSA(hashes.SHA384()))
            return True
        if not isinstance(signature_hex, str) or len(signature_hex) != 128:
            return False
        key.verify(bytes.fromhex(signature_hex), message)
        return True
    except Exception:
        return False


def canonical_record_bytes(record: dict) -> bytes:
    """Canonical JSON payload (sorted keys, compact separators) used for owner record signatures."""
    return json.dumps(record, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _parse_utc_timestamp(value, field="exp"):
    if not isinstance(value, str) or not value:
        raise ValueError(f"approval record {field} must be an ISO-8601 UTC timestamp")
    try:
        return datetime.datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(
            tzinfo=datetime.timezone.utc)
    except ValueError as exc:
        raise ValueError(f"approval record {field} must be an ISO-8601 UTC timestamp: {exc}") from exc


def _verify_with_head_key(message: bytes, signature_hex, root=None) -> bool:
    """Verify under the git-HEAD committed owner public key (independent of the test
    PUBLIC_KEY_PATH override); key algorithm bound to HEAD key bytes; fail closed on error."""
    if not isinstance(signature_hex, str) or not (16 <= len(signature_hex) <= 1024) or any(c not in "0123456789abcdefABCDEF" for c in signature_hex):
        return False
    try:
        base = Path(root) if root is not None else ROOT
        hex_ = _git_head_public_key_hex(base)
        kb = bytes.fromhex(hex_)
        _check_out_of_band_fingerprint(kb)
        if len(kb) == 32:
            if len(signature_hex) != 128:
                return False
            key = Ed25519PublicKey.from_public_bytes(kb)
            key.verify(bytes.fromhex(signature_hex), message)
            return True
        k = serialization.load_der_public_key(kb)
        if not isinstance(k, ec.EllipticCurvePublicKey) or not isinstance(k.curve, ec.SECP384R1):
            return False
        if len(signature_hex) % 2 != 0:
            return False
        k.verify(bytes.fromhex(signature_hex), message, ec.ECDSA(hashes.SHA384()))
        return True
    except Exception:
        return False


def verify_curated_refusals_approval(record_bytes: bytes, artifact_bytes: bytes,
                                     provenance_bytes: bytes,
                                     contract_artifact_sha256: str, root=None) -> dict:
    """Verify the owner-signed curated-refusals approval record (fail closed).

    Owner-key signature (Ed25519 or ECDSA P-384 DER, bound to pinned HEAD key bytes) over canonical JSON minus `sig` plus sha256
    bindings: approval.artifact_sha256 == sha256(artifact) == contract pin ==
    provenance.artifact_sha256; approval.provenance_sha256 == sha256(provenance bytes).

    ENFORCED EXP RULE: the signature + hash bindings are the authority for dataset
    build/verification at any time; `exp` (valid ISO-8601 UTC) bounds only the
    review-acceptance window, enforced by approval_review_window_open(record, now).
    """
    try:
        record = json.loads(record_bytes.decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"owner approval record unreadable: {exc}") from exc
    if not isinstance(record, dict):
        raise ValueError("owner approval record must be a JSON object")
    if record.get("kind") != "owner-approval-curated-refusals":
        raise ValueError(f"unexpected owner approval kind: {record.get('kind')!r}")
    payload = {k: v for k, v in record.items() if k != "sig"}
    if not _verify_with_head_key(canonical_record_bytes(payload), record.get("sig"), root=root):
        raise ValueError("owner approval signature invalid")
    art_sha = hashlib.sha256(artifact_bytes).hexdigest()
    prov_sha = hashlib.sha256(provenance_bytes).hexdigest()
    if str(record.get("artifact_sha256") or "").lower() != art_sha:
        raise ValueError("owner approval artifact_sha256 does not match the artifact bytes")
    if str(contract_artifact_sha256 or "").lower() != art_sha:
        raise ValueError("owner approval artifact_sha256 does not match the contract pin")
    try:
        prov = json.loads(provenance_bytes.decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"curated refusal provenance unreadable: {exc}") from exc
    if not isinstance(prov, dict) or str(prov.get("artifact_sha256") or "").lower() != art_sha:
        raise ValueError("curated refusal provenance artifact_sha256 does not match the artifact")
    if str(record.get("provenance_sha256") or "").lower() != prov_sha:
        raise ValueError("owner approval provenance_sha256 does not match the provenance bytes")
    _parse_utc_timestamp(record.get("exp"))
    return record


def approval_review_window_open(record: dict, now=None) -> bool:
    """ENFORCED exp rule: True while now <= exp; exp bounds only the review-acceptance window."""
    exp = _parse_utc_timestamp(record.get("exp"))
    if now is None:
        now = datetime.datetime.now(datetime.timezone.utc)
    elif isinstance(now, str):
        now = _parse_utc_timestamp(now, field="now")
    return now <= exp


def require_out_of_band_fingerprint(root=None) -> str:
    """Require SEC_OWNER_PUBLIC_KEY_SHA256 to be set and match sha256 of the git-HEAD
    owner public key bytes (out-of-band trust root independent of HEAD content).
    Raises ValueError when unset, malformed or mismatched (fail closed)."""
    expected = os.environ.get(OUT_OF_BAND_KEY_FINGERPRINT_ENV, "").strip().lower()
    if len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
        raise ValueError(
            f"{OUT_OF_BAND_KEY_FINGERPRINT_ENV} must be set to the 64-hex sha256 of the owner public key bytes")
    base = Path(root) if root is not None else ROOT
    head_hex = _git_head_public_key_hex(base)
    actual = hashlib.sha256(bytes.fromhex(head_hex)).hexdigest()
    if not hmac.compare_digest(actual, expected):
        raise ValueError("owner public key sha256 does not match SEC_OWNER_PUBLIC_KEY_SHA256")
    return actual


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
