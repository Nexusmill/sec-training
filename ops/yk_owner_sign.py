#!/usr/bin/env python3
"""Owner signing via non-exportable YubiKey PIV key (ECDSA P-384 / SHA-384).

PIN flow (no PowerShell wrapper, no environment-variable PIN, no Java String PIN):
1. Python prompts via stdlib `getpass.getpass` (masked console input). Program-contract JSON messages carrying
   `budget_ceiling_usd` at any depth additionally require exact typed dollar confirmation via Decimal BEFORE PIN entry.
2. Python spawns `java ... YkRawSign <cfg> <expectedSpkiSha256> <outDir> <in1> ...` with stdin pipe and stdout/stderr
   directed to temporary files (never PIPE/capture_output). Java reads PIN bytes into `byte[]` then ASCII `char[]`,
   calls `ks.load`, and wipes BOTH buffers in one `finally` before signing.
3. Python sends PIN via `proc.communicate(input=..., timeout=...)` and wipes its `bytearray` in `finally`. Output log
   tails are read via bounded tail `_tail_text` (<=8192 bytes). Local DER verification is unconditional.

Memory and cleanup invariants:
- Input messages snapshotted ONCE at entry into an immutable tuple of immutable `bytes`; input files and signature
  files read via bounded `fh.read(max_exclusive)`; child logs read via bounded `_tail_text` (never un-sized read()).
- `shutil.rmtree(td)` runs when OS child exit is confirmed (`proc is not None and proc.poll() is not None`) OR when failure occurred before `Popen` entry (`proc is None and pre_spawn_phase` True). Only the uncertain post-Popen-entry window with no handle (`proc is None` and `pre_spawn_phase` False) preserves temp dir.
- Compiler and cleanup taskkill output goes to files or DEVNULL — no `capture_output` accumulation.

Trust root: `_expected_spki_from_head()` (HEAD pin + SPKI DER P-384 parse + `SEC_OWNER_PUBLIC_KEY_SHA256` OOB check).
"""
from __future__ import annotations

import argparse
from decimal import Decimal
import getpass
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import tempfile

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec

try:
    from ops import signing
except ImportError:
    import signing

PINNED_SPKI_SHA256 = "137ad0e7df22c1703572df64fed7f3ed20a8e769525b32a3061afe4759b49d1a"
DEFAULT_JAVA_HOME = r"E:\tools\jdk-21"
DEFAULT_PKCS11_LIB = r"C:\Program Files\OpenSC Project\OpenSC\pkcs11\opensc-pkcs11.dll"
DEFAULT_SLOT_INDEX = "1"
OPS_DIR = pathlib.Path(__file__).resolve().parent
JAVA_SRC_PATH = OPS_DIR / "yk_java" / "YkRawSign.java"
MAX_INPUT_BYTES = 16 * 1024 * 1024  # exclusive upper bound
MAX_LOG_TAIL_BYTES = 8192


def _is_hex64(s) -> bool:
    return isinstance(s, str) and len(s) == 64 and all(c in "0123456789abcdef" for c in s.lower())


def build_token_cfg_text(lib_path, slot_index) -> str:
    si = str(slot_index).strip()
    if not re.fullmatch(r"\d{1,2}", si) or int(si) < 0 or int(si) > 32:
        raise ValueError(f"slot_index must be an integer string 0..32, got {slot_index!r}")
    lp = str(lib_path).replace("\n", "").replace("\r", "").strip()
    if not lp:
        raise ValueError("library path empty")
    return f"name=YkOwner\nlibrary={lp}\nslotListIndex={int(si)}\n"


def verify_der_ecdsa_p384(message: bytes, der_sig: bytes, spki_der: bytes) -> bool:
    try:
        pub = serialization.load_der_public_key(spki_der)
        if not isinstance(pub, ec.EllipticCurvePublicKey) or not isinstance(pub.curve, ec.SECP384R1):
            return False
        pub.verify(bytes(der_sig), bytes(message), ec.ECDSA(hashes.SHA384()))
        return True
    except Exception:
        return False


def _expected_spki_from_head(root=None) -> bytes:
    head_hex = signing._git_head_public_key_hex(pathlib.Path(root) if root is not None else signing.ROOT)
    raw = bytes.fromhex(head_hex)
    if len(raw) == 32:
        raise ValueError("HEAD-pinned public key is still a 32-byte Ed25519 key, not YubiKey P-384 SPKI")
    try:
        pub = serialization.load_der_public_key(raw)
    except Exception as exc:
        raise ValueError(f"HEAD-pinned key is not valid SPKI DER: {exc}") from exc
    if not isinstance(pub, ec.EllipticCurvePublicKey) or not isinstance(pub.curve, ec.SECP384R1):
        raise ValueError("HEAD-pinned YubiKey SPKI key must be ECDSA P-384 (SECP384R1)")
    signing._check_out_of_band_fingerprint(raw)
    return raw


def _read_bounded_file(path, max_exclusive: int = MAX_INPUT_BYTES) -> bytes:
    with open(path, "rb") as fh:
        data = fh.read(max_exclusive)
    if not data or len(data) >= max_exclusive:
        raise ValueError(f"file {path} must be non-empty and strictly smaller than {max_exclusive} bytes")
    return data


def _tail_text(fobj, max_bytes: int = MAX_LOG_TAIL_BYTES) -> str:
    """Seek to end of a seekable file object and read AT MOST max_bytes bytes from its tail (bounded allocation)."""
    fobj.seek(0, os.SEEK_END)
    sz = fobj.tell()
    fobj.seek(max(0, sz - max_bytes), os.SEEK_SET)
    chunk = fobj.read(max_bytes)
    if not isinstance(chunk, (bytes, bytearray)):
        return str(chunk)[-max_bytes:]
    return bytes(chunk).decode("utf-8", errors="replace")


def _no_dup_object(pairs):
    """JSON object_pairs_hook that REJECTS duplicate object names instead of silently applying last-key-wins."""
    d = {}
    for k, v in pairs:
        if k in d:
            raise ValueError(f"duplicate JSON object key refused during confirmation parse: {k!r}")
        d[k] = v
    return d


def _collect_budget_values(obj):
    found = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "budget_ceiling_usd":
                found.append(v)
            found.extend(_collect_budget_values(v))
    elif isinstance(obj, list):
        for item in obj:
            found.extend(_collect_budget_values(item))
    return found


def _decimal_exact_eq(a, b) -> bool:
    try:
        if isinstance(a, bool) or isinstance(b, bool):
            return False
        if not isinstance(a, (int, float, str, Decimal)) or not isinstance(b, (int, float, str, Decimal)):
            return False
        sa = str(a).strip() if isinstance(a, str) else str(a)
        sb = str(b).strip() if isinstance(b, str) else str(b)
        if not sa or not sb:
            return False
        return Decimal(sa) == Decimal(sb)
    except Exception:
        return False


def _confirm_program_budgets(messages) -> None:
    for m in messages:
        try:
            # Catch ONLY malformed JSON / decode errors as non-JSON bytes; duplicate-key ValueError from hook MUST propagate.
            obj = json.loads(bytes(m), parse_float=Decimal, object_pairs_hook=_no_dup_object)  # stdlib bytes input auto-detects UTF-8/BOM/UTF-16/UTF-32
        except json.JSONDecodeError:
            obj = None
        except UnicodeDecodeError:
            obj = None
        if obj is None:
            continue
        budgets = _collect_budget_values(obj)
        # Validate EVERY original occurrence's numeric non-bool type BEFORE any deduplication (order-independent)
        for bval in budgets:
            if not isinstance(bval, (int, float, Decimal)) or isinstance(bval, bool):
                raise ValueError("every budget_ceiling_usd value in JSON must be numeric and non-boolean — refusing to sign")
        uniq = []
        for bval in budgets:
            if not any(_decimal_exact_eq(bval, u) for u in uniq):
                uniq.append(bval)
        for budget in uniq:
            typed = input(f"Program contract budget_ceiling_usd = {budget}. Type the exact dollar amount to confirm signing: ")
            if not _decimal_exact_eq(typed, budget):
                raise ValueError("owner budget_ceiling_usd confirmation mismatch — refusing to sign program contract")




def _compile_java(javac_bin: str, out_dir: str) -> None:
    jout_p = pathlib.Path(out_dir) / "javac.stdout"
    jerr_p = pathlib.Path(out_dir) / "javac.stderr"
    with open(jout_p, "wb") as fo, open(jerr_p, "wb") as fe:
        cp = subprocess.run([javac_bin, "-encoding", "UTF-8", "-d", out_dir, str(JAVA_SRC_PATH)],
                            stdout=fo, stderr=fe, timeout=60)
    rc = getattr(cp, "returncode", 1)
    if rc != 0:
        with open(jerr_p, "rb") as fe2:
            tail = _tail_text(fe2)
        raise RuntimeError(f"javac failed to compile YkRawSign.java: {tail}")


def _terminate_and_reap_child(proc) -> bool:
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)
        else:
            proc.kill()
    except BaseException:
        pass
    try:
        proc.wait(timeout=15)
    except BaseException:
        pass
    try:
        return proc.poll() is not None
    except Exception:
        return False


def sign_messages_batch(messages, timeout: int = 240) -> list[str]:
    """Sign N messages with ONE masked PIN prompt; verify every signature locally against HEAD/OOB SPKI."""
    # Immutable snapshot of all message bytes at entry (caller list/bytearray mutations during prompts cannot affect signed bytes)
    # Validate count FIRST and per-element type/size BEFORE copying bytes (no oversized bytearray/list allocation before rejection)
    if not isinstance(messages, (list, tuple)) or not messages or len(messages) > 16:
        raise ValueError("messages must be a list/tuple of 1..16 items")
    _snap_list = []
    for _m in messages:
        if not isinstance(_m, (bytes, bytearray)) or not _m or len(_m) >= MAX_INPUT_BYTES:
            raise ValueError("every message must be non-empty bytes/bytearray strictly < 16 MiB")
        _snap_list.append(bytes(_m))
    messages = tuple(_snap_list)
    if any((not m or len(m) >= MAX_INPUT_BYTES) for m in messages):
        raise ValueError("messages must be 1..16 non-empty byte strings each < 16 MiB")
    if isinstance(timeout, bool) or not isinstance(timeout, int) or timeout <= 0 or timeout > 3600:
        raise ValueError("timeout must be a non-boolean integer in 1..3600 seconds")

    spki_der = _expected_spki_from_head()
    if not isinstance(spki_der, (bytes, bytearray)) or not spki_der:
        raise ValueError("HEAD-resolved SPKI DER bytes must be non-empty")
    exp_sha = hashlib.sha256(bytes(spki_der)).hexdigest()
    _confirm_program_budgets(messages)

    java_home = pathlib.Path(os.environ.get("YK_JAVA_HOME") or DEFAULT_JAVA_HOME)
    lib = os.environ.get("YK_PKCS11_LIB") or DEFAULT_PKCS11_LIB
    slot = os.environ.get("YK_PKCS11_SLOT_INDEX") or DEFAULT_SLOT_INDEX
    java_bin, javac_bin = java_home / "bin" / "java.exe", java_home / "bin" / "javac.exe"
    if not java_bin.is_file() or not javac_bin.is_file():
        raise FileNotFoundError(f"JDK java/javac not found under {java_home}")
    if not pathlib.Path(lib).is_file():
        raise FileNotFoundError(f"PKCS#11 library missing: {lib}")
    if not JAVA_SRC_PATH.is_file():
        raise FileNotFoundError("YkRawSign.java missing next to ops/yk_owner_sign.py")

    cfg_text = build_token_cfg_text(lib, slot)
    td = pathlib.Path(tempfile.mkdtemp(prefix="yk-sign-"))
    proc = None
    pre_spawn_phase = True  # True until immediately before Popen call; False once Popen entry is possible
    pin_buf = bytearray()
    try:
        cls_dir = td / "cls"
        cls_dir.mkdir()
        _compile_java(str(javac_bin), str(cls_dir))
        cfg_p = td / "token.cfg"
        cfg_p.write_text(cfg_text, encoding="utf-8")

        pin_str = getpass.getpass("Enter YubiKey PIN: ")
        try:
            pin_buf = bytearray(pin_str.encode("utf-8"))
        finally:
            pin_str = None
        if not pin_buf or len(pin_buf) > 64 or any(b < 0x21 or b > 0x7E for b in pin_buf):
            raise ValueError("PIN must be 1..64 printable ASCII characters")

        in_paths = []
        for i, m in enumerate(messages):
            p = td / f"msg_{i}.bin"
            p.write_bytes(m)
            in_paths.append(str(p))

        args = [str(java_bin),
                "--add-exports", "jdk.crypto.cryptoki/sun.security.pkcs11=ALL-UNNAMED",
                "--add-opens", "jdk.crypto.cryptoki/sun.security.pkcs11=ALL-UNNAMED",
                "-cp", str(cls_dir), "YkRawSign", str(cfg_p), exp_sha, str(td)] + in_paths
        out_log_p = td / "stdout.log"
        err_log_p = td / "stderr.log"
        with open(out_log_p, "wb") as out_f, open(err_log_p, "wb") as err_f:
            pre_spawn_phase = False  # Popen entry point reached from this bytecode onward (uncertain live-child window)
            proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=out_f, stderr=err_f, creationflags=0)
            try:
                proc.communicate(input=bytes(pin_buf) + b"\n", timeout=timeout)
            except BaseException as primary_exc:
                reaped = _terminate_and_reap_child(proc)
                if not reaped and proc.poll() is None:
                    raise RuntimeError(f"signer child did not terminate after {type(primary_exc).__name__}") from primary_exc
                raise
        with open(out_log_p, "rb") as fo2, open(err_log_p, "rb") as fe2:
            out_txt = _tail_text(fo2)
            err_txt = _tail_text(fe2)
        rc = proc.returncode if proc.returncode is not None else 1
        if rc != 0:
            raise RuntimeError(f"YubiKey batch sign failed (rc={rc}): {out_txt.strip()} {err_txt.strip()}")
        results = []
        for i, m in enumerate(messages):
            sig_p = td / f"sig_{i}.bin"
            if not sig_p.is_file():
                raise RuntimeError(f"expected signature file sig_{i}.bin missing after signer rc=0")
            der = _read_bounded_file(sig_p, max_exclusive=1025)
            if not verify_der_ecdsa_p384(m, der, spki_der):
                raise RuntimeError(f"local ECDSA P-384 verification of YubiKey signature {i} FAILED — refusing to use")
            results.append(der.hex())
        return results
    finally:
        if pin_buf:
            pin_buf[:] = b"\x00" * len(pin_buf)
        if proc is not None and proc.poll() is None:
            reaped_outer = _terminate_and_reap_child(proc)
            if not reaped_outer and proc.poll() is None:
                raise RuntimeError("signer child did not terminate during final cleanup — temp directory preserved")
        # Cleanup policy: confirmed-exited child (poll() non-None) OR provably pre-Popen phase cleans temp dir;
        # only the narrow uncertain window (proc is None AFTER entering Popen call) preserves temp dir to protect a possible live child.
        if proc is not None and proc.poll() is not None:
            shutil.rmtree(td)
        elif proc is None and pre_spawn_phase:
            shutil.rmtree(td)


def main(argv=None):
    ap = argparse.ArgumentParser(description="YubiKey owner signing helper (live HEAD/OOB pubkey check or batch sign)")
    ap.add_argument("--check-pubkey", action="store_true", help="resolve live HEAD/OOB SPKI and report match with production YubiKey pin")
    ap.add_argument("--files", nargs="+", default=None, help="sign raw bytes of given files (1..16 files, each <16 MiB, one PIN prompt)")
    ap.add_argument("--out-sigs", default=None, help="write JSON list of signature hex strings to path")
    args = ap.parse_args(argv)
    if args.check_pubkey or not args.files:
        info = {"expected_production_spki_sha256": PINNED_SPKI_SHA256}
        try:
            slot_val = int(os.environ.get("YK_PKCS11_SLOT_INDEX") or DEFAULT_SLOT_INDEX)
            info.update({"pkcs11_lib": os.environ.get("YK_PKCS11_LIB") or DEFAULT_PKCS11_LIB,
                         "slot_index": slot_val,
                         "java_home": os.environ.get("YK_JAVA_HOME") or DEFAULT_JAVA_HOME,
                         "java_source_present": JAVA_SRC_PATH.is_file()})
            live_spki = _expected_spki_from_head()
            live_sha = hashlib.sha256(bytes(live_spki)).hexdigest()
            ok = (live_sha == PINNED_SPKI_SHA256)
            info.update({"ok": ok, "live_head_spki_sha256": live_sha})
        except Exception as exc:
            info.update({"ok": False, "error": str(exc)})
            ok = False
        print(json.dumps(info, indent=2))
        rc_check = 0 if ok else 2
        if not args.files:
            return rc_check
        if rc_check != 0:
            # Documented --check-pubkey exit status is 2 on mismatch/error in ALL argument combinations (never uncaught exception -> exit 1)
            return rc_check
    raw_paths = list(args.files or [])
    if not raw_paths or len(raw_paths) > 16:
        raise ValueError("--files requires 1..16 file paths")
    blobs = [_read_bounded_file(pathlib.Path(f), MAX_INPUT_BYTES) for f in raw_paths]
    sigs = sign_messages_batch(blobs)
    out = json.dumps(sigs, indent=2) + "\n"
    if args.out_sigs:
        pathlib.Path(args.out_sigs).write_text(out, encoding="utf-8")
        print(f"WROTE {args.out_sigs} ({len(sigs)} signatures verified locally)")
    else:
        print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
