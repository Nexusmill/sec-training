"""Hash-chained, Ed25519-signed override/skip ledger (single .json document) with HEAD anchor.

Uses ops/signing.py without modifying it. Stored as a single `.json` file so git diff review tools
include its bytes directly (data `.json` files are included in review diffs). init_ledger is
non-destructive (refuses an existing non-empty ledger). Readers and writers share one cross-process lock.
"""
import datetime
import hashlib
import json
import os
import pathlib
import tempfile
import time

try:
    from ops import signing
except ImportError:
    import signing

ZERO64 = "0" * 64
EVENT_TYPES = ("override", "diagnostic_skip")
SCHEMA = "override-ledger-v1"


def _canonical(d) -> bytes:
    return signing.canonical_record_bytes(d)


def _valid_ts(ts) -> bool:
    if not isinstance(ts, str) or len(ts) != 20 or not ts.endswith("Z"):
        return False
    try:
        datetime.datetime.strptime(ts, "%Y-%m-%dT%H:%M:%SZ")
        return True
    except ValueError:
        return False


def _valid_event(event) -> bool:
    return isinstance(event, dict) and event.get("type") in EVENT_TYPES


def _validate_in(event, timestamp) -> None:
    if not _valid_event(event):
        raise ValueError(f"invalid event (type must be in {EVENT_TYPES}): {event!r}")
    if not _valid_ts(timestamp):
        raise ValueError(f"timestamp must be YYYY-MM-DDTHH:MM:SSZ UTC string, got {timestamp!r}")


def genesis_record() -> dict:
    ev_sha = hashlib.sha256(_canonical({"type": "genesis"})).hexdigest()
    body = {"index": 0, "prev_hash": ZERO64, "type": "genesis", "event_sha256": ev_sha}
    return dict(body, entry_hash=hashlib.sha256(_canonical(body)).hexdigest())


def _dump_doc(entries) -> bytes:
    return (json.dumps({"schema": SCHEMA, "entries": entries}, indent=2, sort_keys=False) + "\n").encode("utf-8")


def _stage_temp(p: pathlib.Path, data: bytes):
    p = pathlib.Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=p.name + ".", dir=str(p.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        return tmp
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _replace_staged(tmp, target) -> None:
    os.replace(tmp, target)


def _atomic_write(p: pathlib.Path, data: bytes) -> None:
    tmp = _stage_temp(p, data)
    try:
        _replace_staged(tmp, p)
    except BaseException:
        try:
            if os.path.exists(tmp):
                os.unlink(tmp)
        except OSError:
            pass
        raise


class _LedgerLock:
    """Cross-process exclusive lock on persistent <path>.lock (never deleted on release)."""

    def __init__(self, target: pathlib.Path):
        self.lock_path = pathlib.Path(str(target) + ".lock")
        self.fd = None

    def __enter__(self):
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        self.fd = os.open(str(self.lock_path), os.O_CREAT | os.O_RDWR, 0o666)
        try:
            deadline = time.monotonic() + 15.0
            if os.name == "nt":
                import msvcrt
                while True:
                    try:
                        os.lseek(self.fd, 0, 0)
                        msvcrt.locking(self.fd, msvcrt.LK_NBLCK, 1)
                        break
                    except OSError:
                        if time.monotonic() >= deadline:
                            raise TimeoutError("timeout acquiring override ledger lock")
                        time.sleep(0.05)
            else:
                import fcntl
                fcntl.flock(self.fd, fcntl.LOCK_EX)
            return self
        except BaseException:
            try:
                os.close(self.fd)
            except OSError:
                pass
            self.fd = None
            raise

    def __exit__(self, exc_type, exc, tb):
        if self.fd is not None:
            try:
                if os.name == "nt":
                    import msvcrt
                    os.lseek(self.fd, 0, 0)
                    msvcrt.locking(self.fd, msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(self.fd, fcntl.LOCK_UN)
            except Exception:
                pass
            try:
                os.close(self.fd)
            except OSError:
                pass
            self.fd = None


def init_ledger(path) -> None:
    """Create a NEW ledger file; refuses to overwrite an existing non-empty file (never destroys history)."""
    p = pathlib.Path(path)
    with _LedgerLock(p):
        if p.exists() and p.stat().st_size > 0:
            raise ValueError(f"ledger already exists and is non-empty — refusing destructive re-init: {p}")
        _atomic_write(p, _dump_doc([genesis_record()]))


def _anchor_doc(entries, skip_max):
    if not entries:
        raise ValueError("cannot write anchor for empty ledger")
    if isinstance(skip_max, bool) or not isinstance(skip_max, int) or skip_max < 0:
        raise ValueError("skip_max must be a non-negative int")
    return {"count": len(entries), "head": entries[-1]["entry_hash"],
            "diagnostic_only_skip_max": int(skip_max)}


def write_anchor(path, entries, skip_max=10) -> None:
    body = (json.dumps(_anchor_doc(entries, skip_max), indent=2) + "\n").encode("utf-8")
    _atomic_write(pathlib.Path(path), body)


def _build_record_from_raw(raw, event, timestamp, private_key_path):
    ok, reasons, ents = verify_chain_bytes(raw)
    if not ok or not ents:
        raise ValueError("ledger invalid: " + "; ".join(reasons[:3]))
    body = {"index": len(ents), "prev_hash": ents[-1]["entry_hash"],
            "timestamp": timestamp, "event": dict(event)}
    payload_bytes = _canonical(body)
    sig = signing.sign(str(private_key_path), payload_bytes)
    rec = dict(body, entry_hash=hashlib.sha256(payload_bytes).hexdigest(), signature=sig)
    new_entries = ents + [rec]
    return rec, _dump_doc(new_entries), new_entries


def append_event(path, event: dict, private_key_path, timestamp: str) -> dict:
    _validate_in(event, timestamp)
    p = pathlib.Path(path)
    with _LedgerLock(p):
        raw = p.read_bytes() if p.exists() else b""
        if not raw:
            raise ValueError("ledger missing or empty (init_ledger first)")
        rec, new_bytes, _ = _build_record_from_raw(raw, event, timestamp, private_key_path)
        _atomic_write(p, new_bytes)
        return rec


def append_and_anchor(ledger_path, anchor_path, event, private_key_path, timestamp, skip_max=10) -> dict:
    """Validates inputs before lock/IO; stages both temps first; rollback errors raise MIXED_STATE_ROLLBACK_FAILED
    (never swallowed); concurrent readers using verify_for_gate share _LedgerLock (never see partial commit)."""
    _validate_in(event, timestamp)
    lp = pathlib.Path(ledger_path)
    ap = pathlib.Path(anchor_path)
    with _LedgerLock(lp):
        raw_l = lp.read_bytes() if lp.exists() else b""
        rec, raw_l_new, new_entries = _build_record_from_raw(raw_l, event, timestamp, private_key_path)
        raw_a_old = ap.read_bytes() if ap.is_file() else None
        raw_a_new = (json.dumps(_anchor_doc(new_entries, skip_max), indent=2) + "\n").encode("utf-8")
        tmp_l = _stage_temp(lp, raw_l_new)
        try:
            tmp_a = _stage_temp(ap, raw_a_new)
        except BaseException:
            try:
                os.unlink(tmp_l)
            except OSError:
                pass
            raise
        replaced_a = False
        try:
            _replace_staged(tmp_a, ap)
            replaced_a = True
            _replace_staged(tmp_l, lp)
        except BaseException as exc:
            for leftover in (tmp_l, tmp_a):
                try:
                    if os.path.exists(leftover):
                        os.unlink(leftover)
                except OSError:
                    pass
            if replaced_a:
                try:
                    if raw_a_old is not None:
                        _atomic_write(ap, raw_a_old)
                    elif ap.exists():
                        os.unlink(ap)
                except BaseException as rb_exc:
                    raise RuntimeError(
                        f"MIXED_STATE_ROLLBACK_FAILED: ledger commit failed ({exc!r}) and anchor rollback also failed "
                        f"({rb_exc!r}); HEAD anchor check in promote_gate fails closed until reconciled") from exc
            raise
        return rec


def verify_chain_bytes(raw: bytes):
    if not isinstance(raw, bytes) or not raw.strip():
        return False, ["override ledger empty or non-bytes input"], []
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        return False, [f"override ledger invalid UTF-8: {exc}"], []
    try:
        doc = json.loads(text)
    except Exception as exc:
        return False, [f"override ledger invalid JSON: {exc}"], []
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA or not isinstance(doc.get("entries"), list) or not doc["entries"]:
        return False, ["override ledger JSON schema/entries invalid"], []
    first = doc["entries"][0]
    if first != genesis_record():
        return False, ["override ledger genesis record mismatch (unexpected format or tampered genesis)"], []
    entries = [first]
    reasons = []
    for idx, rec in enumerate(doc["entries"][1:], start=1):
        if not isinstance(rec, dict):
            reasons.append(f"ledger entry {idx} not an object")
            break
        body = {k: rec.get(k) for k in ("index", "prev_hash", "timestamp", "event")}
        payload_bytes = _canonical(body)
        if body["index"] != idx or body["prev_hash"] != entries[-1]["entry_hash"]:
            reasons.append(f"ledger entry {idx} index/prev_hash chain break")
        if rec.get("entry_hash") != hashlib.sha256(payload_bytes).hexdigest():
            reasons.append(f"ledger entry {idx} entry_hash mismatch")
        if not _valid_ts(body.get("timestamp")):
            reasons.append(f"ledger entry {idx} invalid timestamp format (expect YYYY-MM-DDTHH:MM:SSZ)")
        if not signing.verify(payload_bytes, rec.get("signature")):
            reasons.append(f"ledger entry {idx} Ed25519 signature invalid")
        if not _valid_event(body["event"]):
            reasons.append(f"ledger entry {idx} invalid event type")
        if reasons:
            break
        entries.append(rec)
    if reasons:
        return False, reasons, entries
    return True, [], entries


def verify_chain(path):
    try:
        raw = pathlib.Path(path).read_bytes()
    except OSError as exc:
        return False, [f"override ledger unreadable: {exc}"], []
    return verify_chain_bytes(raw)


def verify_for_gate(ledger_path, anchor_loader):
    """Locked atomic read of ledger+anchor -> (status, reasons, entries, anchor_dict).

    Holds writer's _LedgerLock across both reads. status: 'ok' | 'io_error' | 'invalid'. Exact anchor match.
    """
    lp = pathlib.Path(ledger_path)
    try:
        lock = _LedgerLock(lp)
        lock.__enter__()
    except (OSError, TimeoutError) as exc:
        return "io_error", [f"override ledger lock I/O error: {exc}"], [], None
    except Exception as exc:
        return "invalid", [f"override ledger lock setup error: {exc}"], [], None
    try:
        try:
            raw = lp.read_bytes() if lp.exists() else b""
        except OSError as exc:
            return "io_error", [f"override ledger unreadable (I/O error): {exc}"], [], None
        ok, reasons, entries = verify_chain_bytes(raw)
        if not ok:
            return "invalid", reasons, entries, None
        try:
            araw = anchor_loader()
            adoc = json.loads(araw.decode("utf-8"))
        except OSError as exc:
            return "io_error", [f"override ledger anchor unreadable (I/O error): {exc}"], entries, None
        except Exception as exc:
            return "invalid", [f"override ledger anchor invalid/unreadable: {exc}"], entries, None
        if not isinstance(adoc, dict):
            return "invalid", ["override ledger anchor not a dict"], entries, None
        acount = adoc.get("count")
        ahead = adoc.get("head")
        cap = adoc.get("diagnostic_only_skip_max")
        if isinstance(acount, bool) or not isinstance(acount, int) or acount != len(entries) or ahead != entries[-1]["entry_hash"]:
            return "invalid", [f"override ledger anchor mismatch (ledger count/head={len(entries)}/{entries[-1]['entry_hash'][:12]} vs anchor {acount!r}/{str(ahead)[:12]} — truncation, rollback or unanchored append)"], entries, adoc
        if isinstance(cap, bool) or not isinstance(cap, int) or cap < 0:
            return "invalid", ["override ledger anchor lacks valid non-negative integer diagnostic_only_skip_max"], entries, adoc
        return "ok", [], entries, adoc
    finally:
        try:
            lock.__exit__(None, None, None)
        except Exception:
            pass
