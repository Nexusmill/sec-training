# ops/bypasses.py - bypass / override ledger (append-only, signed, hash-chained).
#
# Round-2 hardening (gate_20261224): no wildcard scope, expiry REQUIRED and
# capped at max_ttl_days, entries are HMAC-signed with an owner-held secret
# (out-of-band; the secret file is never committed), and the ledger is a hash
# chain: any edit, reordering or removal before the tail breaks the chain and
# fails closed. Truncating the tail leaves a valid prefix and is only possible
# by deleting entries, which can only DROP bypasses (fail-closed for grants).
import argparse
import hashlib
import hmac
import json
import uuid
from datetime import date
from pathlib import Path

DEFAULT_MAX_TTL_DAYS = 14
GENESIS = "GENESIS"


def default_bypasses_path():
    return Path(__file__).resolve().parent.parent / "bypasses.jsonl"


def _resolve(path):
    return Path(path) if path is not None else default_bypasses_path()


def canonical_json(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _parse_date(value, field="date"):
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value))
    except ValueError as exc:
        raise ValueError(f"{field} must be an ISO date (YYYY-MM-DD): {value!r}") from exc


def load_secret(secret_path):
    p = Path(secret_path)
    if not p.is_file():
        raise ValueError(f"owner secret file missing: {secret_path}")
    data = p.read_bytes().strip()
    if not data:
        raise ValueError("owner secret file is empty")
    return data


def _sign(entry, secret_bytes):
    payload = canonical_json({k: v for k, v in entry.items() if k not in ("owner_sig", "entry_hash")})
    return hmac.new(secret_bytes, payload.encode("utf-8"), hashlib.sha256).hexdigest()


def _entry_hash(entry):
    payload = canonical_json({k: v for k, v in entry.items() if k != "entry_hash"})
    return _sha256_text(payload)


def load_bypasses(path=None, verify_chain=True):
    p = _resolve(path)
    if not p.exists():
        return []
    entries = []
    with open(p, "r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"bypass ledger line {lineno}: invalid JSON: {exc}") from exc
            entries.append(entry)
    if verify_chain:
        prev = GENESIS
        for i, entry in enumerate(entries, 1):
            if entry.get("prev_hash") != prev:
                raise ValueError(f"bypass ledger chain broken at entry {i} (prev_hash mismatch)")
            if entry.get("entry_hash") != _entry_hash(entry):
                raise ValueError(f"bypass ledger chain broken at entry {i} (entry_hash mismatch)")
            prev = entry["entry_hash"]
    return entries


def record(entry, path=None, secret_path=None, max_ttl_days=DEFAULT_MAX_TTL_DAYS):
    if not secret_path:
        raise ValueError("bypass record requires --owner-secret (the owner-held signing key)")
    secret = load_secret(secret_path)
    entry = dict(entry)
    if not isinstance(entry.get("owner_token"), str) or not entry["owner_token"].strip():
        raise ValueError("bypass requires a non-empty owner_token")
    for field in ("date", "reason", "scope"):
        if not entry.get(field):
            raise ValueError(f"bypass requires a non-empty {field}")
    if str(entry["scope"]).strip() == "*":
        raise ValueError("wildcard scope '*' is forbidden")
    start = _parse_date(entry["date"], "date")
    if entry.get("expiry") is None:
        raise ValueError("bypass requires an expiry date (null/immortal bypasses are forbidden)")
    expiry = _parse_date(entry["expiry"], "expiry")
    if expiry < start:
        raise ValueError("expiry must not be before date")
    if (expiry - start).days > int(max_ttl_days):
        raise ValueError(f"bypass TTL {((expiry - start).days)} days exceeds max {max_ttl_days} days")
    if not entry.get("id"):
        entry["id"] = uuid.uuid4().hex[:12]
    existing = load_bypasses(path)
    entry["prev_hash"] = existing[-1]["entry_hash"] if existing else GENESIS
    entry["owner_sig"] = _sign(entry, secret)          # signs prev_hash + fields (excludes sig/hash)
    entry["entry_hash"] = _entry_hash(entry)           # hashes everything incl. owner_sig
    p = _resolve(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, sort_keys=True, ensure_ascii=False) + "\n")
    return entry


def verify_signatures(entries, secret_path):
    secret = load_secret(secret_path)
    for i, entry in enumerate(entries, 1):
        sig = entry.get("owner_sig")
        expected = _sign(entry, secret)
        ok = (isinstance(sig, str)
              and hmac.compare_digest(sig.encode("utf-8", "surrogatepass"), expected.encode("ascii")))
        if not ok:
            raise ValueError(f"bypass ledger entry {i} has an invalid or missing owner_sig")


def check(scope, now_date, path=None, secret_path=None, subject=None):
    """Return the active bypasses for ``scope``. Fails closed: the owner secret
    is required on EVERY path that honours a bypass (gate_20261224 finding: a
    forged hash-chained entry with no owner_sig was accepted when the caller
    omitted --bypass-secret). An entry that carries a ``tuple_hash`` field only
    matches when the caller passes that same ``subject`` (narrower owner
    grants); entries without the field keep the scope-wide meaning."""
    if not scope or str(scope).strip() == "*":
        raise ValueError("scope must be a concrete scope name, not '*'")
    if not secret_path:
        raise ValueError("bypass check requires the owner secret (--owner-secret): "
                         "an unverified ledger cannot authorise an exception")
    now = _parse_date(now_date, "now_date")
    entries = load_bypasses(path)
    verify_signatures(entries, secret_path)
    active = []
    for entry in entries:
        if entry.get("scope") != scope:
            continue
        bound = entry.get("tuple_hash")
        if bound and bound != subject:
            continue  # tuple-bound grant: no subject (or another tuple) -> no match
        expiry = entry.get("expiry")
        if expiry is None:
            raise ValueError("bypass ledger entry has no expiry (fail closed)")
        start = entry.get("date")
        if start is None or _parse_date(start, "date") > now:
            continue  # not yet in force (a future-dated grant is not active today)
        if _parse_date(expiry, "expiry") >= now:
            active.append(entry)
    return active


def main(argv=None):
    parser = argparse.ArgumentParser(description="Bypass / override ledger (signed, hash-chained).")
    sub = parser.add_subparsers(dest="command", required=True)
    rec = sub.add_parser("record")
    rec.add_argument("--id", default=None)
    rec.add_argument("--date", required=True)
    rec.add_argument("--owner-token", required=True)
    rec.add_argument("--tuple-hash", default=None,
                     help="bind the grant to one tuple (narrower than scope-wide)")
    rec.add_argument("--reason", required=True)
    rec.add_argument("--scope", required=True)
    rec.add_argument("--expiry", required=True)
    rec.add_argument("--owner-secret", required=True)
    rec.add_argument("--max-ttl-days", type=int, default=DEFAULT_MAX_TTL_DAYS)
    rec.add_argument("--path", default=None)
    lst = sub.add_parser("list")
    lst.add_argument("--path", default=None)
    lst.add_argument("--owner-secret", default=None)
    chk = sub.add_parser("check")
    chk.add_argument("--scope", required=True)
    chk.add_argument("--now-date", required=True)
    chk.add_argument("--owner-secret", default=None)
    chk.add_argument("--subject", default=None, help="tuple hash for tuple-bound grants")
    chk.add_argument("--path", default=None)
    args = parser.parse_args(argv)
    try:
        if args.command == "record":
            payload = {
                "id": args.id, "date": args.date, "owner_token": args.owner_token,
                "reason": args.reason, "scope": args.scope, "expiry": args.expiry,
            }
            if args.tuple_hash:
                payload["tuple_hash"] = args.tuple_hash
            entry = record(payload, path=args.path, secret_path=args.owner_secret,
                           max_ttl_days=args.max_ttl_days)
            print(json.dumps(entry, sort_keys=True))
        elif args.command == "list":
            if not args.owner_secret:
                raise ValueError("bypass list requires --owner-secret (the ledger is verified before it is shown)")
            entries = load_bypasses(args.path)
            verify_signatures(entries, args.owner_secret)
            for entry in entries:
                print(json.dumps(entry, sort_keys=True))
        elif args.command == "check":
            for entry in check(args.scope, args.now_date, path=args.path,
                               secret_path=args.owner_secret, subject=args.subject):
                print(json.dumps(entry, sort_keys=True))
    except ValueError as exc:
        print(f"ERROR: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
