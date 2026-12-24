# ops/bypasses.py - bypass / override ledger (append-only, Ed25519-signed, hash-chained).
#
# Round-4 Helium CRITICAL: signatures are asymmetric. The owner holds the
# Ed25519 private key outside the repo (ops/signing.py DEFAULT_OWNER_KEY) and
# signs on record; every check verifies with the PINNED public key
# spec/owner_ed25519_public.key - there is no caller-supplied secret on the
# verification path. Entries stay hash-chained: any edit/reorder/removal breaks
# the chain and fails closed; truncating the tail can only DROP grants.
import argparse
import hashlib
import json
import uuid
from datetime import date
from pathlib import Path

try:
    from ops import signing as _signing
except ImportError:
    import signing as _signing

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


def _sign_payload(entry):
    return canonical_json({k: v for k, v in entry.items()
                           if k not in ("owner_sig", "entry_hash")}).encode("utf-8")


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


def record(entry, path=None, private_key_path=None, max_ttl_days=DEFAULT_MAX_TTL_DAYS):
    """Owner-side: sign and append a bypass grant with the owner private key."""
    if not private_key_path:
        raise ValueError("bypass record requires --owner-key (the owner Ed25519 private key)")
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
    entry["owner_sig"] = _signing.sign(private_key_path, _sign_payload(entry))
    if not _signing.verify(_sign_payload(entry), entry["owner_sig"]):
        raise ValueError("owner key does not match the pinned owner public key: refusing to record "
                         "an unverifiable bypass entry")
    entry["entry_hash"] = _entry_hash(entry)
    p = _resolve(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, sort_keys=True, ensure_ascii=False) + "\n")
    return entry


def verify_signatures(entries):
    """Every entry must carry a valid Ed25519 owner_sig under the PINNED owner
    public key; any failure raises (fail closed)."""
    for i, entry in enumerate(entries, 1):
        sig = entry.get("owner_sig")
        if not _signing.verify(_sign_payload(entry), sig):
            raise ValueError(f"bypass ledger entry {i} has an invalid or missing owner_sig")


def check(scope, now_date, path=None, subject=None):
    """Return the active bypasses for ``scope``. Fails closed: every entry is
    verified against the pinned owner public key on EVERY path that honours a
    bypass. An entry carrying a ``tuple_hash`` field only matches when the
    caller passes that same ``subject``; entries without it keep the scope-wide
    meaning."""
    if not scope or str(scope).strip() == "*":
        raise ValueError("scope must be a concrete scope name, not '*'")
    now = _parse_date(now_date, "now_date")
    entries = load_bypasses(path)
    verify_signatures(entries)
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
    parser = argparse.ArgumentParser(description="Bypass / override ledger (Ed25519-signed, hash-chained).")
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
    rec.add_argument("--owner-key", required=True,
                     help="owner Ed25519 private key (outside the repository)")
    rec.add_argument("--max-ttl-days", type=int, default=DEFAULT_MAX_TTL_DAYS)
    rec.add_argument("--path", default=None)
    lst = sub.add_parser("list")
    lst.add_argument("--path", default=None)
    chk = sub.add_parser("check")
    chk.add_argument("--scope", required=True)
    chk.add_argument("--now-date", required=True)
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
            entry = record(payload, path=args.path, private_key_path=args.owner_key,
                           max_ttl_days=args.max_ttl_days)
            print(json.dumps(entry, sort_keys=True))
        elif args.command == "list":
            entries = load_bypasses(args.path)
            verify_signatures(entries)
            for entry in entries:
                print(json.dumps(entry, sort_keys=True))
        elif args.command == "check":
            for entry in check(args.scope, args.now_date, path=args.path, subject=args.subject):
                print(json.dumps(entry, sort_keys=True))
    except ValueError as exc:
        print(f"ERROR: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
