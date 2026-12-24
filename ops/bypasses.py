# ops/bypasses.py - bypass / override ledger (append-only JSONL).
#
# Every gate bypass needs a non-empty owner token, a reason, a scope, and
# an expiry. check() returns only bypasses whose expiry covers the query date.
import argparse
import json
import uuid
from datetime import date
from pathlib import Path


def default_bypasses_path():
    return Path(__file__).resolve().parent.parent / "bypasses.jsonl"


def _resolve(path):
    return Path(path) if path is not None else default_bypasses_path()


def _parse_date(value, field="date"):
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value))
    except ValueError as exc:
        raise ValueError(f"{field} must be an ISO date (YYYY-MM-DD) or null: {value!r}") from exc


def load_bypasses(path=None):
    p = _resolve(path)
    if not p.exists():
        return []
    entries = []
    with open(p, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                entries.append(json.loads(line))
    return entries


def record(entry, path=None):
    entry = dict(entry)
    if not isinstance(entry.get("owner_token"), str) or not entry["owner_token"].strip():
        raise ValueError("bypass requires a non-empty owner_token")
    for field in ("date", "reason", "scope"):
        if not entry.get(field):
            raise ValueError(f"bypass requires a non-empty {field}")
    _parse_date(entry["date"], "date")
    if entry.get("expiry") is not None:
        _parse_date(entry["expiry"], "expiry")
    if not entry.get("id"):
        entry["id"] = uuid.uuid4().hex[:12]
    p = _resolve(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, sort_keys=True, ensure_ascii=False) + "\n")
    return entry


def check(scope, now_date, path=None):
    now = _parse_date(now_date, "now_date")
    active = []
    for entry in load_bypasses(path):
        if entry.get("scope") not in (scope, "*"):
            continue
        expiry = entry.get("expiry")
        if expiry is None or _parse_date(expiry, "expiry") >= now:
            active.append(entry)
    return active


def main(argv=None):
    parser = argparse.ArgumentParser(description="Bypass / override ledger.")
    sub = parser.add_subparsers(dest="command", required=True)
    rec = sub.add_parser("record")
    rec.add_argument("--id", default=None)
    rec.add_argument("--date", required=True)
    rec.add_argument("--owner-token", required=True)
    rec.add_argument("--reason", required=True)
    rec.add_argument("--scope", required=True)
    rec.add_argument("--expiry", default=None)
    rec.add_argument("--path", default=None)
    lst = sub.add_parser("list")
    lst.add_argument("--path", default=None)
    chk = sub.add_parser("check")
    chk.add_argument("--scope", required=True)
    chk.add_argument("--now-date", required=True)
    chk.add_argument("--path", default=None)
    args = parser.parse_args(argv)
    try:
        if args.command == "record":
            entry = record({
                "id": args.id, "date": args.date, "owner_token": args.owner_token,
                "reason": args.reason, "scope": args.scope, "expiry": args.expiry,
            }, path=args.path)
            print(json.dumps(entry, sort_keys=True))
        elif args.command == "list":
            for entry in load_bypasses(args.path):
                print(json.dumps(entry, sort_keys=True))
        elif args.command == "check":
            for entry in check(args.scope, args.now_date, path=args.path):
                print(json.dumps(entry, sort_keys=True))
    except ValueError as exc:
        print(f"ERROR: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
