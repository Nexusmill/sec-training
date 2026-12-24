# ops/registry.py - append-only experiment registry (JSONL, hash-chained).
#
# Round-4 Helium HIGH: a registry seeded with a GENESIS row could be wiped and
# re-seeded to erase rejections. Every entry now carries prev_hash + entry_hash
# (a hash chain verified on every load), and a sibling anchor file
# `<registry>.head` records the trusted line count + head hash; the default
# repo registry REQUIRES its anchor (missing anchor = fail closed).
import hashlib
import json
import os
from pathlib import Path

VERDICTS = ("GENESIS", "PENDING", "ACCEPTED", "REJECTED", "NO_CHANGE")
CHAIN_GENESIS = "GENESIS"

REQUIRED_FIELDS = (
    "date", "tuple_hash", "base_sha", "dataset_sha", "script_sha",
    "hyperparams", "hyperparams_hash", "serving_hash", "verdict",
    "verdict_path", "change_spec", "note",
)


def canonical_json(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def hash_json(obj):
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def default_registry_path():
    return Path(__file__).resolve().parent.parent / "experiments" / "registry.jsonl"


def _resolve(path):
    return Path(path) if path is not None else default_registry_path()


def anchor_path(path=None):
    p = _resolve(path)
    return Path(str(p) + ".head")


def entry_hash(entry):
    return hash_json({k: v for k, v in entry.items() if k != "entry_hash"})


def compute_tuple_hash(base_sha, dataset_sha, script_sha, hyperparams_hash, serving_hash):
    return hash_json({
        "base_sha": base_sha,
        "dataset_sha": dataset_sha,
        "script_sha": script_sha,
        "hyperparams_hash": hyperparams_hash,
        "serving_hash": serving_hash,
    })


def load_registry(path=None, verify_chain=True):
    p = _resolve(path)
    if not p.exists():
        return []
    entries = []
    with open(p, "r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"registry line {lineno}: invalid JSON: {exc}") from exc
    if verify_chain:
        prev = CHAIN_GENESIS
        for i, entry in enumerate(entries, 1):
            if entry.get("prev_hash") != prev:
                raise ValueError(f"registry chain broken at entry {i} (prev_hash mismatch)")
            if entry.get("entry_hash") != entry_hash(entry):
                raise ValueError(f"registry chain broken at entry {i} (entry_hash mismatch)")
            prev = entry["entry_hash"]
    return entries


def _write_anchor(path, entries):
    p = _resolve(path)
    ap = anchor_path(p)
    data = json.dumps({"count": len(entries),
                       "head": entries[-1]["entry_hash"] if entries else CHAIN_GENESIS},
                      sort_keys=True) + "\n"
    tmp = ap.with_name(ap.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, ap)


def verify_anchor(path=None, required=False, pinned=None):
    """None when the registry agrees with its anchor, else a reason string.

    `pinned` is an out-of-band trusted {count, head} (the gate reads the
    committed experiments/registry.jsonl.head from git HEAD): the current
    registry must extend it (entry at `count` has that entry_hash), so deleting
    both worktree files and re-seeding a fresh lineage cannot erase rejections.
    The sibling anchor must also match the current head when present."""
    p = _resolve(path)
    ap = anchor_path(p)
    try:
        entries = load_registry(str(p))
    except Exception as exc:
        return f"registry unreadable: {exc!r}"
    if not entries:
        return "registry is empty"
    if pinned is not None:
        try:
            cnt = int(pinned.get("count") or 0)
            head = pinned.get("head")
        except (TypeError, ValueError):
            return "pinned anchor malformed"
        if cnt < 1 or len(entries) < cnt:
            return (f"registry shorter than the pinned anchor (pinned count={cnt}, "
                    f"registry count={len(entries)})")
        if entries[cnt - 1].get("entry_hash") != head:
            return (f"pinned anchor mismatch at entry {cnt} "
                    f"(pinned head={str(head)[:12]} vs registry={str(entries[cnt - 1].get('entry_hash'))[:12]})")
    if not ap.is_file():
        if required and pinned is None:
            return f"registry anchor file missing: {ap}"
        return None
    try:
        anchor = json.loads(ap.read_text(encoding="utf-8"))
    except Exception as exc:
        return f"registry anchor unreadable: {exc!r}"
    if anchor.get("count") == len(entries) and anchor.get("head") == entries[-1].get("entry_hash"):
        return None
    # crash recovery: record() appends the entry then rewrites the anchor; a kill
    # in between leaves the anchor exactly one entry behind with the chain still
    # linking anchor.head -> entries[anchor.count].prev_hash. Accept and heal it.
    try:
        cnt = int(anchor.get("count") or 0)
    except (TypeError, ValueError):
        cnt = -1
    if (cnt == len(entries) - 1 and 0 <= cnt < len(entries)
            and entries[cnt].get("prev_hash") == anchor.get("head")
            and entries[cnt].get("entry_hash")):
        _write_anchor(p, entries)
        return None
    return (f"registry anchor mismatch (anchor count={anchor.get('count')} "
            f"head={str(anchor.get('head'))[:12]} vs registry count={len(entries)} "
            f"head={str(entries[-1].get('entry_hash'))[:12]})")


def find(tuple_hash, path=None):
    for entry in load_registry(path):
        if entry.get("tuple_hash") == tuple_hash:
            return entry
    return None


def latest_for_tuple(tuple_hash, path=None):
    """Latest registry entry for a tuple (None when absent)."""
    found = None
    for entry in load_registry(path):
        if entry.get("tuple_hash") == tuple_hash:
            found = entry
    return found


def record(entry, path=None):
    p = _resolve(path)
    entry = dict(entry)
    if not entry.get("tuple_hash"):
        entry["tuple_hash"] = compute_tuple_hash(
            entry["base_sha"], entry["dataset_sha"], entry["script_sha"],
            entry["hyperparams_hash"], entry["serving_hash"])
    missing = [f for f in REQUIRED_FIELDS if f not in entry]
    if missing:
        raise ValueError(f"registry entry missing fields: {missing}")
    if entry["verdict"] not in VERDICTS:
        raise ValueError(f"invalid verdict {entry['verdict']!r}; expected one of {VERDICTS}")
    existing = load_registry(str(p)) if p.exists() else []
    entry.pop("entry_hash", None)
    entry["prev_hash"] = existing[-1]["entry_hash"] if existing else CHAIN_GENESIS
    entry["entry_hash"] = entry_hash(entry)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, sort_keys=True, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    _write_anchor(p, existing + [entry])
    return entry


def write_genesis(path=None):
    """Seed an EMPTY registry with a GENESIS entry (refuses a non-empty one and
    refuses when an anchor already exists - re-seeding cannot reset a lineage)."""
    p = _resolve(path)
    if p.exists() and load_registry(str(p)):
        raise ValueError("registry is not empty: write_genesis only seeds a fresh lineage")
    if anchor_path(p).exists():
        raise ValueError("registry anchor exists: refusing to re-seed over an existing lineage")
    return record({
        "date": "1970-01-01", "tuple_hash": "0" * 64,
        "base_sha": "0" * 64, "dataset_sha": "0" * 64, "script_sha": "0" * 64,
        "hyperparams": {}, "hyperparams_hash": hash_json({}), "serving_hash": "0" * 64,
        "verdict": "GENESIS", "verdict_path": "", "change_spec": "",
        "note": "genesis entry: a registry is never empty",
    }, p)


def migrate_chain(path=None):
    """One-time migration: rewrite a pre-chain registry with prev_hash/entry_hash
    fields and write its anchor. Idempotent on an already-chained registry."""
    p = _resolve(path)
    entries = load_registry(str(p), verify_chain=False)
    if not entries:
        return 0
    out = []
    prev = CHAIN_GENESIS
    for entry in entries:
        entry = dict(entry)
        entry.pop("entry_hash", None)
        entry["prev_hash"] = prev
        entry["entry_hash"] = entry_hash(entry)
        prev = entry["entry_hash"]
        out.append(entry)
    tmp = p.with_name(p.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        for entry in out:
            fh.write(json.dumps(entry, sort_keys=True, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, p)
    _write_anchor(p, out)
    return len(out)


def change_spec_used(spec_sha256, path=None):
    """True when a change spec with this sha256 was already consumed by a registry entry."""
    for entry in load_registry(path):
        if entry.get("change_spec_sha256") == spec_sha256:
            return True
    return False
