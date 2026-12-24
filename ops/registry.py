# ops/registry.py - append-only experiment registry (JSONL).
import hashlib
import json
from pathlib import Path

VERDICTS = ("GENESIS", "PENDING", "ACCEPTED", "REJECTED", "NO_CHANGE")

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

def compute_tuple_hash(base_sha, dataset_sha, script_sha, hyperparams_hash, serving_hash):
    return hash_json({
        "base_sha": base_sha,
        "dataset_sha": dataset_sha,
        "script_sha": script_sha,
        "hyperparams_hash": hyperparams_hash,
        "serving_hash": serving_hash,
    })

def load_registry(path=None):
    p = _resolve(path)
    if not p.exists():
        return []
    entries = []
    with open(p, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                entries.append(json.loads(line))
    return entries

def find(tuple_hash, path=None):
    for entry in load_registry(path):
        if entry.get("tuple_hash") == tuple_hash:
            return entry
    return None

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
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, sort_keys=True, ensure_ascii=False) + "\n")
    return entry

def write_genesis(path=None):
    """Seed an empty registry with a GENESIS entry so the pre-train gate can
    tell a fresh lineage from a deleted/zero-byte registry (round-3 CRITICAL)."""
    return record({
        "date": "1970-01-01", "tuple_hash": "0" * 64,
        "base_sha": "0" * 64, "dataset_sha": "0" * 64, "script_sha": "0" * 64,
        "hyperparams": {}, "hyperparams_hash": hash_json({}), "serving_hash": "0" * 64,
        "verdict": "GENESIS", "verdict_path": "", "change_spec": "",
        "note": "genesis entry: a registry is never empty",
    }, path)


def change_spec_used(spec_sha256, path=None):
    """True when a change spec with this sha256 was already consumed by a registry entry."""
    for entry in load_registry(path):
        if entry.get("change_spec_sha256") == spec_sha256:
            return True
    return False
