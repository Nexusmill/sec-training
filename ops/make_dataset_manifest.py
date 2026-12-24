"""Deterministic dataset manifest generator (provenance HIGH finding).

Emits a JSON manifest binding a dataset file to its full sha256, row count,
per-stratum and per-source counts, character statistics, and a per-row
manifest (separate .rows.jsonl file) whose sha256 is recorded in the manifest.
Optionally embeds a holdout block when --holdout is given.

Definitions (deterministic, stdlib only):
  prompt_sha256 : sha256 of the first message's content (UTF-8). If a row has
                  no messages, the "prompt" field if present, else "".
  row_sha256    : sha256 of the canonical JSON encoding of the parsed row
                  (json.dumps(..., sort_keys=True, separators=(",", ":"),
                  ensure_ascii=False), UTF-8).
  char_stats    : over the sum of len(content) for all messages in a row;
                  min / median / max / total across rows (zeros if empty).
  sources       : counts keyed by the row's "source" value, or the literal
                  string "null" when the field is missing or JSON null.

Usage:
  python ops/make_dataset_manifest.py --dataset <jsonl> [--out manifest.json]
      [--holdout <jsonl>] [--generator "..."]

When --out is omitted the manifest (including the inline row_manifest list)
is printed to stdout and no rows file is written. When --out is given the
rows file is written as <out>.rows.jsonl next to it.
"""
import argparse
import hashlib
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

DEFAULT_UNKNOWN_GENERATOR = "unknown - synthetic seed set (earlier program session), CC0"


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError("%s:%d: invalid JSON: %s" % (path, lineno, exc)) from exc
    return rows


def prompt_text(row):
    messages = row.get("messages")
    if isinstance(messages, list) and messages:
        first = messages[0]
        if isinstance(first, dict) and "content" in first:
            return str(first.get("content") or "")
    if "prompt" in row and row.get("prompt") is not None:
        return str(row["prompt"])
    return ""


def row_char_count(row):
    messages = row.get("messages")
    if isinstance(messages, list):
        total = 0
        for m in messages:
            if isinstance(m, dict) and m.get("content") is not None:
                total += len(str(m["content"]))
        return total
    return len(prompt_text(row))


def build_row_manifest(rows):
    entries = []
    for index, row in enumerate(rows):
        entries.append({
            "index": index,
            "stratum": row.get("stratum"),
            "source": row.get("source"),
            "prompt_sha256": sha256_bytes(prompt_text(row).encode("utf-8")),
            "row_sha256": sha256_bytes(
                json.dumps(row, sort_keys=True, separators=(",", ":"),
                           ensure_ascii=False).encode("utf-8")),
        })
    return entries


def summarize(rows):
    strata = Counter(str(r.get("stratum")) if r.get("stratum") is not None else "null"
                     for r in rows)
    sources = Counter(str(r.get("source")) if r.get("source") is not None else "null"
                      for r in rows)
    counts = [row_char_count(r) for r in rows]
    if counts:
        char_stats = {"min": min(counts), "median": statistics.median(counts),
                      "max": max(counts), "total": sum(counts)}
    else:
        char_stats = {"min": 0, "median": 0, "max": 0, "total": 0}
    return {k: strata[k] for k in sorted(strata)}, {k: sources[k] for k in sorted(sources)}, char_stats


def _holdout_block(holdout_path):
    path = Path(holdout_path)
    rows = load_jsonl(path)
    strata, _sources, _cs = summarize(rows)
    return {"path": str(holdout_path), "sha256": sha256_file(path),
            "rows": len(rows), "strata": strata}


def build_manifest(dataset_path, holdout_path=None, out=None, generator=None):
    path = Path(dataset_path)
    rows = load_jsonl(path)
    strata, sources, char_stats = summarize(rows)
    entries = build_row_manifest(rows)
    manifest = {
        "dataset_path": str(dataset_path),
        "sha256": sha256_file(path),
        "rows": len(rows),
        "strata": strata,
        "sources": sources,
        "char_stats": char_stats,
        "row_manifest_count": len(entries),
    }
    if generator is None and any(r.get("source") is None for r in rows):
        manifest["generator"] = DEFAULT_UNKNOWN_GENERATOR
    elif generator is not None:
        manifest["generator"] = generator
    if holdout_path is not None:
        manifest["holdout"] = _holdout_block(holdout_path)
    if out is None:
        manifest["row_manifest"] = entries
        return manifest
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows_path = Path(str(out_path) + ".rows.jsonl")
    with open(rows_path, "w", encoding="utf-8", newline="\n") as f:
        for entry in entries:
            f.write(json.dumps(entry, sort_keys=True, separators=(",", ":"),
                               ensure_ascii=False) + "\n")
    manifest["row_manifest_path"] = str(rows_path)
    manifest["row_manifest_sha256"] = sha256_file(rows_path)
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
        f.write("\n")
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--holdout", default=None)
    ap.add_argument("--generator", default=None)
    args = ap.parse_args(argv)
    try:
        manifest = build_manifest(args.dataset, holdout_path=args.holdout,
                                  out=args.out, generator=args.generator)
    except (OSError, ValueError) as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 1
    if args.out is None:
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
    else:
        print("wrote %s (rows=%s sha256=%s)" % (args.out, manifest["rows"], manifest["sha256"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
