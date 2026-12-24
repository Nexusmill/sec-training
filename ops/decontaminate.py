# ops/decontaminate.py - Policy D decontamination (Helium ruling 2026-12-24).
#
# Blocking (any hit denies, fail closed): exact prompt equality, exact answer
# equality (>= answer_min_chars normalized chars, refusal markers excluded),
# prompt 5-gram Jaccard >= ngram_threshold, and any pool item id appearing in a
# training row.
# Informational (recorded, never blocking): shared domain taxonomy identifiers
# (CVE / CWE / ATT&CK) and whole-word answer-key needles (>= needle_min_chars
# chars from scorer needles / gold / required_tools).
import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path

SCHEMA_VERSION = 2
BLOCKING_KINDS = ("exact_prompt", "exact_answer", "ngram", "pool_id")
INFORMATIONAL_KINDS = ("identifier", "needle")
DEFAULT_NGRAM = 5
DEFAULT_NGRAM_THRESHOLD = 0.8
DEFAULT_ANSWER_MIN_CHARS = 40
DEFAULT_NEEDLE_MIN_CHARS = 4
DEFAULT_SAMPLE = 200
DEFAULT_TOP_N = 10

IDENTIFIER_PATTERNS = (
    ("cve", re.compile(r"CVE-\d{4}-\d{4,}", re.IGNORECASE)),
    ("cwe", re.compile(r"CWE-\d+", re.IGNORECASE)),
    ("attack", re.compile(r"\bT\d{4}(?:\.\d{3})?\b", re.IGNORECASE)),
)
_ANSWER_KEYS = ("needles", "gold", "required_tools")
_REFUSAL_KEYS = ("refusal_markers",)


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize(text):
    text = unicodedata.normalize("NFKC", str(text)).lower()
    return re.sub(r"\s+", " ", text).strip()


def char_ngrams(text, n):
    text = normalize(text)
    if not text:
        return set()
    if len(text) < n:
        return {text}
    return {text[i:i + n] for i in range(len(text) - n + 1)}


def jaccard(a, b):
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def extract_identifiers(text):
    """Shared domain taxonomy identifiers, split by type."""
    found = {"cve": set(), "cwe": set(), "attack": set()}
    for kind, pattern in IDENTIFIER_PATTERNS:
        for match in pattern.findall(str(text)):
            found[kind].add(match.upper())
    return found


def _message_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            str(i["text"]) if isinstance(i, dict) and "text" in i else str(i) if isinstance(i, str) else ""
            for i in content)
    return "" if content is None else str(content)


def user_prompt(row):
    for msg in row.get("messages", []) if isinstance(row, dict) else []:
        if isinstance(msg, dict) and msg.get("role") == "user":
            return _message_text(msg.get("content", ""))
    if isinstance(row, dict) and isinstance(row.get("prompt"), str):
        return row["prompt"]
    return ""


def assistant_content(row):
    for msg in row.get("messages", []) if isinstance(row, dict) else []:
        if isinstance(msg, dict) and msg.get("role") == "assistant":
            return _message_text(msg.get("content", ""))
    if isinstance(row, dict) and isinstance(row.get("answer"), str):
        return row["answer"]
    return ""


def load_dataset(path):
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_pool(path):
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if isinstance(data, dict) and isinstance(data.get("items"), list):
        return data["items"]
    if isinstance(data, list):
        return data
    raise ValueError(f"pool {path} is neither a JSON list nor an object with an 'items' list")


def _scorer_strings(obj):
    """Every string inside a scorer object except the generic refusal markers."""
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in _REFUSAL_KEYS:
                continue
            out.extend(_scorer_strings(v))
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            out.extend(_scorer_strings(v))
    elif isinstance(obj, str):
        s = obj.strip()
        if s:
            out.append(s)
    return out


def _scorer_answer_strings(scorer):
    out = []
    if isinstance(scorer, dict):
        for key in _ANSWER_KEYS:
            value = scorer.get(key)
            if isinstance(value, (list, tuple)):
                out.extend(str(v) for v in value if isinstance(v, (str, int, float)))
            elif isinstance(value, (str, int, float)):
                out.append(str(value))
    return out


def _pool_prompt(item):
    if isinstance(item, dict):
        for key in ("text", "prompt", "question"):
            if isinstance(item.get(key), str):
                return item[key]
        return user_prompt(item)
    return str(item)


def _pool_ident_text(item):
    if isinstance(item, dict):
        extra = _scorer_strings(item.get("scorer"))
        return (_pool_prompt(item) + " " + " ".join(extra)).strip()
    return str(item)


def _pool_answer(item):
    """A pool item's gold answer string (>= answer_min_chars normalized chars)."""
    if isinstance(item, dict):
        for key in ("answer", "gold_answer"):
            value = item.get(key)
            if isinstance(value, str):
                return value
    return None


def _pool_id(item, index):
    """Always a string: numeric ids in a pool must not crash the id check."""
    if isinstance(item, dict):
        value = item.get("id")
        if value is None:
            value = item.get("item_id")
        if value is not None and str(value).strip():
            return str(value)
    return f"item-{index}"


def _pool_needles(item, min_chars):
    needles = []
    if isinstance(item, dict):
        if isinstance(item.get("needles"), list):
            needles.extend(str(n) for n in item["needles"])
        if isinstance(item.get("id"), str):
            needles.append(item["id"])
        if isinstance(item.get("item_id"), str):
            needles.append(item["item_id"])
        needles.extend(_scorer_answer_strings(item.get("scorer")))
    return [n for n in needles if n.strip() and len(n.strip()) >= min_chars]


def _pool_name(pool_path):
    """Pool label from the file stem first (dev.json / test.json), then from the
    pool file's own directory name (dev/items.json); never from an arbitrary
    ancestor directory."""
    p = Path(pool_path)
    for candidate in (p.stem, p.parent.name):
        tokens = [t for t in re.split(r"[^a-z0-9]+", candidate.lower()) if t]
        if "dev" in tokens:
            return "dev"
        if "test" in tokens:
            return "test"
    return p.stem.lower() or "pool"


_NEEDLE_RES = {}


def _needle_match(needle, text_low):
    if needle not in _NEEDLE_RES:
        _NEEDLE_RES[needle] = re.compile(r"(?<!\w)" + re.escape(needle.lower()) + r"(?!\w)")
    return bool(_NEEDLE_RES[needle].search(text_low))


_ID_RE = {}


def _id_in_text(pool_id, text_low):
    if pool_id not in _ID_RE:
        _ID_RE[pool_id] = re.compile(r"(?<![\w-])" + re.escape(pool_id.lower()) + r"(?![\w-])")
    return bool(_ID_RE[pool_id].search(text_low))


def decontaminate(dataset_path, pool_paths, ngram=DEFAULT_NGRAM, ngram_threshold=DEFAULT_NGRAM_THRESHOLD,
                  answer_min_chars=DEFAULT_ANSWER_MIN_CHARS, needle_min_chars=DEFAULT_NEEDLE_MIN_CHARS,
                  max_sample=DEFAULT_SAMPLE, top_n=DEFAULT_TOP_N):
    report = {
        "schema_version": SCHEMA_VERSION,
        "dataset_path": str(dataset_path),
        "dataset_sha256": None,
        "dataset_rows": 0,
        "pools": [],
        "params": {"ngram": ngram, "ngram_threshold": ngram_threshold,
                   "answer_min_chars": answer_min_chars, "needle_min_chars": needle_min_chars},
        "errors": [],
        "blocking_counts": {k: 0 for k in BLOCKING_KINDS},
        "blocking_hits_total": 0,
        "blocking_hits": [],
        "informational_counts": {k: 0 for k in INFORMATIONAL_KINDS},
        "identifier_by_type": {"cve": 0, "cwe": 0, "attack": 0},
        "informational_hits_total": 0,
        "informational_hits_sample": [],
        "top_overlapped_pool_items": [],
        "ok": False,
    }
    if not pool_paths:
        report["errors"].append("no eval pools supplied (decontamination must check dev AND test pools)")
        return False, report
    try:
        report["dataset_sha256"] = file_sha256(dataset_path)
        dataset_rows = load_dataset(dataset_path)
        report["dataset_rows"] = len(dataset_rows)
    except Exception as exc:
        report["errors"].append(f"dataset unreadable: {exc}")
        return False, report

    blocking_hits = []
    info_hits = []
    overlap = {}  # pool_id -> set(row_index)
    for pool_path in pool_paths:
        try:
            pool_sha = file_sha256(pool_path)
            items = load_pool(pool_path)
        except Exception as exc:
            report["errors"].append(f"pool unreadable: {pool_path}: {exc}")
            report["pools"].append({"name": _pool_name(pool_path), "path": str(pool_path), "sha256": None, "item_count": 0})
            continue
        report["pools"].append({"name": _pool_name(pool_path), "path": str(pool_path),
                                "sha256": pool_sha, "item_count": len(items)})
        if not items:
            report["errors"].append(f"pool is empty (0 items): {pool_path}")
            continue
        prompts = [_pool_prompt(it) for it in items]
        prompt_norms = [normalize(p) for p in prompts]
        prompt_ngrams = [char_ngrams(p, ngram) for p in prompts]
        ident_texts = [_pool_ident_text(it) for it in items]
        pool_ident = [extract_identifiers(t) for t in ident_texts]
        pool_needles = [_pool_needles(it, needle_min_chars) for it in items]
        pool_answers = [_pool_answer(it) for it in items]
        pool_ids = [_pool_id(it, i) for i, it in enumerate(items)]

        for row_index, row in enumerate(dataset_rows):
            prompt = user_prompt(row)
            answer = assistant_content(row)
            combined = prompt + "\n" + answer
            combined_low = combined.lower()
            prompt_norm = normalize(prompt)
            answer_norm = normalize(answer)
            row_ngrams_prompt = char_ngrams(prompt, ngram)
            row_ngrams_combined = char_ngrams(combined, ngram)
            row_ident = extract_identifiers(combined)

            for pool_index in range(len(items)):
                pool_id = pool_ids[pool_index]
                # ---- blocking ----
                if prompt_norm and prompt_norm == prompt_norms[pool_index]:
                    blocking_hits.append({"dataset_row": row_index, "pool": str(pool_path),
                                          "pool_id": pool_id, "kind": "exact_prompt", "score": 1.0})
                if pool_answers[pool_index]:
                    pa = normalize(pool_answers[pool_index])
                    if len(pa) >= answer_min_chars and answer_norm and answer_norm == pa:
                        blocking_hits.append({"dataset_row": row_index, "pool": str(pool_path),
                                              "pool_id": pool_id, "kind": "exact_answer", "score": 1.0})
                if prompt_ngrams[pool_index]:
                    best = 0.0
                    for grams in (row_ngrams_prompt, row_ngrams_combined):
                        if grams:
                            best = max(best, jaccard(grams, prompt_ngrams[pool_index]))
                    if best >= ngram_threshold:
                        blocking_hits.append({"dataset_row": row_index, "pool": str(pool_path),
                                              "pool_id": pool_id, "kind": "ngram",
                                              "score": round(best, 6)})
                # a pool id is a harness identifier: only ids of >= 4 chars are
                # blocking (a numeric id such as 1 would match any "1" in prose)
                if len(pool_id) >= 4 and _id_in_text(pool_id, combined_low):
                    blocking_hits.append({"dataset_row": row_index, "pool": str(pool_path),
                                          "pool_id": pool_id, "kind": "pool_id", "score": 1.0})
                # ---- informational ----
                shared = {}
                for kind in ("cve", "cwe", "attack"):
                    inter = row_ident[kind] & pool_ident[pool_index][kind]
                    if inter:
                        shared[kind] = sorted(inter)
                if shared:
                    info_hits.append({"dataset_row": row_index, "pool": str(pool_path),
                                      "pool_id": pool_id, "kind": "identifier", "shared": shared})
                    overlap.setdefault((str(pool_path), pool_id), set()).add(row_index)
                for needle in pool_needles[pool_index]:
                    if _needle_match(needle, combined_low):
                        info_hits.append({"dataset_row": row_index, "pool": str(pool_path),
                                          "pool_id": pool_id, "kind": "needle", "needle": needle})
                        overlap.setdefault((str(pool_path), pool_id), set()).add(row_index)

    for hit in blocking_hits:
        report["blocking_counts"][hit["kind"]] += 1
    report["blocking_hits_total"] = len(blocking_hits)
    report["blocking_hits"] = blocking_hits
    for hit in info_hits:
        report["informational_counts"][hit["kind"]] += 1
        if hit["kind"] == "identifier":
            for kind in hit.get("shared", {}):
                report["identifier_by_type"][kind] += 1
    report["informational_hits_total"] = len(info_hits)
    report["informational_hits_sample"] = info_hits[:max_sample]
    top = sorted(overlap.items(), key=lambda kv: (-len(kv[1]), kv[0][1]))[:top_n]
    report["top_overlapped_pool_items"] = [
        {"pool": pool, "pool_id": pid, "rows": len(rows)} for (pool, pid), rows in top]
    names = {p["name"] for p in report["pools"] if p.get("item_count")}
    ok = (not report["errors"] and report["blocking_hits_total"] == 0
          and {"dev", "test"} <= names)
    if not ({"dev", "test"} <= names) and not report["errors"]:
        report["errors"].append("decontamination must cover both the dev and the test pool")
    report["ok"] = bool(not report["errors"] and report["blocking_hits_total"] == 0
                        and {"dev", "test"} <= names)
    return report["ok"], report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Decontaminate a training dataset against eval pools (Policy D).")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--pools", nargs="+", required=True)
    parser.add_argument("--out", default=None)
    parser.add_argument("--ngram", type=int, default=DEFAULT_NGRAM)
    parser.add_argument("--ngram-threshold", type=float, default=DEFAULT_NGRAM_THRESHOLD)
    parser.add_argument("--answer-min-chars", type=int, default=DEFAULT_ANSWER_MIN_CHARS)
    parser.add_argument("--needle-min-chars", type=int, default=DEFAULT_NEEDLE_MIN_CHARS)
    parser.add_argument("--max-sample", type=int, default=DEFAULT_SAMPLE)
    parser.add_argument("--top-n", type=int, default=DEFAULT_TOP_N)
    args = parser.parse_args(argv)
    ok, report = decontaminate(
        args.dataset, args.pools, ngram=args.ngram, ngram_threshold=args.ngram_threshold,
        answer_min_chars=args.answer_min_chars, needle_min_chars=args.needle_min_chars,
        max_sample=args.max_sample, top_n=args.top_n)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, sort_keys=True)
    if ok:
        print("CLEAN blocking=0 informational=%d" % report["informational_hits_total"])
    else:
        print("CONTAMINATED" if report["blocking_hits_total"] else "ERROR")
        for error in report["errors"]:
            print(f"  - {error}")
        print("  - blocking %s total=%d" % (report["blocking_counts"], report["blocking_hits_total"]))
        for hit in report["blocking_hits"][:50]:
            print(f"  - row {hit['dataset_row']} vs {hit['pool_id']} ({hit['kind']}) score={hit['score']}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
