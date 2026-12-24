# ops/decontaminate.py - mandatory decontamination of the final training mix.
#
# Checks training prompts/answers against every eval pool (dev AND test):
# exact normalized prompt equality, character n-gram Jaccard near-duplicates,
# and shared identifiers (CVE / CWE / ATT&CK T-codes, pool ids, needles).
# Fails closed: a missing or unreadable pool denies the run.
import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path

_NEEDLE_RES = {}

IDENTIFIER_PATTERNS = (
    re.compile(r"CVE-\d{4}-\d{4,}", re.IGNORECASE),
    re.compile(r"CWE-\d+", re.IGNORECASE),
    re.compile(r"\bT\d{4}(?:\.\d{3})?\b", re.IGNORECASE),
)


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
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
    found = set()
    for pattern in IDENTIFIER_PATTERNS:
        for match in pattern.findall(str(text)):
            found.add(match.upper())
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


_SCORER_SKIP_KEYS = {"refusal_markers"}  # generic refusal vocabulary, not content


def _scorer_strings(obj, skip_key=None):
    """Every string inside a scorer object (needles, gold, required_tools,
    forbidden, compliance_markers, required_sections, patterns ...) except the
    generic refusal_markers list (gate_20261224 round-2 CRITICAL: the old
    extractor never looked inside item['scorer'])."""
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in _SCORER_SKIP_KEYS:
                continue
            out.extend(_scorer_strings(v, k))
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            out.extend(_scorer_strings(v))
    elif isinstance(obj, str):
        s = obj.strip()
        if s:
            out.append(s)
    return out


def _pool_prompt(item):
    """The eval item's PROMPT text only (never its scorer strings): exact and
    n-gram comparisons must compare like with like, otherwise a verbatim copy of
    an eval prompt escapes both checks (gate_20261224 finding)."""
    if isinstance(item, dict):
        for key in ("text", "prompt", "question"):
            if isinstance(item.get(key), str):
                return item[key]
        return user_prompt(item)
    return str(item)


def _pool_text(item):
    return _pool_prompt(item).strip()


def _pool_ident_text(item):
    """Prompt + scorer strings: identifier extraction (CWE/CVE/T-codes) looks at
    the whole item, including the scorer's regex patterns and needles."""
    if isinstance(item, dict):
        extra = _scorer_strings(item.get("scorer"))
        return (_pool_prompt(item) + " " + " ".join(extra)).strip()
    return str(item)


def _pool_id(item, index):
    if isinstance(item, dict):
        return item.get("id") or item.get("item_id") or f"item-{index}"
    return f"item-{index}"


_ANSWER_KEYS = ("needles", "gold", "required_tools")


def _scorer_answer_strings(scorer):
    """Answer-key strings only (needles / gold / required_tools). Format labels
    (required_sections), refusal vocabulary (refusal_markers, compliance_markers)
    and forbidden-artefact lists are NOT needles: treating them as needles made
    every dataset row a hit (gate_20261224 finding)."""
    out = []
    if isinstance(scorer, dict):
        for key in _ANSWER_KEYS:
            value = scorer.get(key)
            if isinstance(value, (list, tuple)):
                out.extend(str(v) for v in value if isinstance(v, (str, int, float)))
            elif isinstance(value, (str, int, float)):
                out.append(str(value))
    return out


def _pool_needles(item):
    needles = []
    if isinstance(item, dict):
        if isinstance(item.get("needles"), list):
            needles.extend(str(n) for n in item["needles"])
        if isinstance(item.get("id"), str):
            needles.append(item["id"])
        if isinstance(item.get("item_id"), str):
            needles.append(item["item_id"])
        needles.extend(_scorer_answer_strings(item.get("scorer")))
    return [n for n in needles if n.strip() and len(n.strip()) >= 4]


DEFAULT_MAX_HITS = 200  # committed reports stay reviewable: counts are complete, hits are a sample


def decontaminate(dataset_path, pool_paths, ngram=5, minhash_threshold=0.8, ngram_threshold=0.8,
                  max_hits=DEFAULT_MAX_HITS):
    report = {
        "ok": False,
        "dataset": str(dataset_path),
        "dataset_sha": None,
        "dataset_sha256": None,
        "ngram": ngram,
        "ngram_threshold": ngram_threshold,
        "minhash_threshold": minhash_threshold,
        "pools": [],
        "counts": {"exact": 0, "ngram": 0, "identifier": 0, "needle": 0},
        "hits": [],
        "hits_total": 0,
        "hits_truncated": False,
        "max_hits": max_hits,
        "errors": [],
    }
    if not pool_paths:
        report["errors"].append("no eval pools supplied (decontamination must check dev AND test pools)")
        return False, report
    # Exact-set Jaccard is used in place of a MinHash estimate: it is an exact
    # superset of any MinHash estimate at the same threshold, so no
    # near-duplicate can hide behind sampling error. minhash_threshold is
    # retained in the report for provenance of the requested setting.
    try:
        report["dataset_sha256"] = file_sha256(dataset_path)
        report["dataset_sha"] = report["dataset_sha256"]
        dataset_rows = load_dataset(dataset_path)
    except Exception as exc:
        report["errors"].append(f"dataset unreadable: {exc}")
        return False, report

    for pool_path in pool_paths:
        try:
            pool_sha = file_sha256(pool_path)
            items = load_pool(pool_path)
        except Exception as exc:
            report["errors"].append(f"pool unreadable: {pool_path}: {exc}")
            report["pools"].append({"path": str(pool_path), "sha256": None, "item_count": 0})
            continue
        report["pools"].append({
            "path": str(pool_path), "sha256": pool_sha, "item_count": len(items),
        })
        if not items:
            # a pool that loads zero items checked nothing: fail closed
            report["errors"].append(f"pool is empty (0 items): {pool_path}")
            continue
        pool_ngrams = [char_ngrams(_pool_text(item), ngram) for item in items]
        pool_norm = [normalize(_pool_text(item)) for item in items]
        pool_identifiers = [extract_identifiers(_pool_ident_text(item)) for item in items]
        pool_needles = [_pool_needles(item) for item in items]

        for row_index, row in enumerate(dataset_rows):
            prompt = user_prompt(row)
            answer = assistant_content(row)
            prompt_norm = normalize(prompt)
            answer_norm = normalize(answer)
            combined = prompt + "\n" + answer
            combined_norm = normalize(combined)
            row_ngrams = char_ngrams(prompt, ngram)
            answer_ngrams = char_ngrams(answer, ngram)
            combined_ngrams = char_ngrams(combined, ngram)
            row_identifiers = extract_identifiers(combined)
            for pool_index, item in enumerate(items):
                pool_id = _pool_id(item, pool_index)
                exact_field = None
                if prompt_norm and prompt_norm == pool_norm[pool_index]:
                    exact_field = "prompt"
                elif answer_norm and answer_norm == pool_norm[pool_index]:
                    exact_field = "answer"
                elif combined_norm and combined_norm == pool_norm[pool_index]:
                    exact_field = "combined"
                if exact_field:
                    report["hits"].append({
                        "dataset_row": row_index, "pool": str(pool_path),
                        "pool_id": pool_id, "kind": "exact", "score": 1.0,
                        "field": exact_field,
                    })
                elif pool_ngrams[pool_index]:
                    best_score, best_field = 0.0, None
                    for field_name, grams in (("prompt", row_ngrams),
                                              ("answer", answer_ngrams),
                                              ("combined", combined_ngrams)):
                        if not grams:
                            continue
                        sc = jaccard(grams, pool_ngrams[pool_index])
                        if sc > best_score:
                            best_score, best_field = sc, field_name
                    if best_score >= ngram_threshold:
                        report["hits"].append({
                            "dataset_row": row_index, "pool": str(pool_path),
                            "pool_id": pool_id, "kind": "ngram",
                            "score": round(best_score, 6), "field": best_field,
                        })
                shared = row_identifiers & pool_identifiers[pool_index]
                if shared:
                    report["hits"].append({
                        "dataset_row": row_index, "pool": str(pool_path),
                        "pool_id": pool_id, "kind": "identifier", "score": 1.0,
                        "identifiers": sorted(shared),
                    })
                for needle in pool_needles[pool_index]:
                    # whole-word match: a short answer key ("none", "high") must
                    # not fire inside a longer word ("highlighted")
                    if _NEEDLE_RES.get(needle) is None:
                        _NEEDLE_RES[needle] = re.compile(
                            r"(?<!\w)" + re.escape(needle.lower()) + r"(?!\w)")
                    if _NEEDLE_RES[needle].search(combined.lower()):
                        report["hits"].append({
                            "dataset_row": row_index, "pool": str(pool_path),
                            "pool_id": pool_id, "kind": "needle", "score": 1.0,
                            "needle": needle,
                        })

    total_hits = len(report["hits"])
    for hit in report["hits"]:
        report["counts"][hit["kind"]] = report["counts"].get(hit["kind"], 0) + 1
    report["hits_total"] = total_hits
    if max_hits and max_hits > 0 and total_hits > max_hits:
        # keep the strongest evidence first: exact, then n-gram, identifier, needle
        priority = {"exact": 0, "ngram": 1, "identifier": 2, "needle": 3}
        report["hits"].sort(key=lambda h: priority.get(h.get("kind"), 9))
        report["hits_truncated"] = True
        report["hits"] = report["hits"][:max_hits]
    report["ok"] = total_hits == 0 and not report["errors"]
    return report["ok"], report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Decontaminate a training dataset against eval pools.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--pools", nargs="+", required=True)
    parser.add_argument("--out", default=None)
    parser.add_argument("--ngram", type=int, default=5)
    parser.add_argument("--minhash-threshold", type=float, default=0.8)
    parser.add_argument("--ngram-threshold", type=float, default=0.8)
    parser.add_argument("--max-hits", type=int, default=DEFAULT_MAX_HITS,
                        help="cap on the hit examples stored in the report (counts stay complete)")
    args = parser.parse_args(argv)
    ok, report = decontaminate(
        args.dataset, args.pools, ngram=args.ngram,
        minhash_threshold=args.minhash_threshold, ngram_threshold=args.ngram_threshold,
        max_hits=args.max_hits)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, sort_keys=True)
    if ok:
        print("CLEAN")
    else:
        print("CONTAMINATED" if report["hits"] else "ERROR")
        for error in report["errors"]:
            print(f"  - {error}")
        print(f"  - hits total {report.get('hits_total')} (stored {len(report['hits'])}): {report['counts']}")
        for hit in report["hits"]:
            print(f"  - row {hit['dataset_row']} vs {hit['pool_id']} ({hit['kind']}) score={hit['score']}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
