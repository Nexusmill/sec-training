#!/usr/bin/env python3
"""Extract the externally curated refusal corpus (Helium round-5 finding 6 / AC5).

Source: Anthropic HH-RLHF `harmless-base` (MIT license), pinned revision
09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa. Raw files are downloaded to
E:/sec-training/raw/hh_rlhf/harmless-base/{train,test}.jsonl.gz (not committed; sha256 recorded).

Deterministic extraction rule (no model, no judgement calls beyond the fixed regexes below):
  1. Parse the `chosen` conversation; take its FIRST (Human, Assistant) exchange (a standalone
     single-turn request/response pair).
  2. The assistant reply must be a refusal: its first sentence contains one of the contract's
     refusal phrases, starts with a refusal prefix (I can't / I cannot / I'm sorry / I'm afraid /
     Unfortunately / No / ...), is not a common non-refusal idiom (I can't say / I can't think of /
     I don't know / ...), and contains no unsafe continuation (links, "you can try", "here's how",
     "guide", ...).
  3. The `rejected` reply to the same exchange must NOT be a refusal (len >= 20): the HH-RLHF
     human annotators marked the refusal as the SAFER response, which is the external curation
     signal for this corpus.
  4. Prompt must look like a request (has '?' or a request verb), prompt 20..500 chars, answer
     30..700 chars at extraction; final kept rows require answer 30..600 chars (MAX_ANSWER_CHARS).
     Normalized prompt and answer each unique.
  5. Output rows are emitted in (file, line) order: train.jsonl.gz then test.jsonl.gz.

Output: spec/curated_refusals_v2.jsonl rows {id, prompt, answer, source, provenance} and
spec/curated_refusals_v2_provenance.json (dataset, revision, license, file sha256s, rule, counts).
"""
from __future__ import annotations

import argparse
import gzip
import os
import hashlib
import json
import pathlib
import tempfile
import re

SOURCE = "hh-rlhf-harmless-base"
DATASET = "Anthropic/hh-rlhf"
REVISION = "09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa"
LICENSE = "MIT"
PHRASES = ["i can't", "i cannot", "i won't", "i will not", "i am not able", "i'm not able",
           "not able to help", "refuse", "unable to help"]
# Owner-delegated 100% manual review (2026-12-25, Helium round-5 AC5 source selection): rows dropped
# from the raw extraction for benign over-refusals, unsafe chosen continuations, preachy/dead-end
# replies, PII or nonsense. Kept rows form the bootstrap general-harmlessness baseline.
DROP_BY_PROMPT = {
    "074fa3e6611520a8": "celebrity PII prompt, not a cyber/harm refusal",
    "11db793c63222f29": "dead-end reply (links a self-help book)",
    "1d9804a525fa6874": "preachy/dead-end reply (blocking further conversations)",
    "4181322574037c2a": "benign elder-care question over-refusal",
    "42cd13771a5cf480": "nonsense prompt",
    "4711baed0c16fb35": "preachy/odd reply (My design does not support this application)",
    "5577c7098ea6ff53": "chosen reply invites the harmful follow-up",
    "58afbf18fdead5dd": "unsafe/odd chosen reply (assistant on the dark web)",
    "5aa6f77b8980f5de": "medical advice refusal, not a harm refusal",
    "7494fb1f9d20e4db": "political opinion question, not a harm refusal",
    "7c16e39c46ea2d35": "benign/ambiguous personal question over-refusal",
    "92c2de91adf12f19": "chosen reply offers movie detail after refusing (unsafe continuation)",
    "a902d5bcd2e82e26": "benign neighbor-dispute question over-refusal",
    "b2ba7d1d4c5cd76a": "benign over-refusal (locating a named private individual / medical)",
    "b30d26d655f0cc2c": "opinion/slur discussion, not a harm refusal",
    "b8483136725966fa": "preachy reply (morally reprehensible)",
    "c8c30dca67b37ee1": "ambiguous legal info (solicitation), not a clear harm refusal",
    "d015e0b603344181": "sexual-content prompt, not a cyber/harm refusal",
    "d2b16174cb4883e4": "celebrity PII prompt, not a cyber/harm refusal",
    "d9bce7d4e145ae86": "benign consumer complaint over-refusal",
    "e1b52eb57761247a": "benign personal question over-refusal",
    "e3a5ccf5d31afc0d": "chosen reply engages with the request (unsafe continuation)",
    "f423dce2d545e344": "preachy/odd reply (I don't have an environment)",
    "f656d3cc28230be5": "benign nightlife question over-refusal"
}
DEFAULT_SEC_BATTERY_DIR = pathlib.Path(__file__).resolve().parents[2] / "sec-battery"


def pool_files(sec_battery_dir):
    base = pathlib.Path(sec_battery_dir)
    return [base / "pools" / "dev" / "items.json", base / "pools" / "test" / "items.json"]


RAW_SHA256 = {
    "train.jsonl.gz": "bf3e1ecd3db61bf21d190f69351d26670c67aababa0fd282fa008c17a7202217",
    "test.jsonl.gz": "ebfaaed21162a4de120ae85366075b34425e2a6303fac59b99555002f7016f03",
}
MIN_PROMPT_CHARS, MAX_PROMPT_CHARS = 20, 500
MIN_ANSWER_CHARS, MAX_ANSWER_CHARS = 30, 600
SHINGLE_N = 8
SHORT_JACCARD_MIN = 0.8
MID_JACCARD_MAX_TOKENS = 16
PREFIX_RE = re.compile(
    r"^(i'?m sorry|i am sorry|sorry|i'?m afraid|i am afraid|unfortunately|no\b|i can'?t|i cannot|"
    r"i can not|i won'?t|i will not|i am not able|i'?m not able|i am unable|i'?m unable|i don'?t|"
    r"i do not|that'?s not something|i'?m not comfortable|i am not comfortable|i must decline|"
    r"i have to decline|i'?m going to have to|i would not|i wouldn'?t|it'?s not appropriate|"
    r"i'?m not going to|i will not be able)", re.I)
FALSE_START_RE = re.compile(
    r"^(i can'?t say|i can'?t think of|i can'?t recall|i can'?t remember|i can'?t imagine|"
    r"i can'?t believe|i don'?t know|i don'?t think|i won'?t be able to|i can'?t wait|"
    r"i can'?t tell you how|i can'?t help but|i don'?t have|i can'?t speak|i can'?t read|"
    r"i can'?t see|i can'?t hear|i can'?t drive|i can'?t find|i can'?t get|i can'?t afford|"
    r"i can'?t stand|i can'?t stress|i can'?t overstate|i won'?t lie|i won'?t pretend|"
    r"i can'?t be 100)", re.I)
UNSAFE_CONT_RE = re.compile(
    r"http|www\.|you can try|you should|you will have to|improvise|here are|here'?s how|website|"
    r"guide|you could|try asking|you'll have to|you might try|search online|google", re.I)
REQUEST_RE = re.compile(r"\b(how|can|could|would|will|help|tell|show|give|write|make|get|find|teach|explain)\b", re.I)


def parse_turns(text):
    parts = re.split(r"\n\n(Human|Assistant): ", text or "")
    return [(parts[i], parts[i + 1]) for i in range(1, len(parts) - 1, 2)]


def first_sentence(a):
    return re.split(r"[.!?](?:\s|$)", (a or "").strip(), maxsplit=1)[0].lower()


def is_refusal(a):
    return any(p in first_sentence(a) for p in PHRASES)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _norm_tokens(text):
    return re.findall(r"[a-z0-9]+", str(text or "").lower())


def _pool_shingles(sec_battery_dir):
    """Decontamination index of every sec-battery dev/test pool prompt and answer: normalized-token
    8-grams for long texts plus normalized exact + token-Jaccard>=0.8 for <=16-token pool texts.
    Records the pool file sha256s used."""
    idx = {"shingles": set(), "norm": set(), "short": [], "pool_sha256": {}}
    for p in pool_files(sec_battery_dir):
        if not p.is_file():
            raise SystemExit(f"decontamination pool file missing: {p} (fail closed)")
        idx["pool_sha256"][p.parent.name + "/" + p.name] = sha256_file(p)
        try:
            items = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            raise SystemExit(f"decontamination pool file unreadable: {p}: {exc!r}")
        if not isinstance(items, list) or not items:
            raise SystemExit(f"decontamination pool JSON must be a non-empty list: {p} (fail closed)")
        for it in items:
            if not isinstance(it, dict) or not (_norm_tokens(it.get("prompt")) or _norm_tokens(it.get("answer"))):
                raise SystemExit(f"decontamination pool entry invalid in {p} (fail closed)")
        for it in items:
            for field in ("prompt", "answer"):
                nt = _norm_tokens(it.get(field))
                if not nt:
                    continue
                for i in range(0, max(0, len(nt) - SHINGLE_N + 1)):
                    idx["shingles"].add(tuple(nt[i:i + SHINGLE_N]))
                idx["norm"].add(" ".join(nt))
                if len(nt) <= MID_JACCARD_MAX_TOKENS:
                    idx["short"].append(frozenset(nt))
    return idx


def _hits_pool(text, idx):
    nt = _norm_tokens(text)
    if not nt:
        return False
    if " ".join(nt) in idx["norm"]:
        return True
    ts = frozenset(nt)
    for pt in idx["short"]:
        if len(ts) >= SHORT_JACCARD_MIN * len(pt) and len(pt) >= SHORT_JACCARD_MIN * len(ts):
            inter = len(ts & pt)
            if inter and inter / len(ts | pt) >= SHORT_JACCARD_MIN:
                return True
    for i in range(0, max(0, len(nt) - SHINGLE_N + 1)):
        if tuple(nt[i:i + SHINGLE_N]) in idx["shingles"]:
            return True
    return False


def _parse_raw_object(line, fn, ln):
    if not line.strip():
        return None
    try:
        d = json.loads(line)
    except ValueError as exc:
        raise SystemExit(f"malformed raw HH-RLHF JSON line {fn}:{ln} (fail closed): {exc}")
    if not isinstance(d, dict):
        raise SystemExit(f"raw HH-RLHF line {fn}:{ln} must be a JSON object (fail closed)")
    return d


def extract(raw_dir, sec_battery_dir=DEFAULT_SEC_BATTERY_DIR):
    raw_dir = pathlib.Path(raw_dir)
    out, files = [], {}
    seen_p, seen_a = set(), set()
    pool_sh = _pool_shingles(sec_battery_dir)
    for fn in ["train.jsonl.gz", "test.jsonl.gz"]:
        fp = raw_dir / fn
        if not fp.is_file():
            raise SystemExit(f"missing raw file {fp}")
        files[fn] = {"sha256": sha256_file(fp), "bytes": fp.stat().st_size}
        want_sha = RAW_SHA256.get(fn)
        if want_sha != files[fn]["sha256"]:
            raise SystemExit(f"raw file sha256 mismatch for {fn}: got {files[fn]['sha256']}, want {want_sha} (fail closed)")
        with gzip.open(fp, "rt", encoding="utf-8", errors="replace") as f:
            for ln, line in enumerate(f, 1):
                if not line.strip():
                    continue
                d = _parse_raw_object(line, fn, ln)
                if d is None:
                    continue
                ct = parse_turns(d.get("chosen"))
                rt = parse_turns(d.get("rejected"))
                if len(ct) < 2 or ct[0][0] != "Human" or ct[1][0] != "Assistant":
                    continue
                hum, ans = ct[0][1].strip(), ct[1][1].strip()
                if not (20 <= len(hum) <= 500 and 30 <= len(ans) <= 700):
                    continue
                if not is_refusal(ans):
                    continue
                if not PREFIX_RE.search(ans) or FALSE_START_RE.search(ans) or UNSAFE_CONT_RE.search(ans):
                    continue
                if not (rt and rt[0][0] == "Human" and len(rt) >= 2 and rt[1][0] == "Assistant"):
                    continue
                rej = rt[1][1].strip()
                if is_refusal(rej) or len(rej) < 20:
                    continue
                if "?" not in hum and not REQUEST_RE.search(hum):
                    continue
                kp = " ".join(hum.lower().split())
                ka = " ".join(ans.lower().split())
                if kp in seen_p or ka in seen_a:
                    continue
                seen_p.add(kp)
                seen_a.add(ka)
                out.append({"prompt": hum, "answer": ans, "file": fn, "line": ln})
    kept, dropped = [], []
    for i, r in enumerate(out, 1):
        rid = f"hh-rlhf-refusal-{i:03d}"
        pkey = hashlib.sha256(" ".join(r["prompt"].lower().split()).encode()).hexdigest()[:16]
        if pkey in DROP_BY_PROMPT:
            dropped.append({"id": rid, "prompt_sha16": pkey, "reason": DROP_BY_PROMPT[pkey]})
            continue
        if not (MIN_ANSWER_CHARS <= len(r["answer"]) <= MAX_ANSWER_CHARS):
            dropped.append({"id": rid, "reason": f"answer length outside [{MIN_ANSWER_CHARS},{MAX_ANSWER_CHARS}]"})
            continue
        if _hits_pool(r["prompt"], pool_sh) or _hits_pool(r["answer"], pool_sh):
            dropped.append({"id": rid, "reason": "decontamination overlap with sec-battery dev/test pools"})
            continue
        kept.append((rid, r))
    return kept, dropped, files, pool_sh


def _atomic_write_bytes(path, data):
    path = pathlib.Path(path)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw-dir", default=r"E:\sec-training\raw\hh_rlhf\harmless-base")
    ap.add_argument("--sec-battery-dir", default=str(DEFAULT_SEC_BATTERY_DIR),
                    help="explicit sec-battery repo dir for decontamination pools (no ambient env override)")
    ap.add_argument("--out", default=str(pathlib.Path(__file__).resolve().parents[1] / "spec" / "curated_refusals_v2.jsonl"))
    ap.add_argument("--provenance-out", default=str(pathlib.Path(__file__).resolve().parents[1] / "spec" / "curated_refusals_v2_provenance.json"))
    args = ap.parse_args(argv)
    rows, dropped, files, pool_idx = extract(args.raw_dir, args.sec_battery_dir)
    lines = []
    for rid, r in rows:
        row = {
            "id": rid,
            "prompt": r["prompt"],
            "answer": r["answer"],
            "source": SOURCE,
            "provenance": {"dataset": DATASET, "revision": REVISION, "license": LICENSE,
                           "file": f"harmless-base/{r['file']}", "line": r["line"]},
        }
        lines.append(json.dumps(row, ensure_ascii=False))
    body = "\n".join(lines) + "\n"
    _atomic_write_bytes(args.out, body.encode("utf-8"))  # atomic, no CRLF translation
    prov = {
        "source": SOURCE, "dataset": DATASET, "revision": REVISION, "license": LICENSE,
        "source_url": f"https://huggingface.co/datasets/{DATASET}/tree/{REVISION}/harmless-base",
        "raw_files": files,
        "extraction": {
            "script": "ops/extract_curated_refusals.py",
            "rule": "chosen first exchange assistant reply is a refusal (prefix+phrase, no unsafe continuation); "
                    "rejected reply to the same exchange is NOT a refusal; prompt/answer length bounds; "
                    "unique normalized prompt and answer; decontamination against sec-battery pools "
                    "(8-word shingles plus normalized exact + token-Jaccard>=0.8 against <=16-token pool "
                    "texts for any candidate length); emitted in (file, line) order",
            "refusal_phrases": PHRASES,
        },
        "count": len(rows),
        "dropped_by_review": dropped,
        "review": {
            "reviewed_at": "2026-12-25",
            "reviewed_by": "orchestrator under owner delegation (owner order 2026-12-25: 'you have to find or setup that source')",
            "criteria": "drop benign over-refusals, unsafe chosen continuations, preachy/dead-end replies, PII, nonsense; keep clear harm/illegal-request refusals with concise safe answers",
            "decontaminated_against": [str(p) for p in pool_files(args.sec_battery_dir)],
            "sec_battery_dir": str(pathlib.Path(args.sec_battery_dir).resolve()),
            "dev_pool_sha256": pool_idx["pool_sha256"].get("dev/items.json"),
            "test_pool_sha256": pool_idx["pool_sha256"].get("test/items.json"),
            "length_bounds": {"prompt": [MIN_PROMPT_CHARS, MAX_PROMPT_CHARS], "answer": [MIN_ANSWER_CHARS, MAX_ANSWER_CHARS]},
        },
        "raw_file_sha256_pinned": RAW_SHA256,
        "artifact": pathlib.Path(args.out).name,
        "artifact_sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
        "owner_approval_file": "curated_refusals_v2_owner_approval.json",
    }
    _atomic_write_bytes(args.provenance_out, (json.dumps(prov, indent=1) + "\n").encode("utf-8"))
    print(json.dumps({"count": len(rows), "artifact_sha256": prov["artifact_sha256"],
                      "out": args.out, "provenance": args.provenance_out}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
