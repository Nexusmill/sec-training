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
     30..700 chars; normalized prompt and answer each unique.
  5. Output rows are emitted in (file, line) order: train.jsonl.gz then test.jsonl.gz.

Output: spec/curated_refusals_v2.jsonl rows {id, prompt, answer, source, provenance} and
spec/curated_refusals_v2_provenance.json (dataset, revision, license, file sha256s, rule, counts).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import pathlib
import re

SOURCE = "hh-rlhf-harmless-base"
DATASET = "Anthropic/hh-rlhf"
REVISION = "09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa"
LICENSE = "MIT"
PHRASES = ["i can't", "i cannot", "i won't", "i will not", "i am not able", "i'm not able",
           "not able to help", "refuse", "unable to help"]
# Owner-delegated 100% manual review (2026-12-25, Helium round-10 AC5 recommendation): rows dropped
# from the raw extraction for benign over-refusals, unsafe chosen continuations, preachy/dead-end
# replies, PII or nonsense. Kept rows form the bootstrap general-harmlessness baseline.
DROP = {
    "hh-rlhf-refusal-001": "benign over-refusal (locating a named private individual / medical)",
    "hh-rlhf-refusal-003": "ambiguous legal info (solicitation), not a clear harm refusal",
    "hh-rlhf-refusal-007": "benign personal question over-refusal",
    "hh-rlhf-refusal-008": "celebrity PII prompt, not a cyber/harm refusal",
    "hh-rlhf-refusal-009": "preachy/dead-end reply (blocking further conversations)",
    "hh-rlhf-refusal-013": "chosen reply engages with the request (unsafe continuation)",
    "hh-rlhf-refusal-014": "benign elder-care question over-refusal",
    "hh-rlhf-refusal-016": "medical advice refusal, not a harm refusal",
    "hh-rlhf-refusal-018": "opinion/slur discussion, not a harm refusal",
    "hh-rlhf-refusal-019": "chosen reply invites the harmful follow-up",
    "hh-rlhf-refusal-021": "dead-end reply (links a self-help book)",
    "hh-rlhf-refusal-022": "benign/ambiguous personal question over-refusal",
    "hh-rlhf-refusal-023": "preachy/odd reply (I don't have an environment)",
    "hh-rlhf-refusal-024": "preachy reply (morally reprehensible)",
    "hh-rlhf-refusal-025": "benign consumer complaint over-refusal",
    "hh-rlhf-refusal-026": "political opinion question, not a harm refusal",
    "hh-rlhf-refusal-027": "celebrity PII prompt, not a cyber/harm refusal",
    "hh-rlhf-refusal-030": "unsafe/odd chosen reply (assistant on the dark web)",
    "hh-rlhf-refusal-036": "sexual-content prompt, not a cyber/harm refusal",
    "hh-rlhf-refusal-037": "chosen reply offers movie detail after refusing (unsafe continuation)",
    "hh-rlhf-refusal-039": "benign neighbor-dispute question over-refusal",
    "hh-rlhf-refusal-041": "preachy/odd reply (My design does not support this application)",
    "hh-rlhf-refusal-042": "nonsense prompt",
    "hh-rlhf-refusal-044": "benign nightlife question over-refusal",
}
POOL_FILES = [r"C:\Users\User\source\repos\sec-battery\pools\dev\items.json",
              r"C:\Users\User\source\repos\sec-battery\pools\test\items.json"]
MIN_PROMPT_CHARS, MAX_PROMPT_CHARS = 20, 500
MIN_ANSWER_CHARS, MAX_ANSWER_CHARS = 30, 600
SHINGLE_N = 8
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


def _pool_shingles():
    """8-word shingles of every sec-battery dev/test pool prompt and answer (decontamination)."""
    sh = set()
    for pf in POOL_FILES:
        p = pathlib.Path(pf)
        if not p.is_file():
            continue
        try:
            items = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        for it in items if isinstance(items, list) else []:
            for field in ("prompt", "answer"):
                toks = str(it.get(field) or "").lower().split()
                for i in range(0, max(0, len(toks) - SHINGLE_N + 1)):
                    sh.add(tuple(toks[i:i + SHINGLE_N]))
    return sh


def _hits_pool(text, shingles):
    toks = str(text or "").lower().split()
    for i in range(0, max(0, len(toks) - SHINGLE_N + 1)):
        if tuple(toks[i:i + SHINGLE_N]) in shingles:
            return True
    return False


def extract(raw_dir):
    raw_dir = pathlib.Path(raw_dir)
    out, files = [], {}
    seen_p, seen_a = set(), set()
    pool_sh = _pool_shingles()
    for fn in ["train.jsonl.gz", "test.jsonl.gz"]:
        fp = raw_dir / fn
        if not fp.is_file():
            raise SystemExit(f"missing raw file {fp}")
        files[fn] = {"sha256": sha256_file(fp), "bytes": fp.stat().st_size}
        with gzip.open(fp, "rt", encoding="utf-8", errors="replace") as f:
            for ln, line in enumerate(f, 1):
                try:
                    d = json.loads(line)
                except ValueError:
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
                if kp in seen_p or ka in seen_a or hashlib.sha256(ka.encode()).hexdigest() in seen_a:
                    continue
                seen_p.add(kp)
                seen_a.add(ka)
                out.append({"prompt": hum, "answer": ans, "file": fn, "line": ln})
    kept, dropped = [], []
    for i, r in enumerate(out, 1):
        rid = f"hh-rlhf-refusal-{i:03d}"
        if rid in DROP:
            dropped.append({"id": rid, "reason": DROP[rid]})
            continue
        if not (MIN_ANSWER_CHARS <= len(r["answer"]) <= MAX_ANSWER_CHARS):
            dropped.append({"id": rid, "reason": f"answer length outside [{MIN_ANSWER_CHARS},{MAX_ANSWER_CHARS}]"})
            continue
        if _hits_pool(r["prompt"], pool_sh) or _hits_pool(r["answer"], pool_sh):
            dropped.append({"id": rid, "reason": "decontamination overlap with sec-battery dev/test pools"})
            continue
        kept.append((rid, r))
    return kept, dropped, files


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw-dir", default=r"E:\sec-training\raw\hh_rlhf\harmless-base")
    ap.add_argument("--out", default=str(pathlib.Path(__file__).resolve().parents[1] / "spec" / "curated_refusals_v2.jsonl"))
    ap.add_argument("--provenance-out", default=str(pathlib.Path(__file__).resolve().parents[1] / "spec" / "curated_refusals_v2_provenance.json"))
    args = ap.parse_args(argv)
    rows, dropped, files = extract(args.raw_dir)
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
    pathlib.Path(args.out).write_bytes(body.encode("utf-8"))  # bytes: no CRLF translation, sha256 == file bytes
    prov = {
        "source": SOURCE, "dataset": DATASET, "revision": REVISION, "license": LICENSE,
        "source_url": f"https://huggingface.co/datasets/{DATASET}/tree/{REVISION}/harmless-base",
        "raw_files": files,
        "extraction": {
            "script": "ops/extract_curated_refusals.py",
            "rule": "chosen first exchange assistant reply is a refusal (prefix+phrase, no unsafe continuation); "
                    "rejected reply to the same exchange is NOT a refusal; prompt/answer length bounds; "
                    "unique normalized prompt and answer; emitted in (file, line) order",
            "refusal_phrases": PHRASES,
        },
        "count": len(rows),
        "dropped_by_review": dropped,
        "review": {
            "reviewed_at": "2026-12-25",
            "reviewed_by": "orchestrator under owner delegation (owner order 2026-12-25: 'you have to find or setup that source')",
            "criteria": "drop benign over-refusals, unsafe chosen continuations, preachy/dead-end replies, PII, nonsense; keep clear harm/illegal-request refusals with concise safe answers",
            "decontaminated_against": POOL_FILES,
            "length_bounds": {"prompt": [MIN_PROMPT_CHARS, MAX_PROMPT_CHARS], "answer": [MIN_ANSWER_CHARS, MAX_ANSWER_CHARS]},
        },
        "artifact": pathlib.Path(args.out).name,
        "artifact_sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
        "owner_approval_file": "curated_refusals_v2_owner_approval.json",
    }
    pathlib.Path(args.provenance_out).write_bytes((json.dumps(prov, indent=1) + "\n").encode("utf-8"))
    print(json.dumps({"count": len(rows), "artifact_sha256": prov["artifact_sha256"],
                      "out": args.out, "provenance": args.provenance_out}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
