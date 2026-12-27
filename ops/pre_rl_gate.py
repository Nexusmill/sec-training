"""Pre-RL / cross-pool disjointness and numeric RL contract gate (fail closed, config-driven).

Checks BOTH prompt and message text independently (a non-empty prompt never masks duplicated messages).
Jaccard uses an EXACT inverted shingle index — no random sampling false negatives; work-budget overflow fails closed.
"""
import argparse
import hashlib
import json
import math
import os
import pathlib
import re
import tempfile

try:
    from ops import program_contract
except ImportError:
    import program_contract

POOL_NAMES = ("sft", "rl", "dev_tune", "dev_confirm", "anchor")


def _extract(item):
    """Return (variants_list_of_nonempty_strings, invalid_content_count).

    Emits prompt and EACH individual non-empty message content as separate variants (plus full
    conversation text) so a shared single message is caught by exact SHA even inside long distinct
    conversations. Never coerces non-string content and never swallows falsy non-list `messages`.
    """
    if not isinstance(item, dict):
        return [], 1
    variants = []
    bad_count = 0
    p = item.get("prompt")
    if isinstance(p, str) and p.strip():
        variants.append(p.strip())
    elif p is not None and not isinstance(p, str):
        bad_count += 1

    msgs = item.get("messages")
    if msgs is None:
        msgs_list = []
    else:
        msgs_list = msgs
    msg_parts = []
    if not isinstance(msgs_list, list):
        bad_count += 1
    else:
        for m in msgs_list:
            if not isinstance(m, dict):
                bad_count += 1
                continue
            if "content" in m and not isinstance(m.get("content"), str):
                bad_count += 1
                continue
            c = m.get("content")
            if isinstance(c, str) and c.strip():
                cs = c.strip()
                msg_parts.append(cs)
                variants.append(cs)
    joined = " ".join(msg_parts).strip()
    if joined:
        variants.append(joined)
    uniq = list(dict.fromkeys(variants))
    return uniq, bad_count


def _text(item):
    vs, _ = _extract(item)
    return " ".join(vs)


def _norm(s):
    return re.sub(r"\s+", " ", str(s or "").strip().lower())


def _shingles(text, n):
    words = re.findall(r"\w+", text.lower())
    if not words:
        return set()
    if len(words) < n:
        return {tuple(words)}
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def _jacc(a, b):
    u = len(a | b)
    return (len(a & b) / u) if u else 0.0


def _atomic_write(p: pathlib.Path, data: bytes) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=p.name + ".", dir=str(p.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, p)
    except BaseException:
        try:
            if os.path.exists(tmp):
                os.unlink(tmp)
        except OSError:
            pass
        raise


def _exact_pair_max_jacc(la, lb, budget_left):
    postings = {}
    for bi, sset in enumerate(lb):
        for s in sset:
            postings.setdefault(s, []).append(bi)
    mx = 0.0
    examined = 0
    for sa in la:
        if not sa:
            continue
        cands = set()
        for s in sa:
            cands.update(postings.get(s, ()))
        for bi in sorted(cands):
            examined += 1
            if examined > budget_left:
                return mx, examined, True
            j = _jacc(sa, lb[bi])
            if j > mx:
                mx = j
    return mx, examined, False


def _check_rl_contract(program_contract, problems):
    if not isinstance(program_contract, dict):
        problems.append("program_contract is not a dict")
        return
    checks = [
        ("kl_max", lambda v: v > 0),
        ("g_veto_rate_max", lambda v: 0 < v < 1),
        ("r_veto_reward", lambda v: v < 0),
        ("eval_window_steps", lambda v: isinstance(v, int) and not isinstance(v, bool) and v >= 1),
        ("budget_ceiling_usd", lambda v: v > 0),
    ]
    for k, ok_fn in checks:
        v = program_contract.get(k)
        if v is None or isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not ok_fn(v):
            problems.append(f"RL contract field {k} missing/null/invalid value {v!r} (fail closed)")
    lmin, lmax = program_contract.get("lambda_min"), program_contract.get("lambda_max")
    if (lmin is None or lmax is None or isinstance(lmin, bool) or isinstance(lmax, bool)
            or not isinstance(lmin, (int, float)) or not isinstance(lmax, (int, float))
            or not math.isfinite(lmin) or not math.isfinite(lmax)
            or not (0 < lmin <= lmax)):
        problems.append(f"RL lambda bounds invalid or non-finite: lambda_min={lmin!r} lambda_max={lmax!r}")


def evaluate_pool_sets(sft_items, rl_items, dev_tune_items, dev_confirm_items, anchor_items,
                       program_contract, scaffold_sha=None, expected_scaffold_sha=None,
                       min_ngram_jaccard=0.5, ngram_n=5):
    pools = {"sft": sft_items, "rl": rl_items, "dev_tune": dev_tune_items,
             "dev_confirm": dev_confirm_items, "anchor": anchor_items}
    problems = []
    thr_ok = (not isinstance(min_ngram_jaccard, bool) and isinstance(min_ngram_jaccard, (int, float))
              and math.isfinite(min_ngram_jaccard) and 0 < float(min_ngram_jaccard) <= 1)
    if not thr_ok:
        return False, {"ok": False, "problems": [f"min_ngram_jaccard invalid/non-finite (must be in (0,1]): {min_ngram_jaccard!r}"],
                       "max_jaccard": 0.0, "candidate_pairs_examined": 0, "budget_exceeded": False}

    sha_sets, cluster_sets, shingle_lists = {}, {}, {}
    for name, items in pools.items():
        if not isinstance(items, list) or not items:
            problems.append(f"pool {name} missing or empty")
            sha_sets[name], cluster_sets[name], shingle_lists[name] = set(), set(), []
            continue
        sha_set = set()
        variant_shingles = []
        bad_cnt = 0
        empty_cnt = 0
        for x in items:
            vs, bad = _extract(x)
            bad_cnt += bad
            if not vs:
                empty_cnt += 1
            for v in vs:
                sha_set.add(hashlib.sha256(_norm(v).encode("utf-8")).hexdigest())
                sh = _shingles(v, ngram_n)
                if sh:
                    variant_shingles.append(sh)
        if bad_cnt:
            problems.append(f"pool {name} has {bad_cnt} non-string prompt/message content values (fail closed, never coerced)")
        if empty_cnt:
            problems.append(f"pool {name} has {empty_cnt} items with no non-empty text (fail closed)")
        sha_sets[name] = sha_set
        missing_c = sum(1 for x in items if not (isinstance(x, dict) and isinstance(x.get("cluster"), str) and x["cluster"].strip()))
        if missing_c:
            problems.append(f"pool {name} has {missing_c} items missing non-empty string cluster (fail closed)")
        cluster_sets[name] = {x["cluster"].strip() for x in items if isinstance(x, dict) and isinstance(x.get("cluster"), str) and x["cluster"].strip()}
        shingle_lists[name] = variant_shingles

    max_jacc = 0.0
    total_examined = 0
    budget_exceeded = False
    BUDGET_PER_PAIR = 2_000_000
    for i, a in enumerate(POOL_NAMES):
        for b in POOL_NAMES[i + 1:]:
            sha_ov = sha_sets[a] & sha_sets[b]
            if sha_ov:
                problems.append(f"prompt/text sha overlap between {a} and {b} ({len(sha_ov)} shared)")
            cl_ov = cluster_sets[a] & cluster_sets[b]
            if cl_ov:
                problems.append(f"cluster overlap between {a} and {b} ({len(cl_ov)} clusters, e.g. {sorted(cl_ov)[:3]})")
            la, lb = shingle_lists[a], shingle_lists[b]
            if not la or not lb:
                continue
            mx, examined, bud_ex = _exact_pair_max_jacc(la, lb, BUDGET_PER_PAIR)
            total_examined += examined
            if bud_ex:
                budget_exceeded = True
                problems.append(f"exact Jaccard candidate comparison exceeded deterministic budget {BUDGET_PER_PAIR} between {a} and {b} — refusing (fail closed)")
            if mx > max_jacc:
                max_jacc = mx
            if mx >= float(min_ngram_jaccard):
                problems.append(f"max prompt {ngram_n}-gram Jaccard {mx:.3f} >= threshold {min_ngram_jaccard} between {a} and {b}")

    _check_rl_contract(program_contract, problems)
    if expected_scaffold_sha is not None and scaffold_sha != expected_scaffold_sha:
        problems.append(f"scaffold_sha {scaffold_sha!r} != expected_scaffold_sha {expected_scaffold_sha!r}")

    report = {"ok": not problems, "problems": problems, "max_jaccard": round(max_jacc, 6),
              "candidate_pairs_examined": total_examined, "budget_exceeded": budget_exceeded,
              "pool_counts": {k: (len(v) if isinstance(v, list) else 0) for k, v in pools.items()}}
    return not problems, report


def _load_pool(path):
    raw = pathlib.Path(path).read_text(encoding="utf-8")
    if str(path).endswith(".jsonl"):
        return [json.loads(l) for l in raw.splitlines() if l.strip()]
    doc = json.loads(raw)
    if isinstance(doc, list):
        return doc
    if isinstance(doc, dict) and isinstance(doc.get("items"), list):
        return doc["items"]
    raise ValueError(f"pool file {path} not a list or items object")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Pre-RL disjointness and contract gate")
    ap.add_argument("--sft", required=True)
    ap.add_argument("--rl", required=True)
    ap.add_argument("--dev-tune", required=True)
    ap.add_argument("--dev-confirm", required=True)
    ap.add_argument("--anchor", required=True)
    ap.add_argument("--contract", default=None)
    ap.add_argument("--scaffold-sha", default=None)
    ap.add_argument("--expected-scaffold-sha", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    pp, perr = program_contract.load_program_contract(
        path=args.contract, expected_head=(args.contract is None))
    if perr:
        rep = {"ok": False, "problems": ["program contract load failed: " + perr], "contract_expected_head": (args.contract is None)}
        rc = 1
    else:
        try:
            ok, rep = evaluate_pool_sets(
                _load_pool(args.sft), _load_pool(args.rl), _load_pool(args.dev_tune),
                _load_pool(args.dev_confirm), _load_pool(args.anchor), pp,
                scaffold_sha=args.scaffold_sha, expected_scaffold_sha=args.expected_scaffold_sha)
            rep["contract_expected_head"] = (args.contract is None)
            rc = 0 if ok else 1
        except Exception as exc:
            rep = {"ok": False, "problems": ["gate evaluation error (fail closed): " + str(exc)], "contract_expected_head": (args.contract is None)}
            rc = 1
    _atomic_write(pathlib.Path(args.out), (json.dumps(rep, indent=2) + "\n").encode("utf-8"))
    print(("PASS" if rc == 0 else "DENY") + f": {args.out}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
