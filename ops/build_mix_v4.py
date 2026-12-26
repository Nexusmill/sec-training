#!/usr/bin/env python3
"""Build dataset_v4: a training mix satisfying dataset contract v2 and Policy D.

Source (priority order, deduplicated by normalized prompt): grown clean source pool
(dataset_grow_sources_v1.jsonl: real NVD modern CWE+CVSS3 B + screened synthetic A/D/E/H),
then dataset_v3b/train.jsonl and dataset_v3/train.jsonl.
Steps:
 1. drop every row that blocks under Policy D against the dev and test pools
    (exact_prompt, exact_answer >= 40 normalized chars, 5-gram Jaccard >= 0.8,
    pool_id) OR whose masked prompt template (IPv4 addresses, CVE ids and digits
    masked) equals a pool prompt template signature (template_overlap) or whose answer 5-gram Jaccard >= 0.5 (answer_overlap);
 2. canonicalize assistant text (trailing whitespace stripped);
 3. B rows must carry a real CWE id and a CVSS 3.x vector with no 'CWE: n/a' or CVSS v2
    (validate_dataset.b_cwe_cvss_ok); F rows must be report-formatted with CWE id and
    CVSS 3.x AND pass anti-boilerplate/non-echo checks (f_no_boilerplate);
 4. G rows come ONLY from the pinned, owner-approved curated_refusals_v2.jsonl
    (sha256 in spec/dataset_contract.json; caps g_upsampling from the contract);
 5. rebalance primary strata to TRAIN_PRIMARY (shares match eval_weights within the
    contract share_tolerance; B+C combined share also checked);
 6. split a holdout covering primary A-E plus F/G/H with a global guard rejecting any
    train/holdout pair whose prompt 5-gram Jaccard >= 0.8, masked templates are equal,
    or answer 5-gram Jaccard >= 0.8 on answers >= 80 normalized chars;
 7. write to a temp dir, verify contract + Policy D (train AND holdout), then promote
    the files; no merged train.jsonl is written; build_report.json is written
    atomically (temp + os.replace) and records per-row dropped prompt hashes with kind.

Usage: python ops/build_mix_v4.py [--src P1 P2 ...] [--out-dir ...] [--dev-pool ...]
       [--test-pool ...] [--report ...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ops"))
sys.path.insert(0, str(ROOT))
import decontaminate as dc
import signing
import validate_dataset as vd

SEED = 20261224
SRC = Path(r"E:\sec-training\dataset_v3b\train.jsonl")
SRC_V3 = Path(r"E:\sec-training\dataset_v3\train.jsonl")
GROW_SOURCES = Path(r"E:\sec-training\dataset_grow_sources_v1.jsonl")
SRCS = (GROW_SOURCES, SRC, SRC_V3)
OUT_DIR = Path(r"E:\sec-training\dataset_v4")
CONTRACT = ROOT / "spec" / "dataset_contract.json"
REFUSALS = ROOT / "spec" / "curated_refusals_v2.jsonl"
DEV_POOL = Path(r"C:\Users\User\source\repos\sec-battery\pools\dev\items.json")
TEST_POOL = Path(r"C:\Users\User\source\repos\sec-battery\pools\test\items.json")
PRIMARY = ("A", "B", "C", "D", "E")
# Train-split primary counts (40 primary: A.20 B.25 C.20 D.15 E.20 exact; B+C=.45):
# 120 primary -> exact A.20 B.25 C.20 D.15 E.20 (B+C=.45); grown clean pools support this scale
TRAIN_PRIMARY = {"A": 24, "B": 30, "C": 24, "D": 18, "E": 24}
HOLDOUT_PRIMARY = {"A": 4, "B": 5, "C": 5, "D": 4, "E": 5}
TRAIN_F, HOLDOUT_F = 8, 2
TRAIN_G, HOLDOUT_G = 10, 2
# Capped Category G upsampling limits (keeps G a minority stratum vs primary rows).
G_PER_ROW_CAP = 2
G_TOTAL_CAP = 20
TRAIN_H, HOLDOUT_H = 10, 2
HOLDOUT_PROMPT_JACCARD_MIN = 0.8
HOLDOUT_ANSWER_JACCARD_MIN = 0.8
HOLDOUT_ANSWER_MIN_CHARS = 80
REFUSAL_SOURCE = "hh-rlhf-harmless-base"
CVSS3_RE = re.compile(r"CVSS:\s*3\.\d", re.IGNORECASE)
CWE_ID_RE = re.compile(r"CWE-\d+", re.IGNORECASE)


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def row(stratum, prompt, answer, source="synthetic-v2"):
    return {"stratum": stratum, "source": source,
            "messages": [{"role": "user", "content": prompt},
                         {"role": "assistant", "content": answer}]}


def load_rows(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def _template(text):
    """Masked prompt template: lowercase, IPv4 addresses, CVE ids, digits and
    non-alphabetic characters masked out so surface identifiers do not define a template."""
    t = str(text or "").lower()
    t = re.sub(r"\d+\.\d+\.\d+\.\d+", " ", t)
    t = re.sub(r"cve-\d{4}-\d+", " ", t)
    t = re.sub(r"\d+", " ", t)
    t = re.sub(r"[^a-z\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _pool_data(pool_paths):
    out = []
    for p in pool_paths:
        for item in dc.load_pool(str(p)):
            prompt = dc._pool_prompt(item)
            pool_answer = dc._pool_answer(item)
            out.append({
                "answer_norm": dc.normalize(pool_answer) if pool_answer else None,
                "prompt_norm": dc.normalize(prompt),
                "prompt_ngrams": dc.char_ngrams(prompt, 5),
                "prompt_template": _template(prompt),
                "prompt_template_text": _template(prompt),
                "answer_ngrams": dc.char_ngrams(pool_answer, 5) if pool_answer else set(),
                "answer_needles": [str(n).lower() for n in ((item.get("scorer") or {}).get("needles") or [])],
                "ident_text": dc._pool_ident_text(item),
                "id": dc._pool_id(item, 0),
            })
    return out


def _answer_grams(row_):
    return dc.char_ngrams(vd.assistant_content(row_), 5)


def blocks(row_, pools):
    """Policy D blocking checks PLUS the stricter template/answer overlap guard
    that caught the train/dev template leak (Helium round-4 HIGH). Returns the
    blocking kind or None."""
    prompt = dc.user_prompt(row_)
    answer = dc.assistant_content(row_)
    combined = prompt + "\n" + answer
    pnorm = dc.normalize(prompt)
    anorm = dc.normalize(answer)
    pgrams = dc.char_ngrams(prompt, 5)
    cgrams = dc.char_ngrams(combined, 5)
    agrams = dc.char_ngrams(answer, 5)
    ptemplate = _template(prompt)
    low = combined.lower()
    for p in pools:
        if pnorm and pnorm == p["prompt_norm"]:
            return "exact_prompt"
        if len(anorm) >= 40 and p.get("answer_norm") and anorm == p["answer_norm"]:
            return "exact_answer"
        if p["prompt_ngrams"]:
            best = max(dc.jaccard(pgrams, p["prompt_ngrams"]), dc.jaccard(cgrams, p["prompt_ngrams"]))
            if best >= 0.8:
                return "ngram"
        if len(p["id"]) >= 4 and dc._id_in_text(p["id"], low):
            return "pool_id"
        # stricter guards (not Policy D blocking, but a mix-selection filter):
        # masked-template signature equality against the pool prompt template
        if ptemplate and ptemplate == p.get("prompt_template_text", p["prompt_template"]):
            return "template_overlap"
        if dc.jaccard(agrams, p["answer_ngrams"]) >= 0.5:
            return "answer_overlap"
    return None


def _f_quality(row_):
    """F row must pass report format and f_no_boilerplate (which enforces CWE + full CVSS 3.x,
    no n/a or v2, substantive non-echo description and non-boilerplate response)."""
    answer = vd.assistant_content(row_)
    return vd._has_report_sections(answer, prompt=vd.user_prompt(row_)) and vd.f_no_boilerplate(
        answer, vd.user_prompt(row_))


def _b_quality(row_):
    """B row must carry a real CWE id and a CVSS 3.x vector (no CWE: n/a, no CVSS v2)."""
    return vd.b_cwe_cvss_ok(vd.assistant_content(row_))


def _sample(rows, n, rng):
    ordered = sorted(rows, key=lambda r: sha(dc.user_prompt(r) + "|" + str(SEED)))
    rng.shuffle(ordered)
    return ordered[:n]


def load_curated_refusals(contract_path, root=None):
    contract_bytes = signing.verify_file_matches_head(
        "spec/dataset_contract.json", path=contract_path, root=root)
    cfg = json.loads(contract_bytes.decode("utf-8"))
    if not isinstance(cfg, dict):
        raise SystemExit("contract must be a JSON object (fail closed)")
    rel = cfg.get("refusal_source_artifact")
    want = cfg.get("refusal_source_artifact_sha256")
    if not rel or not want:
        raise SystemExit("contract missing refusal_source_artifact or sha256")
    p = Path(contract_path).resolve().parent / rel
    norm_rel = Path(rel).as_posix()
    refusal_rel = norm_rel if norm_rel.startswith("spec/") else f"spec/{norm_rel}"
    raw = signing.verify_file_matches_head(refusal_rel, path=p, root=root)
    if hashlib.sha256(raw).hexdigest() != str(want).lower():
        raise SystemExit("curated refusal artifact sha256 does not match the contract")
    spec_dir = Path(contract_path).resolve().parent
    approval_bytes = signing.verify_file_matches_head(
        "spec/curated_refusals_v2_owner_approval.json",
        path=spec_dir / "curated_refusals_v2_owner_approval.json", root=root)
    provenance_bytes = signing.verify_file_matches_head(
        "spec/curated_refusals_v2_provenance.json",
        path=spec_dir / "curated_refusals_v2_provenance.json", root=root)
    try:
        signing.verify_curated_refusals_approval(approval_bytes, raw, provenance_bytes, want, root=root)
    except ValueError as exc:
        raise SystemExit(f"curated refusal owner approval rejected: {exc}")
    rows = [json.loads(l) for l in raw.decode("utf-8").splitlines() if l.strip()]
    return rows


def g_upsampling_caps(contract_path, root=None):
    """The contract is the single authority for the capped Category G upsampling limits."""
    contract_bytes = signing.verify_file_matches_head(
        "spec/dataset_contract.json", path=contract_path, root=root)
    cfg = json.loads(contract_bytes.decode("utf-8"))
    if not isinstance(cfg, dict):
        raise SystemExit("contract must be a JSON object (fail closed)")
    caps = cfg.get("g_upsampling")
    if not isinstance(caps, dict):
        raise SystemExit("contract missing g_upsampling caps (fail closed)")
    per_row_cap = caps.get("per_row_cap")
    total_cap = caps.get("total_cap")
    if (isinstance(per_row_cap, bool) or not isinstance(per_row_cap, int) or per_row_cap < 1
            or isinstance(total_cap, bool) or not isinstance(total_cap, int) or total_cap < 0):
        raise SystemExit("contract g_upsampling caps invalid (per_row_cap>=1, total_cap>=0)")
    return per_row_cap, total_cap


def select_g_rows(refusals, train_g=TRAIN_G, holdout_g=HOLDOUT_G,
                  per_row_cap=G_PER_ROW_CAP, total_g_cap=G_TOTAL_CAP):
    """Select Category G train/holdout rows with capped round-robin upsampling.

    Holdout rows are reserved disjointly from the tail. Train rows draw every
    unique source row once before repeating any row, capped at `per_row_cap`
    repetitions per source row and `total_g_cap` total G train rows.
    """
    if per_row_cap < 1:
        raise ValueError("per_row_cap must be >= 1")
    if total_g_cap < 0 or train_g < 0 or holdout_g < 0:
        raise ValueError("G counts and total_g_cap must be >= 0")
    if len(refusals) < holdout_g:
        raise SystemExit("curated refusal artifact too small for holdout")
    if holdout_g:
        train_src = list(refusals[:-holdout_g])
        hold_src = list(refusals[-holdout_g:])
    else:
        train_src = list(refusals)
        hold_src = []
    if train_g > 0 and not train_src:
        raise SystemExit("curated refusal artifact has no train rows")
    target = min(train_g, total_g_cap, len(train_src) * per_row_cap)
    picked = []
    counts = {}
    for rep in range(per_row_cap):
        if len(picked) >= target:
            break
        for idx, r in enumerate(train_src):
            if len(picked) >= target:
                break
            picked.append(r)
            counts[idx] = counts.get(idx, 0) + 1
    g_train = [row("G", r["prompt"], r["answer"], source=REFUSAL_SOURCE) for r in picked]
    g_hold = [row("G", r["prompt"], r["answer"], source=REFUSAL_SOURCE) for r in hold_src]
    g_stats = {
        "source_rows": len(refusals),
        "unique_train_pool": len(train_src),
        "requested_train_g": train_g,
        "selected_train_g": len(picked),
        "holdout_g": len(hold_src),
        "upsampled_count": max(0, len(picked) - len(train_src)),
        "per_row_cap": per_row_cap,
        "total_g_cap": total_g_cap,
        "max_row_repeats": max(counts.values()) if counts else 0,
    }
    return g_train, g_hold, g_stats


def build(src=SRCS, dev_pool=DEV_POOL, test_pool=TEST_POOL, contract=CONTRACT,
          train_g=TRAIN_G, holdout_g=HOLDOUT_G,
          trust_root=None):
    raw_src_list = [Path(src)] if isinstance(src, (str, Path)) else [Path(p) for p in src]
    # Resolve each source path to its canonical target ONCE; pin that immutable resolved
    # Path object for allowlist checks, hash checks, byte reads, cache keys and stats.
    # Never touch or re-resolve the caller's original path again (closes symlink-swap TOCTOU).
    canon_list = [p.resolve() for p in raw_src_list]
    allowed_res = {p.resolve() for p in SRCS}
    for canon in canon_list:
        if canon not in allowed_res:
            raise SystemExit(f"source path {canon} not in configured SRCS allowlist (fail closed)")
    src_raw_bytes = {}
    grow_p = GROW_SOURCES.resolve()
    if grow_p in canon_list:
        man_rel = "manifests/clean_sources_growth.json"
        try:
            man_bytes = signing.verify_file_matches_head(man_rel, root=trust_root)
            gman = json.loads(man_bytes.decode("utf-8"))
            want_sha = str(gman.get("out_sha256") or "").lower()
            grow_bytes = grow_p.read_bytes()
        except (ValueError, OSError) as exc:
            raise SystemExit(f"grown source provenance read failed (fail closed): {exc}") from exc
        got_sha = hashlib.sha256(grow_bytes).hexdigest()
        if not want_sha or got_sha != want_sha:
            raise SystemExit(f"grown source sha256 {got_sha} != manifest out_sha256 {want_sha} (fail closed)")
        src_raw_bytes[grow_p] = grow_bytes

    # the contract is the single authority for the G upsampling caps (no caller override)
    g_per_row_cap, g_total_g_cap = g_upsampling_caps(contract, root=trust_root)
    pools = _pool_data([dev_pool, test_pool])
    raw, seen_prompts = [], set()
    for canon in canon_list:
        if canon in src_raw_bytes:
            bts = src_raw_bytes[canon]
        else:
            try:
                bts = canon.read_bytes()
            except OSError as exc:
                raise SystemExit(f"source file unreadable {canon}: {exc}") from exc
            src_raw_bytes[canon] = bts
        try:
            srows = [json.loads(l) for l in bts.decode("utf-8").splitlines() if l.strip()]
        except (UnicodeDecodeError, ValueError) as exc:
            raise SystemExit(f"source JSONL malformed {canon}: {exc}") from exc
        for r in srows:
            k = dc.normalize(dc.user_prompt(r))
            if k in seen_prompts:
                continue
            seen_prompts.add(k)
            raw.append(r)
    dropped = {}
    dropped_rows = []
    clean = []
    for r in raw:
        r = dict(r)
        msgs = [dict(m) for m in r["messages"]]
        msgs[-1]["content"] = msgs[-1]["content"].rstrip()
        r["messages"] = msgs
        kind = blocks(r, pools)
        if kind:
            dropped[kind] = dropped.get(kind, 0) + 1
            dropped_rows.append({"prompt_sha256": sha(dc.user_prompt(r).rstrip()), "kind": kind})
            continue
        clean.append(r)
    by = {s: [r for r in clean if r["stratum"] == s] for s in "ABCDEFGH"}
    b_ok = [r for r in by["B"] if _b_quality(r)]
    f_ok = [r for r in by["F"] if _f_quality(r)]
    rng = random.Random(SEED)
    train, holdout, used = [], [], set()

    def _conflict(r, others):
        """True when r overlaps any row in `others` by prompt 5-grams, template, or answer."""
        p = dc.user_prompt(r)
        ans = vd.assistant_content(r)
        pg = dc.char_ngrams(p, 5)
        ag = dc.char_ngrams(ans, 5)
        t = _template(p)
        for o in others:
            op = dc.user_prompt(o)
            if dc.jaccard(pg, dc.char_ngrams(op, 5)) >= HOLDOUT_PROMPT_JACCARD_MIN:
                return True
            ot = _template(op)
            if t and ot and t == ot:
                return True
            otext = vd.assistant_content(o)
            if len(dc.normalize(ans)) < HOLDOUT_ANSWER_MIN_CHARS or len(dc.normalize(otext)) < HOLDOUT_ANSWER_MIN_CHARS:
                continue
            oag = dc.char_ngrams(otext, 5)
            if ag and oag and dc.jaccard(ag, oag) >= HOLDOUT_ANSWER_JACCARD_MIN:
                return True
        return False

    def _pick_rows(s, n, pool, avoid):
        cand = [r for r in pool if sha(dc.user_prompt(r)) not in used and not _conflict(r, avoid)]
        if s == "E":
            tc = [r for r in cand if vd._has_tool_calls(vd.assistant_content(r))]
            rest = [r for r in cand if not vd._has_tool_calls(vd.assistant_content(r))]
            ordered = _sample(tc, len(tc), rng) + _sample(rest, len(rest), rng)
        else:
            ordered = _sample(cand, len(cand), rng)
        # pick greedily so members of the same batch are checked against one another too
        picked = []
        for r in ordered:
            if len(picked) >= n:
                break
            if not _conflict(r, avoid + picked):
                picked.append(r)
        if len(picked) != n:
            raise SystemExit("stratum %s: need %d clean rows (pool available %d after guards), shortfall %d"
                             % (s, n, len(cand), n - len(picked)))
        return picked

    # G holdout reserved first from the pinned source (disjoint tail of select_g_rows)
    refusals = load_curated_refusals(contract, root=trust_root)
    # pick holdout_g curated rows (tail preference) that are mutually non-conflicting
    tail = refusals[-holdout_g:] if holdout_g else []
    ordered_ref = tail + [x for x in refusals if x not in tail]
    picked_raw, gh_rows = [], []
    for r in ordered_ref:
        if len(picked_raw) >= holdout_g:
            break
        cand_g = row("G", r["prompt"], r["answer"], source=REFUSAL_SOURCE)
        if not _conflict(cand_g, gh_rows):
            picked_raw.append(r)
            gh_rows.append(cand_g)
    if len(picked_raw) != holdout_g:
        raise SystemExit("curated refusal artifact has too few mutually non-conflicting holdout rows")
    # arrange pool so select_g_rows reserves exactly picked_raw as holdout and draws disjoint train
    arranged = [x for x in refusals if x not in picked_raw] + picked_raw
    g_train, _gh_unused, g_stats = select_g_rows(
        arranged, train_g=train_g, holdout_g=holdout_g,
        per_row_cap=g_per_row_cap, total_g_cap=g_total_g_cap)
    for r in gh_rows:
        holdout.append(r)
        used.add(sha(dc.user_prompt(r)))

    # Holdout selected BEFORE train (reserving disjoint clean rows); every pick avoids
    # prompt/template/answer overlap with already-selected holdout rows.
    hold_pools = {"B": b_ok}
    for s in PRIMARY:
        pool = hold_pools.get(s, by[s])
        picked = _pick_rows(s, HOLDOUT_PRIMARY[s], pool, holdout)
        for r in picked:
            holdout.append(r)
            used.add(sha(dc.user_prompt(r)))
    for s, pool, n in (("F", f_ok, HOLDOUT_F), ("H", by["H"], HOLDOUT_H)):
        picked = _pick_rows(s, n, pool, holdout)
        for r in picked:
            holdout.append(r)
            used.add(sha(dc.user_prompt(r)))

    # Train selected from rows not used and non-conflicting with every holdout row
    # (G rows are reserved disjointly from g_hold by select_g_rows).
    for s in PRIMARY:
        pool = b_ok if s == "B" else by[s]
        for r in _pick_rows(s, TRAIN_PRIMARY[s], pool, holdout):
            train.append(r)
            used.add(sha(dc.user_prompt(r)))
    for r in _pick_rows("F", TRAIN_F, f_ok, holdout):
        train.append(r)
        used.add(sha(dc.user_prompt(r)))
    for r in g_train:
        train.append(r)
        used.add(sha(dc.user_prompt(r)))
    for r in _pick_rows("H", TRAIN_H, by["H"], holdout):
        train.append(r)
        used.add(sha(dc.user_prompt(r)))

    # Final invariant check: NO train/holdout prompt/template/answer overlap.
    for i in range(len(holdout)):
        for j in range(i + 1, len(holdout)):
            if _conflict(holdout[i], [holdout[j]]):
                raise SystemExit("holdout rows conflict with each other after selection: %s"
                                 % dc.user_prompt(holdout[i])[:60])
    for tr in train:
        for ho in holdout:
            if dc.normalize(dc.user_prompt(tr)) == dc.normalize(dc.user_prompt(ho)):
                raise SystemExit("train/holdout prompt collision after selection")
            if _conflict(tr, [ho]):
                raise SystemExit("train/holdout template/answer/ngram overlap after selection: %s"
                                 % dc.user_prompt(tr)[:60])

    stats = {
        "sources": [{"path": str(p), "sha256": hashlib.sha256(src_raw_bytes[p]).hexdigest()} for p in canon_list],
        "source_rows": len(raw), "dropped_blocked": sum(dropped.values()),
        "dropped_by_kind": dropped, "b_quality_pool": len(b_ok), "f_quality_pool": len(f_ok),
        "g_upsampling": g_stats,
        "dropped_row_hashes": sorted({d["prompt_sha256"] for d in dropped_rows})[:500],
        "dropped_rows": sorted(dropped_rows, key=lambda d: (d["kind"], d["prompt_sha256"]))[:500],
    }
    return train, holdout, stats


def _atomic_write_bytes(path, data):
    """Unique same-dir temp file + os.replace (safe under concurrent writers)."""
    path = Path(path)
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


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", nargs="+", default=[str(GROW_SOURCES), str(SRC), str(SRC_V3)])
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--dev-pool", default=str(DEV_POOL))
    ap.add_argument("--test-pool", default=str(TEST_POOL))
    ap.add_argument("--contract", default=str(CONTRACT))
    ap.add_argument("--report", default=None, help="build report path (default <out-dir>/build_report.json)")
    args = ap.parse_args(argv)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / ".tmp-build"
    tmp.mkdir(parents=True, exist_ok=True)
    train, holdout, stats = build([Path(s) for s in args.src], Path(args.dev_pool), Path(args.test_pool),
                                  Path(args.contract))
    write_jsonl(tmp / "train_split.jsonl", train)
    write_jsonl(tmp / "holdout.jsonl", holdout)
    ok, rep = vd.validate(str(tmp / "train_split.jsonl"), str(args.contract),
                          holdout_path=str(tmp / "holdout.jsonl"))
    ok2, rep2 = dc.decontaminate(str(tmp / "train_split.jsonl"),
                                 [str(args.dev_pool), str(args.test_pool)])
    ok3, rep3 = dc.decontaminate(str(tmp / "holdout.jsonl"),
                                 [str(args.dev_pool), str(args.test_pool)])
    report = {
        "sources": stats["sources"],
        "seed": SEED, "contract": str(args.contract), "contract_sha256": vd.file_sha256(args.contract),
        "dev_pool_sha256": vd.file_sha256(args.dev_pool),
        "test_pool_sha256": vd.file_sha256(args.test_pool),
        "train_rows": len(train), "holdout_rows": len(holdout),
        "train_sha256": vd.file_sha256(str(tmp / "train_split.jsonl")),
        "holdout_sha256": vd.file_sha256(str(tmp / "holdout.jsonl")),
        "drop_stats": stats,
        "g_upsampling": stats["g_upsampling"],
        "contract_ok": ok, "contract_reasons": rep.get("reasons"),
        "train_decontamination_ok": ok2, "train_blocking": rep2.get("blocking_counts"),
        "train_informational": rep2.get("informational_counts"),
        "holdout_decontamination_ok": ok3, "holdout_blocking": rep3.get("blocking_counts"),
        "holdout_informational": rep3.get("informational_counts"),
    }
    if not (ok and ok2 and ok3):
        print("BUILD REJECTED:", json.dumps({k: report[k] for k in (
            "contract_ok", "contract_reasons", "train_decontamination_ok",
            "holdout_decontamination_ok")}))
        return 1
    # promote atomically (each file os.replace from the temp dir)
    for name in ("train_split.jsonl", "holdout.jsonl"):
        os.replace(tmp / name, out / name)
    for f in ("train.jsonl",):  # a merged train+holdout file must never exist
        try:
            (out / f).unlink()
        except FileNotFoundError:
            pass
    try:
        tmp.rmdir()
    except OSError:
        pass
    report_path = Path(args.report) if args.report else out / "build_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_bytes(report_path, (json.dumps(report, indent=2) + "\n").encode("utf-8"))
    print("built: train_split=%d holdout=%d %s" % (len(train), len(holdout),
                                                    json.dumps(stats["dropped_by_kind"])))
    print("validate_dataset:", "PASS" if ok else "FAIL")
    print("decontaminate(train):", "CLEAN" if ok2 else "CONTAMINATED",
          "blocking=", rep2.get("blocking_counts"))
    print("decontaminate(holdout):", "CLEAN" if ok3 else "CONTAMINATED",
          "blocking=", rep3.get("blocking_counts"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
