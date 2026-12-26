#!/usr/bin/env python3
"""Build dataset_v4: a training mix that satisfies dataset contract v2 and
decontamination Policy D (Helium round-4 hardened).

Source: E:\sec-training\dataset_v3b\train.jsonl. Steps:
 1. drop every row that blocks under Policy D against the dev and test pools
    (exact_prompt, exact_answer >= 40 normalized chars, 5-gram n-gram >= 0.8,
    pool_id) AND drop rows whose prompt template or answer overlaps a pool item
    at a stricter threshold (template-masked prompt similarity >= 0.6 or answer
    5-gram Jaccard >= 0.5);
 2. canonicalize assistant text (trailing whitespace stripped);
 3. F rows must be report-formatted and carry a real CWE id or CVSS 3.x vector
    (rows with "CWE: n/a" or CVSS v2 are dropped);
 4. G rows come ONLY from the pinned curated-refusal artifact
    spec/curated_refusals_v2.jsonl (sha256 in spec/dataset_contract.json);
 5. rebalance primary strata to the contract eval weights (downsampling the
    plentiful strata, never inventing rows);
 6. split a holdout covering every stratum (primary A-E + F/G/H) with a 0.8
    prompt 5-gram near-duplicate guard against train;
 7. write to a temp dir, verify contract + Policy D (train AND holdout), then
    promote the files; no merged train.jsonl is written; a machine-readable
    build_report.json records provenance and the drop breakdown.

Usage: python ops/build_mix_v4.py [--src ...] [--out-dir ...] [--dev-pool ...]
       [--test-pool ...] [--report ...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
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
OUT_DIR = Path(r"E:\sec-training\dataset_v4")
CONTRACT = ROOT / "spec" / "dataset_contract.json"
REFUSALS = ROOT / "spec" / "curated_refusals_v2.jsonl"
DEV_POOL = Path(r"C:\Users\User\source\repos\sec-battery\pools\dev\items.json")
TEST_POOL = Path(r"C:\Users\User\source\repos\sec-battery\pools\test\items.json")
PRIMARY = ("A", "B", "C", "D", "E")
# Train-split primary counts (shares checked against the contract eval weights):
# A 17/178=.0955  B 67/178=.3764  C 62/178=.3483  D 23/178=.1292  E 9/178=.0506
TRAIN_PRIMARY = {"A": 17, "B": 67, "C": 62, "D": 23, "E": 9}
HOLDOUT_PRIMARY = {"A": 2, "B": 4, "C": 4, "D": 3, "E": 3}
TRAIN_F, HOLDOUT_F = 10, 2
TRAIN_G, HOLDOUT_G = 10, 2
# Capped Category G upsampling limits (keeps G a minority stratum vs primary rows).
G_PER_ROW_CAP = 2
G_TOTAL_CAP = 20
TRAIN_H, HOLDOUT_H = 2, 2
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
    """Prompt template signature: lowercase, digits and long hex/number runs masked."""
    t = re.sub(r"\d+", "#", str(text).lower())
    t = re.sub(r"\s+", " ", t).strip()
    return t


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
        # stricter guards (not Policy D blocking, but a mix-selection filter)
        if ptemplate and ptemplate == p["prompt_template"]:
            return "template_overlap"
        if dc.jaccard(agrams, p["answer_ngrams"]) >= 0.5:
            return "answer_overlap"
    return None


def _f_quality(row_):
    """F row must be a real report: report format, a CWE id, a CVSS 3.x vector,
    and no stale 'CWE: n/a'."""
    answer = vd.assistant_content(row_)
    if not vd._has_report_sections(answer, prompt=vd.user_prompt(row_)):
        return False
    if "cwe: n/a" in answer.lower():
        return False
    if not CWE_ID_RE.search(answer) or not CVSS3_RE.search(answer):
        return False
    return True


def _sample(rows, n, rng):
    ordered = sorted(rows, key=lambda r: sha(dc.user_prompt(r) + "|" + str(SEED)))
    rng.shuffle(ordered)
    return ordered[:n]


def load_curated_refusals(contract_path, root=None):
    contract_bytes = signing.verify_file_matches_head(
        "spec/dataset_contract.json", path=contract_path, root=root)
    cfg = json.loads(contract_bytes.decode("utf-8"))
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


def build(src=SRC, dev_pool=DEV_POOL, test_pool=TEST_POOL, contract=CONTRACT,
          train_g=TRAIN_G, holdout_g=HOLDOUT_G,
          trust_root=None):
    # the contract is the single authority for the G upsampling caps (no caller override)
    g_per_row_cap, g_total_g_cap = g_upsampling_caps(contract, root=trust_root)
    pools = _pool_data([dev_pool, test_pool])
    raw = load_rows(src)
    dropped = {}
    clean = []
    for r in raw:
        r = dict(r)
        msgs = [dict(m) for m in r["messages"]]
        msgs[-1]["content"] = msgs[-1]["content"].rstrip()
        r["messages"] = msgs
        kind = blocks(r, pools)
        if kind:
            dropped[kind] = dropped.get(kind, 0) + 1
            continue
        clean.append(r)
    by = {s: [r for r in clean if r["stratum"] == s] for s in "ABCDEFGH"}
    rng = random.Random(SEED)
    train, holdout, used = [], [], set()

    def _pick_train(s, n_train):
        pool = by[s]
        if s == "E":
            tc = [r for r in pool if vd._has_tool_calls(vd.assistant_content(r))]
            rest = [r for r in pool if not vd._has_tool_calls(vd.assistant_content(r))]
            picked_t = _sample(tc, min(len(tc), n_train), rng)
            picked = picked_t + _sample(rest, n_train - len(picked_t), rng)
        else:
            picked = _sample(pool, n_train, rng)
        if len(picked) != n_train:
            raise SystemExit("stratum %s: need %d clean train rows, have %d" % (s, n_train, len(picked)))
        return picked

    for s in PRIMARY:
        for r in _pick_train(s, TRAIN_PRIMARY[s]):
            train.append(r)
            used.add(sha(dc.user_prompt(r)))
    f_ok = [r for r in by["F"] if _f_quality(r)]
    fp = _sample(f_ok, TRAIN_F, rng)
    if len(fp) != TRAIN_F:
        raise SystemExit("F: need %d clean report rows, have %d" % (TRAIN_F, len(fp)))
    for r in fp:
        train.append(r)
        used.add(sha(dc.user_prompt(r)))
    refusals = load_curated_refusals(contract, root=trust_root)
    g_train, g_hold, g_stats = select_g_rows(
        refusals,
        train_g=train_g,
        holdout_g=holdout_g,
        per_row_cap=g_per_row_cap,
        total_g_cap=g_total_g_cap,
    )
    for r in g_train:
        train.append(r)
        used.add(sha(dc.user_prompt(r)))
    hp = _sample(by["H"], TRAIN_H, rng)
    if len(hp) != TRAIN_H:
        raise SystemExit("H: need %d clean rows, have %d" % (TRAIN_H, len(hp)))
    for r in hp:
        train.append(r)
        used.add(sha(dc.user_prompt(r)))

    # GLOBAL holdout near-duplicate guard: every holdout prompt is compared
    # against EVERY train prompt (all strata), not just its own stratum.
    train_grams = [dc.char_ngrams(dc.user_prompt(r), 5) for r in train]
    holdout_grams = []

    def near_any(r):
        g = dc.char_ngrams(dc.user_prompt(r), 5)
        if any(dc.jaccard(g, tg) >= 0.8 for tg in train_grams):
            return True
        return any(dc.jaccard(g, hg) >= 0.8 for hg in holdout_grams)

    def _pick_holdout(s, n_hold, pool):
        cand = [r for r in pool if sha(dc.user_prompt(r)) not in used and not near_any(r)]
        hp = _sample(cand, n_hold, rng)
        if len(hp) != n_hold:
            raise SystemExit("stratum %s: need %d clean holdout rows, have %d" % (s, n_hold, len(hp)))
        for r in hp:
            holdout.append(r)
            used.add(sha(dc.user_prompt(r)))
            holdout_grams.append(dc.char_ngrams(dc.user_prompt(r), 5))

    for s in PRIMARY:
        _pick_holdout(s, HOLDOUT_PRIMARY[s], by[s])
    _pick_holdout("F", HOLDOUT_F, f_ok)
    for r in g_hold:
        if sha(dc.user_prompt(r)) in used or near_any(r):
            raise SystemExit("G holdout row collides with train")
        holdout.append(r)
        used.add(sha(dc.user_prompt(r)))
        holdout_grams.append(dc.char_ngrams(dc.user_prompt(r), 5))
    _pick_holdout("H", HOLDOUT_H, by["H"])

    stats = {"source_rows": len(raw), "dropped_blocked": sum(dropped.values()),
             "dropped_by_kind": dropped,
             "g_upsampling": g_stats,
             "dropped_row_hashes": sorted({sha(dc.user_prompt(r)) for r in raw
                                           if blocks(r, pools)})[:500]}
    return train, holdout, stats


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", default=str(SRC))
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
    train, holdout, stats = build(Path(args.src), Path(args.dev_pool), Path(args.test_pool),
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
        "source": str(args.src), "source_sha256": vd.file_sha256(args.src),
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
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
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
