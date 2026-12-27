"""Frozen dev_160 pool builder with decontamination and Option B firewall checks.

Disjoint partition policy: when sec-battery's 624-item pool is the sole source, the
pool is partitioned deterministically into dev_160 (20 per stratum A-H = 160) and a
disjoint test_464 (464) partition used as the final promotion test pool. An item is
never used in both. Decontamination compares dev_160 against the configured train
prompt sources and against the disjoint test_464 partition (the other dev_160 items
and dev_160 itself are excluded from that reference set by partition disjointness).

Item schema (tolerant): id from item["id"] or item["item_id"]; prompt from
item["prompt"] or the user message in item["messages"]; stratum from item["stratum"].

Self-test (runs without external source files, uses synthetic fixtures only):
    python -m ops.dev160_pool --selftest
"""

import ast
import hashlib
import json
import math
import os
import random
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class PoolError(ValueError):
    pass


def load_config(path=None):
    cfg_path = Path(path) if path else ROOT / "config" / "dev160.json"
    return json.loads(cfg_path.read_text(encoding="utf-8"))


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json(obj):
    return json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=False)


def normalize_prompt(text):
    return " ".join(unicodedata.normalize("NFC", str(text or "")).lower().split())


def prompt_sha256(text):
    return hashlib.sha256(normalize_prompt(text).encode("utf-8")).hexdigest()


def tokens(text):
    """Lexical tokens: ASCII words stay whole words; non-ASCII runs emit single characters (idempotent under join)."""
    t = unicodedata.normalize("NFC", str(text or "")).lower()
    out = []
    for m in re.finditer(r"([a-z0-9]+)|([^\W_]+)", t, flags=re.UNICODE):
        if m.group(1) is not None:
            out.append(m.group(1))
        else:
            out.extend(list(m.group(2)))
    return out

def _char_ngrams(text, k=4):
    s = normalize_prompt(text)
    if not s:
        return []
    if len(s) < k:
        return [s]
    return [s[i:i + k] for i in range(len(s) - k + 1)]










def token_shingles(text, n):
    toks = tokens(text)
    grams = set()
    if toks:
        if len(toks) <= n:
            grams.update((t,) for t in toks)
            grams.update((toks[i], toks[i + 1]) for i in range(len(toks) - 1))
        else:
            grams.update(tuple(toks[i:i + n]) for i in range(len(toks) - n + 1))
    # Character 4-gram features in disjoint namespace: script-agnostic, immune to token-length cliffs
    grams.update(("~c4~", g) for g in _char_ngrams(text, 4))
    return grams










def jaccard(a, b):
    if not a and not b:
        return 0.0
    return len(a & b) / float(len(a | b))


def skeleton(text):
    s = unicodedata.normalize("NFC", str(text or ""))
    s = re.sub(r"\"[^\"]*\"|'[^']*'", " ", s)
    s = re.sub(r"\b0x[0-9a-fA-F]+\b", " ", s)
    s = re.sub(r"\b[A-Za-z]+_[A-Za-z0-9_]+\b", " ", s)
    s = re.sub(r"\b[a-z]+[A-Z][A-Za-z0-9]*\b", " ", s)
    s = re.sub(r"\b\d+(?:\.\d+)?\b", " ", s)
    s = re.sub(r"[\W\d_]+", " ", s.lower(), flags=re.UNICODE)
    return " ".join(s.split())


def skeleton_sha256(text):
    return hashlib.sha256(skeleton(text).encode("utf-8")).hexdigest()


def _scalar_id_str(v):
    if isinstance(v, (dict, list, set, tuple, bytes, bytearray)):
        raise PoolError(f"container-valued identifier refused (must be scalar string/number), got {type(v).__name__}")
    return str(v)


def item_id(item):
    if not isinstance(item, dict):
        return ""
    for k in ("id", "item_id"):
        if k in item and item[k] is not None:
            s = _scalar_id_str(item[k])
            if s != "":
                return s
    return ""




def item_prompt(item):
    if not isinstance(item, dict):
        raise PoolError(f"item must be a mapping, got {type(item).__name__}")
    if "prompt" in item and item["prompt"] is not None and not isinstance(item["prompt"], str):
        raise PoolError(f"item prompt must be a string (refusing raw-type laundering of {type(item['prompt']).__name__})")
    if item.get("prompt"):
        return item["prompt"]
    for msg in item.get("messages") or []:
        if isinstance(msg, dict) and msg.get("role") == "user":
            content = msg.get("content")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                parts = [p.get("text", "") for p in content if isinstance(p, dict) and isinstance(p.get("text"), str)]
                return " ".join(parts)
    return ""




def _parse_items_text(raw, path_str):
    p = Path(path_str)
    items = None
    try:
        data = json.loads(raw)
        if isinstance(data, list):
            items = data
        elif isinstance(data, dict):
            for key in ("items", "pool", "data"):
                if isinstance(data.get(key), list):
                    items = data[key]
                    break
    except json.JSONDecodeError:
        items = None
    if items is None:
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = None
        if parsed is not None and not isinstance(parsed, dict):
            raise PoolError(f"unsupported JSON top-level value in source (expected list/object of items): {p}")
        if isinstance(parsed, dict) and raw.lstrip().startswith("{"):
            try:
                lines_objs = [json.loads(line) for line in raw.splitlines() if line.strip()]
                is_jsonl = len(lines_objs) >= 1 and all(isinstance(o, dict) and ("prompt" in o or "messages" in o) for o in lines_objs)
            except Exception:
                is_jsonl = False
            if not is_jsonl:
                raise PoolError(f"unsupported JSON object schema without items/pool/data list (fail closed): {p}")
        try:
            items = [json.loads(line) for line in raw.splitlines() if line.strip()]
        except json.JSONDecodeError as _je:
            raise PoolError(f"malformed JSON/JSONL source failed closed in {p}: {_je.msg}") from _je
    out = []
    for i, it in enumerate(items):
        if not isinstance(it, dict):
            raise PoolError(f"non-dict row at index {i} in {p} (fail closed: refusing silent partial reference truncation)")
        row = {"id": item_id(it) or f"__anon__:{p.resolve()}#row-{i}", "prompt": item_prompt(it),
               "stratum": str(it.get("stratum") or "")}
        if it.get("template_id") is not None:
            row["template_id"] = _scalar_id_str(it["template_id"])
        out.append(row)
    return out


def load_items(path):
    p = Path(path)
    if not p.is_file():
        raise PoolError(f"source path missing (fail closed): {p}")
    return _parse_items_text(p.read_text(encoding="utf-8-sig"), str(p))




def _resolve_cfg_path(v):
    """Resolve a configured external path relative to repository ROOT (supports env expansion and absolute overrides)."""
    if v is None:
        return None
    expanded = os.path.expandvars(str(v))
    p = Path(expanded)
    return str(p if p.is_absolute() else (ROOT / p).resolve())


def load_source_file(path):
    p = Path(path)
    if not p.is_file():
        raise PoolError(f"source battery missing (fail closed): {p}")
    # Single read of raw bytes: parse AND hash the exact same byte buffer (no TOCTOU between parse and hash reads)
    raw_bytes = p.read_bytes()
    items = _parse_items_text(raw_bytes.decode("utf-8-sig"), str(p))
    return items, hashlib.sha256(raw_bytes).hexdigest()




def _finite_threshold(v):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return False
    try:
        fv = float(v)
        return math.isfinite(fv) and 0.0 <= fv <= 1.0
    except (OverflowError, ValueError, TypeError):
        return False


def check_decontamination(dev_items, ref_items, shingle_n, threshold):
    if not _finite_threshold(threshold):
        raise PoolError(f"shingle similarity threshold must be finite non-boolean numeric, got {threshold!r}")
    ref_by_id, ref_by_sha = {}, {}
    ref_shingles = []
    for ref in ref_items:
        ref_by_id.setdefault(ref["id"], []).append(ref)
        ref_by_sha.setdefault(prompt_sha256(ref["prompt"]), []).append(ref)
        ref_shingles.append((ref, token_shingles(ref["prompt"], shingle_n)))
    violations = {"by_id": [], "by_sha256": [], "by_jaccard": []}
    seen_ids, seen_sha = set(), set()
    for item in dev_items:
        if item["id"] in seen_ids or item["id"] in ref_by_id:
            violations["by_id"].append({"dev_id": item["id"], "kind": "item_id"})
        seen_ids.add(item["id"])
        psha = prompt_sha256(item["prompt"])
        if psha in seen_sha or psha in ref_by_sha:
            violations["by_sha256"].append({"dev_id": item["id"], "kind": "prompt_sha256"})
        seen_sha.add(psha)
        sh = token_shingles(item["prompt"], shingle_n)
        for ref, rsh in ref_shingles:
            j = jaccard(sh, rsh)
            if j >= threshold:
                violations["by_jaccard"].append(
                    {"dev_id": item["id"], "ref_id": ref["id"], "jaccard": round(j, 4)})
    ok = not (violations["by_id"] or violations["by_sha256"] or violations["by_jaccard"])
    return {"ok": ok, "threshold": threshold, "shingle_n": shingle_n, "violations": violations}


def extract_generator_templates(source_paths):
    """Extract long string literals from configured generator Python sources. Fail closed (PoolError) on missing/unparseable source."""
    templates = {}
    for path in source_paths:
        p = Path(path)
        if not p.is_file():
            raise PoolError(f"template firewall source file missing (fail closed): {p}")
        try:
            text = p.read_text(encoding="utf-8")
            tree = ast.parse(text)
        except SyntaxError as exc:
            raise PoolError(f"template firewall source unparseable Python (fail closed): {p}: {exc}") from exc
        except OSError as exc:
            raise PoolError(f"template firewall source unreadable (fail closed): {p}: {exc}") from exc
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                val = node.value
                if len(val) >= 40 and " " in val:
                    norm = normalize_prompt(val)
                    templates[norm] = p.name
    return templates




def check_template_firewall(dev_items, template_sources):
    template_sources = list(template_sources or [])
    templates = extract_generator_templates(template_sources)
    if template_sources and not templates:
        raise PoolError("template firewall configured sources yielded zero extractable template strings (fail closed)")
    violations = []
    for item in dev_items:
        np = normalize_prompt(item["prompt"])
        for tpl, origin in templates.items():
            if unicodedata.normalize("NFC", tpl) in np:
                violations.append({"dev_id": item["id"], "template_source": origin})
                break
    return {"ok": not violations, "n_templates": len(templates), "violations": violations}




def _tfidf_vectors(docs):
    toks = [tokens(d) + ['~c4~' + g for g in _char_ngrams(d, 4)] for d in docs]
    n_docs = len(docs)
    df = {}
    for t in toks:
        for term in set(t):
            df[term] = df.get(term, 0) + 1
    idf = {term: math.log((n_docs + 1.0) / (c + 1.0)) + 1.0 for term, c in df.items()}
    vecs = []
    for t in toks:
        if not t:
            vecs.append({})
            continue
        counts = {}
        for term in t:
            counts[term] = counts.get(term, 0) + 1
        vecs.append({term: (c / len(t)) * idf.get(term, 1.0) for term, c in counts.items()})
    return vecs




def _cos(a, b):
    if not a or not b:
        return 0.0
    dot = sum(v * b.get(k, 0.0) for k, v in a.items())
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


def strip_boilerplate(text, prefixes=None):
    """Strip configured shared boilerplate/tool-schema header prefixes before TF-IDF."""
    s = str(text or "").lstrip()
    active = True
    while active:
        active = False
        for p in (prefixes or []):
            p_clean = str(p or "").strip()
            if p_clean and s.lower().startswith(p_clean.lower()):
                s = s[len(p_clean):].lstrip()
                active = True
    return s


def detect_boilerplate_prefixes(texts, min_frac=0.8):
    """Detect a shared leading header block (before first blank line) across >= min_frac docs."""
    docs = [str(t or "").replace("\r\n", "\n") for t in texts if str(t or "").strip()]
    if len(docs) < 2:
        return []
    heads = []
    for d in docs:
        block = d.split("\n\n", 1)[0].strip()
        heads.append(block if len(block) >= 40 else "")
    shared = {}
    for h in heads:
        if h:
            shared[h] = shared.get(h, 0) + 1
    need = max(2, int(math.ceil(min_frac * len(docs))))
    return sorted([h for h, c in shared.items() if c >= need], key=len, reverse=True)


def _item_sequence(val, name):
    if val is None or isinstance(val, (str, bytes, bytearray, dict)):
        raise PoolError(f"{name} must be an iterable collection of rows (not a scalar string/bytes/mapping), got {type(val).__name__}")
    try:
        return list(val)
    except TypeError:
        raise PoolError(f"{name} is not iterable")


def max_tfidf_cosine(query_prompts, ref_prompts, boilerplate_prefixes=None):
    """TF-IDF cosine on full prompts by default (no auto-deletion of shared leading content).

    Only explicitly caller-supplied boilerplate_prefixes are stripped; automatic prefix detection
    is never applied to similarity inputs so substantive shared headers cannot launder near-duplicates.
    """
    q_list = _item_sequence(query_prompts, "query_prompts")
    r_list = _item_sequence(ref_prompts, "ref_prompts")
    prefixes = list(boilerplate_prefixes or [])
    q_clean = [strip_boilerplate(q, prefixes) for q in q_list]
    r_clean = [strip_boilerplate(r, prefixes) for r in r_list]
    vecs = _tfidf_vectors(q_clean + r_clean)
    qn = len(q_list)
    q_vecs, r_vecs = vecs[:qn], vecs[qn:]
    overall_max, per_query = 0.0, []
    for qv in q_vecs:
        best = max((_cos(qv, rv) for rv in r_vecs), default=0.0)
        per_query.append(round(best, 6))
        overall_max = max(overall_max, best)
    return round(overall_max, 6), per_query


def _normalize_ref(item, fallback_id):
    if isinstance(item, str):
        return {"id": fallback_id, "prompt": item}
    if not isinstance(item, dict):
        raise PoolError(f"reference row must be a mapping or prompt string, got {type(item).__name__}")
    return {"id": item_id(item) or fallback_id, "prompt": item_prompt(item),
            **({"template_id": _scalar_id_str(item["template_id"])} if item.get("template_id") is not None else {})}


def build_pool(config, source_path=None, train_sources=None, extra_ref_items=None,
               dev_source_path=None, dev_items=None, test_624_items=None, test_624_path=None,
               allow_split_from_624=False, train_template_ids=None, taskgen_template_ids=None):
    """Build frozen dev_160 under Option B.

    Honest separation is default: unless a separate dev source (dev_source_path/dev_items) is
    supplied, caller must explicitly pass allow_split_from_624=True to partition one combined
    battery into disjoint dev_160 and test_464. A separate dev source is NEVER drawn from the
    supplied 624/final-test pool; overlap with test_624 by ID or prompt SHA-256 is refused.
    """
    strata_cfg = dict(config.get("strata") or {})
    seed = int(config["seed"])
    rng = random.Random(seed)
    part_cfg = config.get("partition_counts") or {}
    for s, q_raw in strata_cfg.items():
        if isinstance(q_raw, bool) or not isinstance(q_raw, int) or q_raw < 0:
            raise PoolError(f"stratum {s} quota must be a non-boolean integer >= 0, got {q_raw!r}")
    for pk in ("dev_160", "test_464"):
        if pk in part_cfg and (isinstance(part_cfg[pk], bool) or not isinstance(part_cfg[pk], int)):
            raise PoolError(f"partition_counts.{pk} must be a non-boolean integer, got {part_cfg[pk]!r}")
    expected_dev = int(part_cfg.get("dev_160", sum(int(v) for v in strata_cfg.values())))
    expected_test = part_cfg.get("test_464")

    train_prompts = []
    train_ref_rows = []
    train_all_ids = set()
    def _tid_coll(val, label):
        if val is None:
            return set()
        if isinstance(val, (str, bytes, bytearray, dict)):
            raise PoolError(f"{label} must be a collection of template IDs, not a scalar string/mapping")
        return {_scalar_id_str(x) for x in val}
    train_tids = _tid_coll(train_template_ids, "train_template_ids") | _tid_coll(taskgen_template_ids, "taskgen_template_ids")
    train_tids |= _tid_coll(config.get("forbidden_template_ids"), "forbidden_template_ids")
    eff_train_sources = ([str(s) for s in train_sources] if train_sources is not None
                         else [_resolve_cfg_path(s) for s in (config.get("train_prompt_sources") or [])])
    for src in eff_train_sources:
        p = Path(src)
        if not p.is_file():
            raise PoolError(f"train prompt source missing (fail closed): {p}")
        try:
            rows_s = load_items(p)
        except PoolError as e:
            raise PoolError(f"train source {p} failed to load: {e}") from e
        usable_s = [r["prompt"] for r in rows_s if r["prompt"] and tokens(r["prompt"])]
        if not usable_s:
            raise PoolError(f"configured train source yielded zero usable token-bearing prompts (fail closed, vacuous decontamination refused): {p}")
        for row in rows_s:
            if row.get("id"):
                train_all_ids.add(row["id"])
            if row["prompt"] and tokens(row["prompt"]):
                train_prompts.append(row["prompt"])
                train_ref_rows.append({"id": row["id"], "prompt": row["prompt"]})
            if row.get("template_id"):
                train_tids.add(row["template_id"])
    if not train_prompts:
        raise PoolError("no usable train prompt references loaded (empty train_sources or zero prompts) — train decontamination must not be vacuous")

    test_ref, test_src_sha = [], None
    if test_624_path:
        trows, test_src_sha = load_source_file(test_624_path)
        test_ref = [_normalize_ref(r, f"t-{i}") for i, r in enumerate(trows)]
    if test_624_items is not None:
        test_ref = [_normalize_ref(r, f"t-{i}") for i, r in enumerate(_item_sequence(test_624_items, "test_624_items"))]
        # Hash reflects ACTUAL rows checked, never a previously loaded path file whose rows were replaced
        test_src_sha = hashlib.sha256(canonical_json(test_ref).encode("utf-8")).hexdigest()

    separate_dev = dev_source_path is not None or dev_items is not None
    remainder_items = []
    if separate_dev:
        if dev_items is not None:
            dev_cand = []
            for i, r in enumerate(_item_sequence(dev_items, "dev_items")):
                if not isinstance(r, dict):
                    raise PoolError(f"dev_items row {i} must be a mapping, got {type(r).__name__}")
                row = {"id": item_id(r) or f"dev-{i}", "prompt": item_prompt(r),
                       "stratum": str(r.get("stratum") or "")}
                if r.get("template_id") is not None:
                    row["template_id"] = _scalar_id_str(r["template_id"])
                dev_cand.append(row)
            src_sha = hashlib.sha256(canonical_json(dev_cand).encode("utf-8")).hexdigest()
            src_total = len(dev_cand)
        else:
            raw_rows, src_sha = load_source_file(dev_source_path)
            dev_cand = []
            for r in raw_rows:
                row = {"id": r["id"], "prompt": r["prompt"], "stratum": r["stratum"]}
                if r.get("template_id"):
                    row["template_id"] = r["template_id"]
                dev_cand.append(row)
            src_total = len(dev_cand)
        if test_624_items is None and not test_624_path and source_path and str(source_path) != str(dev_source_path):
            trows, test_src_sha = load_source_file(source_path)
            test_ref = [_normalize_ref(r, f"t-{i}") for i, r in enumerate(trows)]
        if test_624_items is None and not test_624_path and not test_ref:
            # No explicit test_624 args -> ALWAYS resolve configured final_test_pool_path (never vacuous overlap check)
            cfg_ft = _resolve_cfg_path(config.get("final_test_pool_path"))
            if not cfg_ft or not Path(cfg_ft).is_file():
                raise PoolError(f"configured final_test_pool_path missing/unset for separate-dev build (fail closed): {cfg_ft}")
            trows_ft, test_src_sha = load_source_file(cfg_ft)
            if not trows_ft:
                raise PoolError(f"configured final_test_pool_path loaded zero items (fail closed): {cfg_ft}")
            test_ref = [_normalize_ref(r, f"t-{i}") for i, r in enumerate(trows_ft)]
        if separate_dev and not test_ref:
            raise PoolError("separate-dev build has an EMPTY held-out test reference (explicit empty test_624_items or zero-row test_624_path refused fail-closed)")
        partition_mode = "separate_dev_source_option_b"
        policy = ("dev items drawn ONLY from caller-supplied separate dev source pool; "
                  "disjoint from supplied test_624/final-test pool and train sources by ID, "
                  "prompt SHA-256, shingle Jaccard, skeleton and TF-IDF firewall")
    else:
        if allow_split_from_624 is not True:
            raise PoolError(
                "Option B honest separation: supply a separate dev source (dev_source_path/dev_items) "
                "distinct from test_624, or explicitly pass allow_split_from_624=True to partition a "
                "combined source into disjoint dev_160 and test_464 (never double-used)")
        source_path = source_path or _resolve_cfg_path(config.get("source_battery_path"))
        src_items, src_sha = load_source_file(source_path)
        dev_cand = src_items
        src_total = len(src_items)
        partition_mode = "explicit_split_from_combined_source"
        policy = ("explicit allow_split_from_624=True: source partitioned once into disjoint dev_160 "
                  "and held-out remainder (test_464); items never double-used")

    by_stratum = {}
    for item in dev_cand:
        by_stratum.setdefault(item["stratum"], []).append(item)
    if not separate_dev:
        unknown_strata = sorted(set(by_stratum) - set(strata_cfg))
        if unknown_strata:
            raise PoolError(f"combined source contains unconfigured strata {unknown_strata} (fail closed, partition conservation violated)")
    for s in sorted(by_stratum):
        by_stratum[s].sort(key=lambda it: it["id"])

    selected = []
    for s in sorted(strata_cfg):
        quota = strata_cfg[s]
        pool_s = list(by_stratum.get(s, []))
        rng.shuffle(pool_s)
        if len(pool_s) < quota:
            raise PoolError(f"stratum {s} has {len(pool_s)} items, need {quota}")
        selected.extend(pool_s[:quota])
        remainder_items.extend(pool_s[quota:])
    external_extra_refs = list(test_ref) if not separate_dev else []
    if not separate_dev:
        test_ref = [_normalize_ref(it, f"rem-{i}") for i, it in enumerate(remainder_items)]
    # Unified mandatory non-empty held-out reference check (BOTH separate_dev and combined split modes) and provenance bound to actual test_ref
    if not test_ref:
        raise PoolError("held-out test reference is empty after source partition (fail closed, vacuous overlap checks refused)")
    if any(not isinstance(t.get("prompt"), str) or not tokens(t["prompt"]) for t in test_ref):
        raise PoolError("held-out test reference contains prompt-less or whitespace-only rows (fail closed, vacuous overlap checks refused)")
    if not separate_dev and src_total != (len(selected) + len(test_ref)):
        raise PoolError(f"combined partition conservation failed: source_total={src_total} != selected={len(selected)} + remainder={len(test_ref)}")
    test_kind = ("combined_partition" if not separate_dev else ("in_memory_items" if test_624_items is not None else "file"))
    test_src_sha = hashlib.sha256(canonical_json(test_ref).encode("utf-8")).hexdigest()
    # Deduplicated union of partition remainder refs AND any caller-supplied external test_624 references (never discard external refs)
    bad_ext_prompts = [t.get("id") for t in external_extra_refs if not isinstance(t.get("prompt"), str) or not tokens(t["prompt"])]
    if bad_ext_prompts:
        raise PoolError(f"external test_624 reference rows must have non-empty token-bearing prompts, offending ids: {bad_ext_prompts[:5]}")
    check_ref_list = []
    _seen_ref_keys = set()
    for t in (test_ref + external_extra_refs):
        k_ref = (t["id"], prompt_sha256(t["prompt"]))
        if k_ref not in _seen_ref_keys:
            _seen_ref_keys.add(k_ref)
            check_ref_list.append(t)
    dev_ids = {it["id"] for it in selected}
    test_overlap_ids = sorted(dev_ids & {t["id"] for t in check_ref_list})
    if test_overlap_ids:
        raise PoolError(f"dev IDs overlap supplied final-test pool: {test_overlap_ids[:5]}")

    dev_sha_set = {prompt_sha256(it["prompt"]) for it in selected}
    test_sha_overlap = dev_sha_set & {prompt_sha256(t["prompt"]) for t in check_ref_list}
    if test_sha_overlap:
        raise PoolError(f"dev prompt SHA-256 overlaps supplied final-test pool ({len(test_sha_overlap)} hashes)")
    dev_tids = {it["template_id"] for it in selected if it.get("template_id")}
    tid_overlap = sorted(dev_tids & train_tids)
    if tid_overlap:
        raise PoolError(f"template_id firewall overlap with train/taskgen: {tid_overlap[:5]}")

    empty_ids = [it["id"] for it in selected if not tokens(it["prompt"])]
    if empty_ids:
        raise PoolError(f"empty/untokenizable dev prompts refused: {empty_ids[:5]}")

    ref_items = [{"id": (r["id"] if r.get("id") else f"train-{i}"), "prompt": r["prompt"]} for i, r in enumerate(train_ref_rows)]
    ref_items.extend({"id": t["id"], "prompt": t["prompt"]} for t in check_ref_list)
    if extra_ref_items is not None:
        for extra in _item_sequence(extra_ref_items, "extra_ref_items"):
            norm_extra = _normalize_ref(extra, f"extra-{len(ref_items)}")
            if not isinstance(norm_extra.get("prompt"), str) or not tokens(norm_extra["prompt"]):
                raise PoolError(f"extra_ref_items reference rows must have non-empty token-bearing prompts, offending id: {norm_extra.get('id')}")
            ref_items.append(norm_extra)

    overlap_train_ids = sorted({it["id"] for it in selected} & train_all_ids)
    if overlap_train_ids:
        raise PoolError("train/dev ID decontamination failed (shared item IDs regardless of prompt usability): " + canonical_json(overlap_train_ids[:10]))
    if not (_finite_threshold(config.get("shingle_jaccard_threshold")) and _finite_threshold(config.get("tfidf_max_cosine"))):
        raise PoolError(f"similarity thresholds must be finite non-boolean numeric (shingle={config.get('shingle_jaccard_threshold')!r}, tfidf={config.get('tfidf_max_cosine')!r})")
    if isinstance(config.get("shingle_ngram_tokens"), bool) or not isinstance(config.get("shingle_ngram_tokens"), int) or config["shingle_ngram_tokens"] < 1:
        raise PoolError(f"shingle_ngram_tokens must be a positive integer, got {config.get('shingle_ngram_tokens')!r}")
    decon = check_decontamination(selected, ref_items, int(config["shingle_ngram_tokens"]),
                                  float(config["shingle_jaccard_threshold"]))
    if not decon["ok"]:
        raise PoolError("decontamination failed: " + canonical_json(decon["violations"]))

    dev_skels = [skeleton_sha256(it["prompt"]) for it in selected]
    ref_skels = {skeleton_sha256(r["prompt"]) for r in ref_items}
    skel_collisions = sum(1 for s in dev_skels if s in ref_skels)
    skel_collisions += len(dev_skels) - len(set(dev_skels))
    if skel_collisions:
        raise PoolError(f"skeleton SHA-256 collisions: {skel_collisions}")

    firewall = check_template_firewall(selected, [str(ROOT / t) for t in config.get("template_firewall", [])])
    if not firewall["ok"]:
        raise PoolError("template firewall failed: " + canonical_json(firewall["violations"]))

    boiler = list(config.get("boilerplate_prefixes") or [])
    max_cos, per_query = max_tfidf_cosine([it["prompt"] for it in selected],
                                          [r["prompt"] for r in ref_items],
                                          boilerplate_prefixes=boiler)
    if max_cos >= float(config["tfidf_max_cosine"]):
        raise PoolError(f"TF-IDF max cosine {max_cos} >= {config['tfidf_max_cosine']}")

    if expected_dev <= 0 or not selected:
        raise PoolError(f"dev pool requires positive expected_dev and non-empty selection (selected={len(selected)}, expected={expected_dev})")
    if len(selected) != expected_dev:
        raise PoolError(f"partition size mismatch: dev={len(selected)} expected={expected_dev}")
    if not separate_dev and expected_test is not None and len(test_ref) != int(expected_test):
        raise PoolError(f"partition size mismatch: test={len(test_ref)} expected={expected_test}")

    out_items = [{"id": it["id"], "stratum": it["stratum"], "prompt": it["prompt"],
                  "prompt_sha256": prompt_sha256(it["prompt"]),
                  "skeleton_sha256": skeleton_sha256(it["prompt"])} for it in selected]
    out_items.sort(key=lambda it: (it["stratum"], it["id"]))
    counts = {s: sum(1 for it in out_items if it["stratum"] == s) for s in sorted(strata_cfg)}
    partition = {
        "mode": partition_mode,
        "source_total": src_total,
        "dev_160": len(out_items),
        "test_464": len(test_ref),
        "test_624_checked": len(check_ref_list),
        "overlap_ids": len(test_overlap_ids),
        "overlap_prompt_sha256": 0,
        "test_464_ids": sorted(t["id"] for t in test_ref),
        "policy": policy,
    }
    if test_src_sha:
        partition["test_624_sha256"] = test_src_sha
    partition["test_624_source_kind"] = test_kind
    pool = {
        "schema_version": 1,
        "seed": seed,
        "source_battery_path": (None if (separate_dev and dev_items is not None) else ((str(dev_source_path) if dev_source_path else str(source_path)) if separate_dev else str(source_path))),
        "source_battery_kind": (("in_memory_items" if dev_items is not None else "separate_dev_file") if separate_dev else "combined_source_file"),
        "source_battery_sha256": src_sha,
        "pool_sha256": hashlib.sha256(canonical_json(out_items).encode("utf-8")).hexdigest(),
        "counts": counts,
        "partition": partition,
        "decontamination": {"ok": decon["ok"], "threshold": decon["threshold"],
                            "shingle_n": decon["shingle_n"],
                            "train_prompts_checked": len(train_prompts),
                            "test_partition_checked": len(check_ref_list)},
        "option_b": {
            "firewall_sources": list(config.get("template_firewall", [])),
            "firewall_templates_checked": firewall["n_templates"],
            "template_id_overlap": 0,
            "train_template_ids_checked": len(train_tids),
            "skeleton_collisions": skel_collisions,
            "boilerplate_prefixes_configured": len(boiler),
            "tfidf_max_cosine": max_cos,
            "tfidf_max_cosine_cap": float(config["tfidf_max_cosine"]),
        },
        "items": out_items,
    }
    return pool


def validate_pool(pool, config=None):
    """Validate a frozen pool manifest: 20 per stratum A-H (160 total), unique IDs/hashes."""
    cfg = config or load_config()
    errors = []
    items = pool.get("items") or []
    if len(items) != 160:
        errors.append(f"expected 160 items, got {len(items)}")
    for s, want_raw in (cfg.get("strata") or {k: 20 for k in "ABCDEFGH"}).items():
        if isinstance(want_raw, bool) or not isinstance(want_raw, int) or want_raw < 0:
            errors.append(f"stratum {s}: invalid quota {want_raw!r} (must be non-boolean integer >= 0)")
            continue
        want = want_raw
        got = sum(1 for it in items if it.get("stratum") == s)
        if got != want:
            errors.append(f"stratum {s}: expected {want}, got {got}")
    ids = [it.get("id") for it in items]
    shas = [it.get("prompt_sha256") for it in items]
    if len(ids) != len(set(ids)):
        errors.append("duplicate item IDs")
    if len(shas) != len(set(shas)):
        errors.append("duplicate prompt SHA-256")
    return {"ok": not errors, "errors": errors}


def write_pool(pool, path):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(canonical_json(pool) + "\n", encoding="utf-8")
    return p


# Self-test (synthetic fixtures only; never touches the external 624 battery).
def _synthetic_battery(seed=777):
    rng = random.Random(seed)
    alpha = "abcdefghijklmnopqrstuvwxyz"
    words = [a + b + c for a in alpha for b in alpha for c in "abcdefghijkl"]
    strata = {"A": 84, "B": 84, "C": 84, "D": 84, "E": 84, "F": 68, "G": 68, "H": 68}
    items = [{"id": f"syn-{s}-{i:03d}", "stratum": s,
              "prompt": f"assess case {s}{i:03d} " + " ".join(rng.sample(words, 36))}
             for s, n in sorted(strata.items()) for i in range(n)]
    return items, words, rng


def _selftest():
    import tempfile
    fails = []
    n = 0

    def check(cond, msg):
        nonlocal n
        n += 1
        if not cond:
            fails.append(msg)
    cfg = load_config()
    pre_state = (ROOT / "config" / "dev160_pool.json").exists()
    items, words, rng = _synthetic_battery()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        src = tmp / "battery.json"
        src.write_text(json.dumps({"items": items}), encoding="utf-8")
        tw = [w + "q" for w in words]
        tfile = tmp / "train.jsonl"
        rows = [{"messages": [{"role": "user", "content": " ".join(rng.sample(tw, 30))}]} for _ in range(40)]
        tfile.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        ts = str(tfile)
        p1 = build_pool(cfg, source_path=str(src), train_sources=[ts], allow_split_from_624=True)
        p2 = build_pool(cfg, source_path=str(src), train_sources=[ts], allow_split_from_624=True)
        part = p1["partition"]
        check(canonical_json(p1) == canonical_json(p2), "deterministic for seed")
        check(all(p1["counts"][s] == 20 for s in "ABCDEFGH") and len(p1["items"]) == 160, "20/stratum, 160 total")
        check(p1["source_battery_sha256"] == file_sha256(src), "source sha recorded")
        check(len(p1["pool_sha256"]) == 64 and part["overlap_ids"] == 0
              and (part["dev_160"], part["test_464"], part["source_total"]) == (160, 464, 624), "partition + pool sha")
        out = write_pool(p1, tmp / "pool.json")
        check(json.loads(out.read_text(encoding="utf-8"))["pool_sha256"] == p1["pool_sha256"], "pool file reloadable")
        check((ROOT / "config" / "dev160_pool.json").exists() == pre_state,
              "selftest did not create or delete repo pool file")
        v = p1["items"][0]
        c = check_decontamination
        r1 = c([{"id": v["id"], "prompt": "alpha beta gamma delta"}], [{"id": v["id"], "prompt": "other"}], 16, 0.6)
        check(not r1["ok"] and r1["violations"]["by_id"], "ID overlap refused")
        r2 = c([{"id": "n", "prompt": v["prompt"]}], [{"id": "o", "prompt": v["prompt"].upper()}], 16, 0.6)
        check(not r2["ok"] and r2["violations"]["by_sha256"], "prompt sha refused")
        r3 = c([{"id": "x", "prompt": v["prompt"] + " extra"}], [{"id": "y", "prompt": v["prompt"]}], 16, 0.6)
        check(not r3["ok"] and r3["violations"]["by_jaccard"], "shingle jaccard refused")
        bad = tmp / "bad.jsonl"
        bad.write_text(json.dumps({"messages": [{"role": "user", "content": v["prompt"]}]}) + "\n", encoding="utf-8")
        try:
            build_pool(cfg, source_path=str(src), train_sources=[str(bad)], allow_split_from_624=True)
            check(False, "train overlap must refuse")
        except PoolError:
            check(True, "train overlap refused")
        ref = [{"id": "rz", "prompt": " ".join(tokens(v["prompt"])[-18:])}]
        check(not c([{"id": "q", "prompt": v["prompt"]}], ref, 16, 0.01)["ok"]
              and c([{"id": "q", "prompt": v["prompt"]}], ref, 16, 0.99)["ok"], "threshold sensitivity")
        fwsrc = [str(ROOT / t) for t in cfg["template_firewall"]]
        fw = check_template_firewall(p1["items"], fwsrc)
        check(fw["ok"] and fw["n_templates"] > 0, "firewall clean")
        lit = next(iter(extract_generator_templates(fwsrc[:1]).keys()), None)
        check(bool(lit) and not check_template_firewall([{"id": "pl", "prompt": lit}], fwsrc[:1])["ok"],
              "planted template refused")
        check(p1["option_b"]["skeleton_collisions"] == 0, "skeleton collisions 0")
        check(p1["option_b"]["tfidf_max_cosine"] < cfg["tfidf_max_cosine"], "tfidf below cap")
        try:
            build_pool(cfg, source_path=str(tmp / "absent.json"), train_sources=[ts], allow_split_from_624=True)
            check(False, "missing source must fail")
        except PoolError:
            check(True, "missing source fails closed")
        eitems = [dict(it) for it in items]
        eitems[0]["prompt"] = "   "
        esrc = tmp / "empty.json"
        esrc.write_text(json.dumps({"items": eitems}), encoding="utf-8")
        try:
            build_pool(cfg, source_path=str(esrc), train_sources=[ts], allow_split_from_624=True)
            check(False, "empty prompt must refuse")
        except PoolError:
            check(True, "empty prompt refused")
    print(f"dev160_pool selftest: {n - len(fails)}/{n} checks passed")
    for f in fails:
        print("FAIL:", f)
    return 1 if fails else 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--selftest" in argv:
        return _selftest()
    print("usage: python -m ops.dev160_pool --selftest")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
