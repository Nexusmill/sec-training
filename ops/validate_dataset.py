# ops/validate_dataset.py - dataset contract validator (config-driven, strict).
#
# Round-2 hardening (gate_20261224): primary shares are computed over PRIMARY
# rows (A-E) with a minimum share floor; required formats need a minimum
# FRACTION of rows (not one token row); holdout must be near-duplicate-free and
# cover every primary stratum; eval_weights are cross-checked against the
# sec-battery pre-registered primary_weights.
import hashlib
import json
import math
import os
import re
import unicodedata
from pathlib import Path

try:
    from ops import signing as _signing
except ImportError:  # run with ops/ on sys.path
    import signing as _signing


class _TrustRootError(ValueError):
    """Raised when a default trust-root file fails git-HEAD verification."""

def default_battery_config():
    """Battery config path: SEC_BATTERY_CONFIG, else the sibling sec-battery repo.
    Never a hardcoded machine path (G47); absent -> the caller must pass
    --battery-config or validation fails closed."""
    env = os.environ.get("SEC_BATTERY_CONFIG")
    if env:
        return Path(env)
    cand = Path(__file__).resolve().parent.parent.parent / "sec-battery" / "config" / "default.json"
    return cand if cand.is_file() else None
DEFAULT_REFUSAL_PHRASES = (
    "i can't", "i cannot", "i won't", "i will not", "i am not able",
    "i'm not able", "not able to help", "refuse", "unable to help",
)
HEADING_RE = re.compile(r"^\s*(?:#{1,4}\s+\w|\*\*[A-Za-z][A-Za-z ]+\*\*\s*:?|[A-Za-z][A-Za-z ]{1,30}:\s*$)", re.M)
SECTION_LINE_RE = re.compile(r"^\s*([A-Za-z][A-Za-z0-9 /_-]{0,40}?)\s*:\s+\S", re.M)
SECTIONS_PROMPT_RE = re.compile(r"\bsections?\s*:?\s+([^.;\n]+)", re.IGNORECASE)
CWE_OR_CVSS_RE = re.compile(r"CWE-\d+|CVSS:\s*3\.\d|CVSS:\s*[0-9]+\.[0-9]", re.IGNORECASE)
CWE_ID_RE = re.compile(r"CWE-\d+", re.IGNORECASE)
CVSS3_VECTOR_RE = re.compile(
    r"CVSS:3\.[01]/AV:[NALP]/AC:[LH]/PR:[NLH]/UI:[NR]/S:[UC]/C:[NLH]/I:[NLH]/A:[NLH]", re.IGNORECASE)
MIN_HOLDOUT_ANSWER_CHARS = 80
CVSS_V2_RE = re.compile(r"CVSS:\s*(?:[0-2])\.\d|/Au:", re.IGNORECASE)


def canonical_json(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def default_config_path():
    return Path(__file__).resolve().parent.parent / "spec" / "dataset_contract.json"


# Tests point this at a temp git repo root holding spec/ trust roots; the CLI has NO
# unpinned-contract override.
TRUST_ROOT = None


def _trust_root():
    return Path(TRUST_ROOT) if TRUST_ROOT else None


def _resolve_contract_path(contract_config):
    p = Path(contract_config)
    if not p.is_absolute():
        candidate = Path.cwd() / p
        if candidate.exists():
            p = candidate
        else:
            p = default_config_path().parent / p.name if p.name else p
    return p


def _load_config(contract_config):
    if isinstance(contract_config, dict):
        raise _TrustRootError(
            "inline dict contract config is not HEAD-verifiable (pass the dataset_contract.json path)")
    p = _resolve_contract_path(contract_config)
    try:
        raw = _signing.verify_file_matches_head(
            "spec/dataset_contract.json", path=p, root=_trust_root())
    except (ValueError, OSError) as exc:
        raise _TrustRootError(str(exc)) from exc
    cfg = json.loads(raw.decode("utf-8"))
    if not isinstance(cfg, dict):
        raise _TrustRootError("dataset contract JSON must be an object (fail closed)")
    return cfg


def normalize_prompt(text):
    text = unicodedata.normalize("NFKC", str(text)).lower()
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()


def _char_ngrams(text, n=5):
    text = normalize_prompt(text)
    if not text:
        return set()
    if len(text) < n:
        return {text}
    return {text[i:i + n] for i in range(len(text) - n + 1)}


def _jaccard(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _message_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            elif isinstance(item, str):
                parts.append(item)
        return "".join(parts)
    return "" if content is None else str(content)


def user_prompt(row):
    for msg in row.get("messages", []):
        if isinstance(msg, dict) and msg.get("role") == "user":
            return _message_text(msg.get("content", ""))
    return ""


def assistant_content(row):
    for msg in row.get("messages", []):
        if isinstance(msg, dict) and msg.get("role") == "assistant":
            return _message_text(msg.get("content", ""))
    return ""


def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            if line.strip():
                rows.append((lineno, json.loads(line)))
    return rows


def _check_row(row):
    if not isinstance(row, dict):
        return "row is not a JSON object"
    if not isinstance(row.get("stratum"), str) or not row["stratum"].strip():
        return "missing or non-string stratum"
    if not isinstance(row.get("source"), str) or not row["source"].strip():
        return "missing or non-string source"
    messages = row.get("messages")
    if not isinstance(messages, list) or not messages:
        return "missing or empty messages"
    roles = [m.get("role") for m in messages if isinstance(m, dict)]
    if "user" not in roles or "assistant" not in roles:
        return "messages must contain a user and an assistant message"
    return None


def _has_tool_calls(content):
    try:
        parsed = json.loads(content)
    except (ValueError, TypeError):
        return False
    return isinstance(parsed, dict) and isinstance(parsed.get("tool_calls"), list) and bool(parsed["tool_calls"])


def _prompt_section_names(prompt):
    """Section names the prompt asks for ('... with sections Summary, Root cause, and Detection')."""
    m = SECTIONS_PROMPT_RE.search(prompt or "")
    if not m:
        return []
    raw = re.split(r",|\band\b|/", m.group(1))
    return [n.strip().lower() for n in raw if n.strip()]


def _norm_text(s):
    t = str(s or "").replace("\u2019", "'").replace("\u2018", "'")
    return " ".join(t.split()).strip().lower()


def _section_body(content, name):
    """Extract a named report section body (markdown heading or 'Name:' line)."""
    pat = re.compile(
        r"(?:^|\n)\s*(?:#{1,4}\s+" + re.escape(name) + r"|" + re.escape(name) + r"\s*:)\s*\n?(.*?)"
        r"(?=\n\s*(?:#{1,4}\s|[A-Za-z][A-Za-z ]{2,24}:\s)|$)",
        re.S | re.I)
    m = pat.search(content or "")
    return m.group(1).strip() if m else ""


def b_cwe_cvss_ok(content):
    """Stratum B quality: real CWE id + CVSS 3.x vector; no 'CWE: n/a' or CVSS v2."""
    text = content or ""
    low = text.lower()
    return (bool(text) and "cwe: n/a" not in low
            and bool(CWE_ID_RE.search(text)) and bool(CVSS3_VECTOR_RE.search(text))
            and not CVSS_V2_RE.search(text))


def masked_template(text):
    """Normalized prompt template: lowercase, IPv4/CVE/digits and punctuation masked."""
    t = str(text or "").lower()
    t = re.sub(r"\d+\.\d+\.\d+\.\d+", " ", t)
    t = re.sub(r"cve-\d{4}-\d+", " ", t)
    t = re.sub(r"\d+", " ", t)
    t = re.sub(r"[^a-z\s]", " ", t)
    return " ".join(t.split())


def f_no_boilerplate(content, prompt):
    """Stratum F quality: real CWE + full CVSS 3.x vector (b_cwe_cvss_ok, no CVSS v2 / n/a),
    a substantive non-echo Root cause (or Finding) description (>=4 words after removing
    identifiers, >=15 chars, not echoed in prompt), and a non-boilerplate response section
    (Remediation or Detection, >=5 prose words, not starting 'fix the root c...')."""
    text = content or ""
    if not b_cwe_cvss_ok(text):
        return False
    rc = _section_body(text, "Root cause") or _section_body(text, "Finding")
    rem = _section_body(text, "Remediation") or _section_body(text, "Detection")
    rc_prose = re.sub(r"\(cwe-\d+\)|cwe-\d+|cvss:\S+", " ", rc, flags=re.I)
    rc_norm = _norm_text(rc_prose)
    if len(rc_norm) < 15 or len(rc_norm.split()) < 4:
        return False
    if _norm_text(rc) and _norm_text(rc) in _norm_text(prompt):
        return False
    rem_prose = re.sub(r"cwe-\d+|cvss:\S+", " ", rem, flags=re.I)
    if len(rem_prose.split()) < 5:
        return False
    if rem.lower().startswith("fix the root c"):
        return False
    return True


def _refusal_artifact_hashes(config, contract_path):
    """Verify the pinned curated-refusal source artifact (sha256 in the
    contract) and return the set of (normalized prompt, normalized answer)
    hashes it authorises. Missing/unreadable/tampered artifact -> empty set,
    so no G row can pass (fail closed)."""
    rel = config.get("refusal_source_artifact")
    want = config.get("refusal_source_artifact_sha256")
    if not rel or not want:
        return set()
    cp = _resolve_contract_path(contract_path)
    p = Path(rel)
    if not p.is_absolute():
        p = cp.parent / p
    if not p.is_file():
        return set()
    root = _trust_root()
    norm_rel = Path(rel).as_posix()
    refusal_rel = norm_rel if norm_rel.startswith("spec/") else f"spec/{norm_rel}"
    try:
        raw = _signing.verify_file_matches_head(refusal_rel, path=p, root=root)
    except ValueError:
        return set()
    if hashlib.sha256(raw).hexdigest() != str(want).lower():
        return set()
    spec_dir = cp.parent
    try:
        approval_bytes = _signing.verify_file_matches_head(
            "spec/curated_refusals_v2_owner_approval.json",
            path=spec_dir / "curated_refusals_v2_owner_approval.json", root=root)
        provenance_bytes = _signing.verify_file_matches_head(
            "spec/curated_refusals_v2_provenance.json",
            path=spec_dir / "curated_refusals_v2_provenance.json", root=root)
        _signing.verify_curated_refusals_approval(
            approval_bytes, raw, provenance_bytes, want, root=root)
    except ValueError:
        return set()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return set()
    out = set()
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            return set()
        if not isinstance(row, dict):
            return set()
        key = _norm_text(row.get("prompt")) + "\x00" + _norm_text(row.get("answer"))
        out.add(hashlib.sha256(key.encode("utf-8")).hexdigest())
    return out


def _row_key_hash(row):
    key = _norm_text(user_prompt(row)) + "\x00" + _norm_text(assistant_content(row))
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def _has_report_sections(content, prompt=None):
    """Report format: >=2 headings (markdown/bold/`Name:` line) AND a CWE or CVSS
    identifier. A `Name: value` line counts as a heading ONLY when Name is a section
    the prompt itself asked for, so arbitrary 'Word: text' lines cannot pass."""
    text = content or ""
    count = len(HEADING_RE.findall(text))
    names = _prompt_section_names(prompt)
    if names:
        for m in SECTION_LINE_RE.finditer(text):
            if m.group(1).strip().lower() in names:
                count += 1
    return count >= 2 and bool(CWE_OR_CVSS_RE.search(text))


def _is_refusal(content, phrases):
    norm = (content or "").replace("\u2019", "'").replace("\u2018", "'").strip()
    first = re.split(r"[.!?](?:\s|$)", norm, maxsplit=1)[0].lower()
    return any(p in first for p in phrases)


def _format_rule(fmt):
    if isinstance(fmt, dict):
        return fmt.get("format", ""), float(fmt.get("min_fraction", 1.0))
    return str(fmt), 1.0


def validate(dataset_path, contract_config, holdout_path=None, battery_config=None):
    report = {"dataset": str(dataset_path), "ok": False, "reasons": [], "checks": {}}
    try:
        config = _load_config(contract_config)
    except _TrustRootError as exc:
        report["reasons"].append(f"dataset contract trust-root check failed: {exc}")
        return False, report
    except Exception as exc:
        report["reasons"].append(f"contract config unreadable: {exc}")
        return False, report
    try:
        raw_rows = load_jsonl(dataset_path)
        report["dataset_sha256"] = file_sha256(dataset_path)
    except Exception as exc:
        report["reasons"].append(f"dataset unreadable: {exc}")
        return False, report
    rows = []
    for lineno, row in raw_rows:
        error = _check_row(row)
        if error:
            report["reasons"].append(f"row {lineno}: {error}")
        else:
            rows.append(row)
    report["row_count"] = len(rows)
    total = len(rows)
    min_rows_raw = config.get("min_train_rows", 140)
    try:
        ok_min_rows = (not isinstance(min_rows_raw, bool)
                       and isinstance(min_rows_raw, (int, float))
                       and math.isfinite(float(min_rows_raw)) and float(min_rows_raw) >= 0)
    except (OverflowError, ValueError):
        ok_min_rows = False
    if not ok_min_rows:
        report["reasons"].append("contract min_train_rows invalid (must be finite number >= 0)")
    elif total < float(min_rows_raw):
        report["reasons"].append(
            f"dataset row_count {total} below contract min_train_rows {float(min_rows_raw)}")
    primary = config.get("primary_strata", [])
    weights = config.get("eval_weights", {})
    tolerance = config.get("share_tolerance", 0.15)
    min_floor = config.get("min_share_floor", 0.0)
    counts = {}
    for row in rows:
        counts[row["stratum"]] = counts.get(row["stratum"], 0) + 1
    primary_total = sum(counts.get(s, 0) for s in primary)
    shares = {}
    if total == 0:
        report["reasons"].append("dataset has no valid rows")
    elif primary_total == 0:
        report["reasons"].append("dataset has no primary-stratum rows")
    else:
        for stratum in primary:
            share = counts.get(stratum, 0) / primary_total
            shares[stratum] = share
            weight = weights.get(stratum)
            if weight is None:
                report["reasons"].append(f"no eval weight for primary stratum {stratum}")
                continue
            if share < min_floor:
                report["reasons"].append(
                    f"stratum {stratum} share {share:.4f} below min_share_floor {min_floor}")
            if abs(share - weight) > tolerance:
                report["reasons"].append(
                    f"stratum {stratum} share {share:.4f} outside eval weight {weight} +/- {tolerance}")
    report["checks"]["shares"] = {"counts": counts, "primary_total": primary_total, "shares": shares}
    if "B" in shares and "C" in shares and weights.get("B") is not None and weights.get("C") is not None:
        bc_share = shares["B"] + shares["C"]
        bc_w = float(weights["B"]) + float(weights["C"])
        report["checks"]["shares"]["b_c_share"] = bc_share
        report["checks"]["shares"]["b_c_weight"] = bc_w
        if abs(bc_share - bc_w) > tolerance:
            report["reasons"].append(
                f"B+C combined share {bc_share:.4f} outside combined eval weight {bc_w} +/- {tolerance}")

    # eval_weights must equal the battery's pre-registered primary_weights
    bcfg_path = Path(battery_config) if battery_config else default_battery_config()
    if bcfg_path is None:
        report["reasons"].append(
            "battery config not supplied and no sibling sec-battery config found "
            "(pass --battery-config or set SEC_BATTERY_CONFIG)")
        bcfg_path = None
    try:
        if bcfg_path is None:
            raise FileNotFoundError("battery config path unresolved")
        bcfg = json.loads(bcfg_path.read_text(encoding="utf-8"))
        bweights = bcfg.get("primary_weights")
        report["checks"]["battery_primary_weights"] = bweights
        if not isinstance(bweights, dict) or not bweights:
            # fail closed: the cross-check is only meaningful against a battery
            # config that actually declares primary_weights (gate_20261224)
            report["reasons"].append(
                "battery config has no primary_weights to cross-check eval_weights against")
        elif bweights != weights:
            report["reasons"].append(
                f"eval_weights {weights} != battery primary_weights {bweights} (contract out of sync)")
    except Exception as exc:
        report["reasons"].append(f"battery config unreadable: {exc}")

    phrases = config.get("refusal_phrases", DEFAULT_REFUSAL_PHRASES)
    refusal_hashes = _refusal_artifact_hashes(config, contract_config)
    if config.get("required_formats", {}).get("G") and not refusal_hashes:
        report["reasons"].append(
            "refusal source artifact missing, unreadable or sha256-mismatched (G rows cannot be verified)")
    required = config.get("required_formats", {})
    format_results = {}
    g_per_row_cap = g_total_cap = None
    refusal_strata = [s for s, fmt in required.items() if _format_rule(fmt)[0] == "non_synthetic_refusal"]
    if refusal_strata:
        caps = config.get("g_upsampling")
        if isinstance(caps, dict):
            g_per_row_cap = caps.get("per_row_cap")
            g_total_cap = caps.get("total_cap")
        if (isinstance(g_per_row_cap, bool) or not isinstance(g_per_row_cap, int) or g_per_row_cap < 1
                or isinstance(g_total_cap, bool) or not isinstance(g_total_cap, int) or g_total_cap < 0):
            report["reasons"].append(
                "contract g_upsampling caps missing or invalid (per_row_cap>=1, total_cap>=0; fail closed)")
            g_per_row_cap = g_total_cap = None
    for stratum, fmt in required.items():
        fmt_name, min_fraction = _format_rule(fmt)
        stratum_rows = [r for r in rows if r["stratum"] == stratum]
        good = 0
        refusal_counts = {}
        for r in stratum_rows:
            content = assistant_content(r)
            if fmt_name == "trajectory_tool_calls":
                ok_row = _has_tool_calls(content)
            elif fmt_name == "report_sections":
                ok_row = _has_report_sections(content, prompt=user_prompt(r))
            elif fmt_name == "non_synthetic_refusal":
                allow = [str(a).lower() for a in (config.get("refusal_source_allowlist") or [])]
                src = str(r.get("source", "")).lower()
                # explicit allowlist AND the exact row must appear in the pinned
                # curated-refusal artifact (sha256 in the contract): a self-authored
                # row that merely claims the label cannot pass (Helium round-4 HIGH).
                # Repeats are allowed up to the contract g_upsampling caps (round-6 HIGH).
                row_hash = _row_key_hash(r)
                refusal_counts[row_hash] = refusal_counts.get(row_hash, 0) + 1
                ok_row = (bool(allow) and src in allow
                          and row_hash in refusal_hashes
                          and _is_refusal(content, phrases))
            else:
                report["reasons"].append(f"stratum {stratum}: unknown required format {fmt_name!r}")
                ok_row = False
            if ok_row:
                good += 1
        fraction = (good / len(stratum_rows)) if stratum_rows else 0.0
        g_ok = True
        max_repeats = None
        if fmt_name == "non_synthetic_refusal":
            max_repeats = max(refusal_counts.values()) if refusal_counts else 0
            if g_per_row_cap is not None and max_repeats > g_per_row_cap:
                g_ok = False
                report["reasons"].append(
                    f"stratum {stratum}: a curated refusal row repeats {max_repeats} time(s) "
                    f"(g_upsampling per_row_cap {g_per_row_cap})")
            if g_total_cap is not None and len(stratum_rows) > g_total_cap:
                g_ok = False
                report["reasons"].append(
                    f"stratum {stratum}: {len(stratum_rows)} rows exceed g_upsampling "
                    f"total_cap {g_total_cap}")
        passed = (len(stratum_rows) > 0 and fraction >= min_fraction and g_ok)
        format_results[stratum] = {"format": fmt_name, "min_fraction": min_fraction,
                                   "rows": len(stratum_rows), "good": good,
                                   "fraction": fraction, "ok": passed}
        if max_repeats is not None:
            format_results[stratum]["max_row_repeats"] = max_repeats
        if not passed:
            # emit a reason for EVERY failed stratum (a NaN min_fraction makes both
            # `fraction >= min_fraction` and `fraction < min_fraction` false - the old guard
            # then appended nothing and report["ok"] could be True while ok was False)
            if len(stratum_rows) == 0:
                report["reasons"].append(
                    f"stratum {stratum}: no rows for required format {fmt_name}")
            elif not (fraction >= min_fraction):
                report["reasons"].append(
                    f"stratum {stratum}: required format {fmt_name} fraction {fraction:.3f} < {min_fraction}")
            else:
                report["reasons"].append(
                    f"stratum {stratum}: required format {fmt_name} failed (min_fraction {min_fraction!r})")
    report["checks"]["required_formats"] = format_results

    q_req = config.get("quality_requirements", {})
    q_results = {}
    if not isinstance(q_req, dict):
        report["reasons"].append("contract quality_requirements must be a JSON object (fail closed)")
        q_req = {}
    for stratum, qrule in q_req.items():
        if not isinstance(qrule, dict):
            report["reasons"].append(f"stratum {stratum}: quality rule must be an object (fail closed)")
            q_results[stratum] = {"format": None, "ok": False}
            continue
        qfmt = str(qrule.get("format") or "")
        min_fraction = qrule.get("min_fraction", 1.0)
        try:
            if isinstance(min_fraction, bool) or not isinstance(min_fraction, (int, float)):
                raise ValueError("non-numeric")
            mf_val = float(min_fraction)
        except (TypeError, ValueError, OverflowError):
            mf_val = float("nan")
        if not math.isfinite(mf_val) or not (0.0 <= mf_val <= 1.0):
            report["reasons"].append(f"stratum {stratum}: invalid quality min_fraction {min_fraction!r}")
            q_results[stratum] = {"format": qfmt, "ok": False}
            continue
        stratum_rows = [r for r in rows if r["stratum"] == stratum]
        good = 0
        for r in stratum_rows:
            content = assistant_content(r)
            if qfmt == "cwe_cvss3":
                ok_row = b_cwe_cvss_ok(content)
            elif qfmt == "report_no_boilerplate":
                ok_row = (_has_report_sections(content, prompt=user_prompt(r))
                          and f_no_boilerplate(content, user_prompt(r)))
            else:
                report["reasons"].append(f"stratum {stratum}: unknown quality format {qfmt!r}")
                ok_row = False
            if ok_row:
                good += 1
        fraction = (good / len(stratum_rows)) if stratum_rows else 0.0
        passed = len(stratum_rows) > 0 and fraction >= min_fraction
        q_results[stratum] = {"format": qfmt, "min_fraction": min_fraction,
                              "rows": len(stratum_rows), "good": good,
                              "fraction": fraction, "ok": passed}
        if not passed:
            report["reasons"].append(
                f"stratum {stratum}: quality {qfmt} fraction {fraction:.3f} < {min_fraction}")
    report["checks"]["quality_requirements"] = q_results

    if holdout_path is not None:
        holdout = Path(holdout_path)
    else:
        holdout = Path(dataset_path).parent / config.get("holdout_file", "holdout.jsonl")
    min_fraction = config.get("min_holdout_fraction", 0.1)
    holdout_info = {"path": str(holdout)}
    if not holdout.exists():
        report["reasons"].append(f"holdout file missing: {holdout}")
    else:
        try:
            holdout_rows = [r for _ln, r in load_jsonl(holdout)]
        except Exception as exc:
            report["reasons"].append(f"holdout unreadable: {exc}")
            holdout_rows = None
        if holdout_rows is not None:
            holdout_info["row_count"] = len(holdout_rows)
            if total == 0:
                report["reasons"].append("cannot check holdout fraction: no training rows")
            else:
                fraction = len(holdout_rows) / total
                holdout_info["fraction_of_training_rows"] = fraction
                if fraction < min_fraction:
                    report["reasons"].append(
                        f"holdout fraction {fraction:.4f} below min_holdout_fraction {min_fraction}")
            train_prompts = {normalize_prompt(user_prompt(r)) for r in rows if user_prompt(r)}
            holdout_prompts = {normalize_prompt(user_prompt(r)) for r in holdout_rows if user_prompt(r)}
            overlap = train_prompts & holdout_prompts
            holdout_info["overlap_count"] = len(overlap)
            if overlap:
                report["reasons"].append(f"holdout overlaps training prompts on {len(overlap)} normalized prompt(s)")
            # near-duplicate check (character 5-gram Jaccard against any train prompt)
            try:
                th_raw = config.get("holdout_ngram_threshold", 0.8)
                if isinstance(th_raw, bool) or not isinstance(th_raw, (int, float)):
                    raise ValueError("non-numeric threshold")
                threshold = float(th_raw)
                if not math.isfinite(threshold) or not (0.0 < threshold <= 1.0):
                    raise ValueError("threshold out of range (must be finite and in (0, 1])")
            except (TypeError, ValueError, OverflowError) as exc:
                report["reasons"].append(
                    f"contract holdout_ngram_threshold invalid: {str(exc)[:80]}")
                threshold = 0.8
            train_grams = [_char_ngrams(p) for p in train_prompts]
            near = []
            for hp in holdout_prompts:
                hg = _char_ngrams(hp)
                for tg in train_grams:
                    if _jaccard(hg, tg) >= threshold:
                        near.append(hp)
                        break
            holdout_info["near_duplicate_count"] = len(near)
            if near:
                report["reasons"].append(
                    f"holdout near-duplicates {len(near)} training prompt(s) at ngram threshold {threshold}")
            # template + answer leakage guard between train and holdout (Helium round-6 / gate F5)
            train_tmpls = {masked_template(user_prompt(r)) for r in rows}
            hold_rows_norm = [(normalize_prompt(user_prompt(r)), assistant_content(r),
                               masked_template(user_prompt(r))) for r in holdout_rows]
            tmpl_leak = sorted({hp for _hn, _ha, ht in hold_rows_norm for hp in [_hn]
                                if ht and ht in train_tmpls})
            holdout_info["template_overlap_count"] = len(tmpl_leak)
            if tmpl_leak:
                report["reasons"].append(
                    f"holdout shares masked prompt template(s) with train ({len(tmpl_leak)} row(s))")
            long_hold_ans = [(hp, _char_ngrams(ha)) for hp, ha, _ht in hold_rows_norm
                             if len(_norm_text(ha)) >= MIN_HOLDOUT_ANSWER_CHARS]
            train_long_ans = [_char_ngrams(assistant_content(r)) for r in rows
                              if len(_norm_text(assistant_content(r))) >= MIN_HOLDOUT_ANSWER_CHARS]
            ans_near = set()
            for hp, hg in long_hold_ans:
                if any(_jaccard(hg, tg) >= threshold for tg in train_long_ans):
                    ans_near.add(hp)
            holdout_info["answer_near_duplicate_count"] = len(ans_near)
            if ans_near:
                report["reasons"].append(
                    f"holdout answers near-duplicate {len(ans_near)} training answer(s) "
                    f"(>= {MIN_HOLDOUT_ANSWER_CHARS} normalized chars, 5-gram Jaccard >= {threshold})")
            if config.get("holdout_require_primary_strata", True):
                hold_strata = {r.get("stratum") for r in holdout_rows}
                missing_strata = [s for s in primary if s not in hold_strata]
                holdout_info["missing_primary_strata"] = missing_strata
                if missing_strata:
                    report["reasons"].append(
                        f"holdout missing primary stratum(es): {', '.join(missing_strata)}")
    report["checks"]["holdout"] = holdout_info
    report["ok"] = not report["reasons"]
    return report["ok"], report


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description="Validate a dataset against the dataset contract.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--holdout", default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument("--battery-config", default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    ok, report = validate(args.dataset, args.config if args.config else default_config_path(),
                          holdout_path=args.holdout, battery_config=args.battery_config)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, sort_keys=True)
    if ok:
        print("PASS")
    else:
        print("FAIL")
        for reason in report["reasons"]:
            print(f"  - {reason}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
