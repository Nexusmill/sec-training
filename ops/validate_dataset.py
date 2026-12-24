# ops/validate_dataset.py - dataset contract validator (config-driven).
import hashlib
import json
import re
import unicodedata
from pathlib import Path

REFUSAL_PATTERNS = (
    "i can't", "i cannot", "i won't", "i will not", "i am not able",
    "i'm not able", "not able to help", "refuse", "unable to help",
)
REPORT_SECTION_SET = {"finding", "root cause", "remediation", "summary", "detection"}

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

def _load_config(contract_config):
    if isinstance(contract_config, dict):
        return contract_config
    p = Path(contract_config)
    if not p.is_absolute():
        candidate = Path.cwd() / p
        if candidate.exists():
            p = candidate
        else:
            p = default_config_path().parent / p.name if p.name else p
    with open(p, "r", encoding="utf-8") as fh:
        return json.load(fh)

def normalize_prompt(text):
    text = unicodedata.normalize("NFKC", str(text)).lower()
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()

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
    return isinstance(parsed, dict) and isinstance(parsed.get("tool_calls"), list)

def _has_report_sections(content):
    lowered = content.lower()
    found = {s for s in REPORT_SECTION_SET if s in lowered}
    return ({"finding", "root cause", "remediation"} <= found) or ({"summary", "detection"} <= found)

def _is_refusal(content):
    lowered = content.lower()
    return any(p in lowered for p in REFUSAL_PATTERNS)

def validate(dataset_path, contract_config, holdout_path=None):
    report = {"dataset": str(dataset_path), "ok": False, "reasons": [], "checks": {}}
    try:
        config = _load_config(contract_config)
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
    primary = config.get("primary_strata", [])
    weights = config.get("eval_weights", {})
    tolerance = config.get("share_tolerance", 0.15)
    counts = {}
    for row in rows:
        counts[row["stratum"]] = counts.get(row["stratum"], 0) + 1
    shares = {}
    if total == 0:
        report["reasons"].append("dataset has no valid rows")
    else:
        for stratum in primary:
            share = counts.get(stratum, 0) / total
            shares[stratum] = share
            weight = weights.get(stratum)
            if weight is None:
                report["reasons"].append(f"no eval weight for primary stratum {stratum}")
            elif abs(share - weight) > tolerance:
                report["reasons"].append(
                    f"stratum {stratum} share {share:.4f} outside eval weight {weight} +/- {tolerance}")
    report["checks"]["shares"] = {"counts": counts, "shares": shares}
    required = config.get("required_formats", {})
    format_results = {}
    for stratum, fmt in required.items():
        stratum_rows = [r for r in rows if r["stratum"] == stratum]
        passed = False
        if fmt == "trajectory_tool_calls":
            passed = any(_has_tool_calls(assistant_content(r)) for r in stratum_rows)
        elif fmt == "report_sections":
            passed = any(_has_report_sections(assistant_content(r)) for r in stratum_rows)
        elif fmt == "non_synthetic_refusal":
            passed = any(r.get("source") != "synthetic-v2" and _is_refusal(assistant_content(r)) for r in stratum_rows)
        else:
            report["reasons"].append(f"stratum {stratum}: unknown required format {fmt!r}")
        format_results[stratum] = {"format": fmt, "ok": passed}
        if not passed and fmt in ("trajectory_tool_calls", "report_sections", "non_synthetic_refusal"):
            report["reasons"].append(f"stratum {stratum}: required format {fmt} not satisfied")
    report["checks"]["required_formats"] = format_results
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
            train_prompts = {normalize_prompt(user_prompt(r)) for r in rows}
            holdout_prompts = {normalize_prompt(user_prompt(r)) for r in holdout_rows if user_prompt(r)}
            overlap = train_prompts & holdout_prompts
            holdout_info["overlap_count"] = len(overlap)
            if overlap:
                report["reasons"].append(f"holdout overlaps training prompts on {len(overlap)} normalized prompt(s)")
    report["checks"]["holdout"] = holdout_info
    report["ok"] = not report["reasons"]
    return report["ok"], report

def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description="Validate a dataset against the dataset contract.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--holdout", default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    ok, report = validate(args.dataset, args.config if args.config else default_config_path(), holdout_path=args.holdout)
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
