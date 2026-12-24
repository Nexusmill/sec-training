# ops/pre_train_gate.py - pre-training gate.
#
# Blocks retries of rejected tuples / lineages without a dated post-reject
# change spec, enforces the dataset contract, and requires a fresh
# decontamination report matching the dataset hash. Emits a JSON report.
import argparse
import hashlib
import json
import re
from pathlib import Path

try:
    from validate_dataset import validate as _validate_dataset
    from registry import compute_tuple_hash, hash_json, load_registry
except ImportError:  # imported as ops.pre_train_gate
    from ops.validate_dataset import validate as _validate_dataset
    from ops.registry import compute_tuple_hash, hash_json, load_registry

DENY_RETRY_REASON = "rejected tuple/lineage retried without a dated post-reject change spec"
DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")


def canonical_json(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def repo_root():
    return Path(__file__).resolve().parent.parent


def default_contract_config():
    return repo_root() / "spec" / "dataset_contract.json"


def load_hyperparams(value):
    p = Path(value)
    if p.is_file():
        with open(p, "r", encoding="utf-8") as fh:
            return json.load(fh)
    return json.loads(value)


def extract_ini_stanza(ini_text, preset):
    lines = ini_text.splitlines()
    start = None
    for i, line in enumerate(lines):
        if line.strip() == f"[{preset}]":
            start = i
            break
    if start is None:
        raise ValueError(f"preset {preset!r} not found in models.ini")
    end = len(lines)
    for j in range(start + 1, len(lines)):
        if lines[j].lstrip().startswith("["):
            end = j
            break
    return "\n".join(lines[start:end]) + "\n"


def serving_hash_for(serving, preset=None):
    p = Path(serving)
    if preset:
        stanza = extract_ini_stanza(p.read_text(encoding="utf-8"), preset)
        return hashlib.sha256(stanza.encode("utf-8")).hexdigest(), stanza
    with open(p, "r", encoding="utf-8") as fh:
        parsed = json.load(fh)
    return hash_json(parsed), parsed


def _change_spec_valid(change_spec_path, prior_entries):
    p = Path(change_spec_path)
    if not p.is_file():
        return False
    try:
        text = p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    if not DATE_RE.search(text):
        return False
    for entry in prior_entries:
        verdict_path = entry.get("verdict_path") or ""
        if verdict_path and Path(verdict_path).name and Path(verdict_path).name in text:
            return True
        if entry.get("tuple_hash") and entry["tuple_hash"] in text:
            return True
    return False


def evaluate(args):
    report = {"decision": "DENY", "tuple_hash": None, "reason": "", "checks": {}}
    try:
        dataset_sha = file_sha256(args.dataset)
        script_sha = file_sha256(args.script)
    except OSError as exc:
        report["reason"] = f"dataset/script unreadable: {exc}"
        return False, report
    report["checks"]["dataset_sha"] = dataset_sha
    report["checks"]["script_sha"] = script_sha
    try:
        hyperparams = load_hyperparams(args.hyperparams)
        hyperparams_hash = hash_json(hyperparams)
        serving_hash, _serving_detail = serving_hash_for(args.serving, preset=args.preset)
    except Exception as exc:
        report["reason"] = f"hyperparams/serving unreadable: {exc}"
        return False, report
    report["checks"]["hyperparams_hash"] = hyperparams_hash
    report["checks"]["serving_hash"] = serving_hash
    report["checks"]["hyperparams"] = hyperparams
    tuple_hash = compute_tuple_hash(
        args.base_sha, dataset_sha, script_sha, hyperparams_hash, serving_hash)
    report["tuple_hash"] = tuple_hash
    report["checks"]["base_sha"] = args.base_sha

    # (a) Retried tuple / rejected lineage requires a dated change spec.
    entries = load_registry(args.registry)
    prior = [
        e for e in entries
        if e.get("tuple_hash") == tuple_hash
        or (e.get("verdict") in ("REJECTED", "NO_CHANGE")
            and (e.get("base_sha") == args.base_sha or e.get("dataset_sha") == dataset_sha))
    ]
    report["checks"]["prior_entries"] = len(prior)
    if prior:
        if not args.change_spec or not _change_spec_valid(args.change_spec, prior):
            report["reason"] = DENY_RETRY_REASON
            return False, report
        report["checks"]["change_spec"] = str(args.change_spec)

    # (b) Dataset contract.
    config = args.contract_config or default_contract_config()
    ok, dataset_report = _validate_dataset(args.dataset, config)
    report["checks"]["dataset_contract"] = dataset_report
    if not ok:
        report["reason"] = "dataset contract validation failed"
        return False, report

    # (c) Fresh decontamination report for this exact dataset.
    if not args.decontamination_report:
        report["reason"] = "decontamination report missing (--decontamination-report not supplied)"
        return False, report
    decontam_path = Path(args.decontamination_report)
    if not decontam_path.is_file():
        report["reason"] = "decontamination report missing"
        return False, report
    try:
        decontam = json.loads(decontam_path.read_text(encoding="utf-8"))
    except Exception as exc:
        report["reason"] = f"decontamination report unreadable: {exc}"
        return False, report
    report["checks"]["decontamination_report"] = str(decontam_path)
    if decontam.get("ok") is not True or (decontam.get("hits") or []):
        report["reason"] = ("decontamination report is not CLEAN (ok=%r, hits=%d) - "
                            "contaminated training mix refused"
                            % (decontam.get("ok"), len(decontam.get("hits") or [])))
        return False, report
    reported_sha = decontam.get("dataset_sha") or decontam.get("dataset_sha256")
    if reported_sha != dataset_sha:
        report["reason"] = "decontamination report dataset_sha does not match dataset sha256"
        return False, report

    report["decision"] = "ALLOW"
    report["reason"] = "all gate checks passed"
    return True, report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Pre-training gate.")
    parser.add_argument("--base-sha", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--script", required=True)
    parser.add_argument("--hyperparams", required=True)
    parser.add_argument("--serving", required=True)
    parser.add_argument("--preset", default=None)
    parser.add_argument("--registry", default=None)
    parser.add_argument("--change-spec", default=None)
    parser.add_argument("--decontamination-report", default=None)
    parser.add_argument("--contract-config", default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    if args.registry is None:
        args.registry = str(repo_root() / "experiments" / "registry.jsonl")
    allowed, report = evaluate(args)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, sort_keys=True)
    if allowed:
        print("ALLOW")
        print(report["tuple_hash"])
    else:
        print("DENY")
        print(report["reason"])
    return 0 if allowed else 1


if __name__ == "__main__":
    raise SystemExit(main())
