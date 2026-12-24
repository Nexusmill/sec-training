# ops/pre_train_gate.py - pre-training gate (fail-closed, round-2 hardened).
#
# Blocks retries of rejected tuples / lineages without a dated post-reject
# change spec (post-reject date, owner-approval line, single-use sha256),
# enforces the dataset contract, requires a fresh decontamination report
# covering BOTH the dev and test pools at their current sha256, verifies the
# base model file hash itself, and fails closed on a missing/unreadable
# registry. Emits a JSON report.
import argparse
import hashlib
import json
import re
from datetime import date
from pathlib import Path

try:
    from validate_dataset import validate as _validate_dataset
    from registry import (change_spec_used, compute_tuple_hash, hash_json, load_registry)
except ImportError:  # imported as ops.pre_train_gate
    from ops.validate_dataset import validate as _validate_dataset
    from ops.registry import (change_spec_used, compute_tuple_hash, hash_json, load_registry)

DENY_RETRY_REASON = "rejected tuple/lineage retried without a dated post-reject change spec"
DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
OWNER_APPROVAL_RE = re.compile(r"(?im)^\s*[\*_#>\-]*\s*owner approval\s*[\*_]*\s*:")
OWNER_APPROVAL_LINE_RE = re.compile(r"(?im)^\s*[\*_#>\-]*\s*owner approval\s*[\*_]*\s*:\s*(.*)$")


def canonical_json(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def path_sha256(path):
    """sha256 of a file, or an aggregate sha256 over sorted (relpath, file-sha)
    for a directory (same scheme as ops/provenance.py dir_sha256)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"missing path: {path}")
    if p.is_dir():
        h = hashlib.sha256()
        for f in sorted((x for x in p.rglob("*") if x.is_file()),
                        key=lambda x: x.relative_to(p).as_posix()):
            h.update(f.relative_to(p).as_posix().encode("utf-8"))
            h.update(b"\0")
            h.update(file_sha256(f).encode("ascii"))
            h.update(b"\n")
        return h.hexdigest()
    return file_sha256(p)


def repo_root():
    return Path(__file__).resolve().parent.parent


def default_contract_config():
    return repo_root() / "spec" / "dataset_contract.json"


def default_bypasses_path():
    return repo_root() / "bypasses.jsonl"


def default_registry_path():
    return repo_root() / "experiments" / "registry.jsonl"


REQUIRED_HYPERPARAMS = ("lr", "epochs", "batch", "maxlen", "seed")


def validate_hyperparams(hp):
    """Required training keys must be present; returns hp or raises ValueError
    (the trainer turns it into a clean config error before the gate runs)."""
    if not isinstance(hp, dict):
        raise ValueError("hyperparams must be a JSON object")
    missing = [k for k in REQUIRED_HYPERPARAMS if k not in hp]
    if missing:
        raise ValueError("hyperparams missing required key(s): " + ", ".join(missing))
    return hp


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


_APPROVAL_NEGATIVE = ("", "not yet given", "proposed", "denied", "pending", "tbd", "n/a", "none")


def approval_payload_sha(text):
    """sha256 of the change-spec text with the Owner approval line removed.

    The approval token cannot cover the whole-file sha (the token lives inside
    the file), so it covers this approval-free digest instead; the full-file sha
    still identifies the spec for single-use consumption."""
    stripped = OWNER_APPROVAL_LINE_RE.sub("", text)
    return hashlib.sha256(stripped.encode("utf-8")).hexdigest()


def approval_token(secret_bytes, approval_sha, tuple_hash, date_str):
    """HMAC-SHA256 over (approval-free spec sha256 | tuple_hash | date) with the
    out-of-band owner secret. The change spec carries:
        Owner approval: <YYYY-MM-DD> <hex token>
    so a markdown line can no longer stand in for owner consent (round-3 CRITICAL)."""
    import hmac
    payload = f"{approval_sha}|{tuple_hash}|{date_str}".encode("utf-8")
    return hmac.new(secret_bytes, payload, hashlib.sha256).hexdigest()


def _load_owner_secret(secret_path):
    if not secret_path:
        return None, "owner secret not supplied (--owner-secret required to verify a change-spec approval)"
    p = Path(secret_path)
    if not p.is_file():
        return None, f"owner secret file missing: {secret_path}"
    data = p.read_bytes().strip()
    if not data:
        return None, "owner secret file is empty"
    return data, None


def _change_spec_violation(change_spec_path, prior_entries, registry_path, tuple_hash=None,
                           owner_secret_path=None):
    """Return a reason string when the change spec is invalid, else None."""
    p = Path(change_spec_path)
    if not p.is_file():
        return "change spec file missing"
    try:
        raw = p.read_bytes()
        text = raw.decode("utf-8", "replace")
    except OSError:
        return "change spec unreadable"
    spec_sha = hashlib.sha256(raw).hexdigest()
    if change_spec_used(spec_sha, registry_path):
        return "change spec already consumed by a prior run (single-use)"
    prior_dates = [e.get("date") for e in prior_entries if e.get("date")]
    latest_prior = max(prior_dates) if prior_dates else ""
    dates = DATE_RE.findall(text)
    if not dates:
        return "change spec has no date"
    if latest_prior and not any(d > latest_prior for d in dates):
        return f"change spec has no date strictly after the latest prior rejection ({latest_prior})"
    m = OWNER_APPROVAL_LINE_RE.search(text)
    if not m:
        return "change spec has no 'Owner approval:' line"
    value = m.group(1).strip()
    if value.lower() in _APPROVAL_NEGATIVE:
        return f"change spec owner approval is not affirmative ({value!r})"
    secret, err = _load_owner_secret(owner_secret_path)
    if err:
        return err
    am = re.match(r"^(\d{4}-\d{2}-\d{2})\s+([0-9a-fA-F]{64})$", value)
    if not am:
        return ("change spec owner approval must be '<YYYY-MM-DD> <hmac-sha256 hex>' "
                "(signed with the owner secret over approval_free_spec_sha256|tuple_hash|date)")
    approval_date, token = am.group(1), am.group(2).lower()
    if latest_prior and approval_date <= latest_prior:
        return f"change spec owner approval date {approval_date} is not strictly after the latest prior rejection ({latest_prior})"
    if not tuple_hash:
        return "change spec approval cannot be verified: tuple_hash missing"
    expected = approval_token(secret, approval_payload_sha(text), tuple_hash, approval_date)
    import hmac
    if not hmac.compare_digest(token, expected):
        return "change spec owner approval signature is invalid"
    refs = []
    for entry in prior_entries:
        vp = entry.get("verdict_path") or ""
        if vp:
            refs.append(Path(vp).name)
        if entry.get("tuple_hash"):
            refs.append(entry["tuple_hash"])
    if refs and not any(r and r in text for r in refs):
        return "change spec does not reference the prior verdict_path basename or tuple_hash"
    return None


def _decontam_violation(report, dataset_sha, dev_pool, test_pool):
    """Policy D gate checks (Helium ruling 2026-12-24). Fails closed on anything
    but a schema-v2 report whose blocking side is zero and whose pools are fresh."""
    if report.get("schema_version") != 2:
        return f"decontamination report schema_version {report.get('schema_version')!r} != 2 (Policy D required)"
    if report.get("errors"):
        return "decontamination report carries errors: " + "; ".join(str(e) for e in report["errors"][:3])
    if report.get("ok") is not True:
        return (f"decontamination report not CLEAN (ok={report.get('ok')!r}, "
                f"blocking={report.get('blocking_hits_total')!r})")
    if report.get("blocking_hits_total") != 0:
        return f"decontamination report has {report.get('blocking_hits_total')} blocking hit(s)"
    if report.get("blocking_hits"):
        return f"decontamination report carries blocking_hits ({len(report['blocking_hits'])})"
    bc = report.get("blocking_counts")
    if not isinstance(bc, dict) or any(bc.get(k) != 0 for k in ("exact_prompt", "exact_answer", "ngram", "pool_id")):
        return f"decontamination blocking_counts not all zero: {bc!r}"
    ic = report.get("informational_counts")
    if not isinstance(ic, dict) or not all(isinstance(ic.get(k), int) and ic.get(k) >= 0
                                           for k in ("identifier", "needle")):
        return f"decontamination informational_counts missing or malformed: {ic!r}"
    ib = report.get("identifier_by_type")
    if not isinstance(ib, dict) or not all(isinstance(ib.get(k), int) and ib.get(k) >= 0
                                           for k in ("cve", "cwe", "attack")):
        return f"decontamination identifier_by_type missing or malformed: {ib!r}"
    params = report.get("params") or {}
    if int(params.get("ngram", 0)) != 5:
        return f"decontamination report ngram={params.get('ngram')!r} != 5"
    try:
        nt = float(params.get("ngram_threshold", 0))
    except (TypeError, ValueError):
        nt = 0.0
    if not (0.0 < nt <= 0.8):
        return f"decontamination report ngram_threshold={nt!r} not in (0, 0.8]"
    if int(params.get("answer_min_chars", 999)) > 40:
        return f"decontamination answer_min_chars={params.get('answer_min_chars')!r} > 40"
    if int(params.get("needle_min_chars", 999)) > 4:
        return f"decontamination needle_min_chars={params.get('needle_min_chars')!r} > 4"
    reported_sha = report.get("dataset_sha256") or report.get("dataset_sha")
    if reported_sha != dataset_sha:
        return "decontamination report dataset_sha256 does not match dataset sha256"
    pools = report.get("pools") or []
    by_name = {str(p.get("name", "")).lower(): p for p in pools if isinstance(p, dict)}
    for label, pool in (("dev", dev_pool), ("test", test_pool)):
        if not pool:
            return f"{label} pool path not supplied (--{label}-pool required)"
        rec = by_name.get(label)
        if rec is None:
            return f"decontamination report does not include the {label} pool"
        if not int(rec.get("item_count") or 0):
            return f"decontamination report {label} pool is empty"
        cur = path_sha256(pool)
        if rec.get("sha256") != cur:
            return (f"decontamination report {label} pool sha256 is stale "
                    f"(report {rec.get('sha256')!r} != current {cur!r})")
    return None


def _dataset_strata(dataset_path):
    """Strata present in the dataset; a malformed row raises (fail closed)."""
    strata = set()
    with open(dataset_path, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                strata.add(str(json.loads(line).get("stratum")))
    return strata


def _mask_parity_violation(mask_path, parity_path, dataset_path, dataset_sha):
    """Round-2 MEDIUM: fresh, hash-bound, all-strata template-mask and
    render-parity reports are a pre-train gate prerequisite."""
    if not mask_path or not Path(mask_path).is_file():
        return "template-mask report missing (--template-mask-report required)"
    if not parity_path or not Path(parity_path).is_file():
        return "render-parity report missing (--render-parity-report required)"
    try:
        mask = json.loads(Path(mask_path).read_text(encoding="utf-8"))
    except Exception as exc:
        return f"template-mask report unreadable: {exc}"
    try:
        parity = json.loads(Path(parity_path).read_text(encoding="utf-8"))
    except Exception as exc:
        return f"render-parity report unreadable: {exc}"
    if mask.get("all_pass") is not True:
        return "template-mask report not all_pass"
    if parity.get("model") != mask.get("model"):
        return "render-parity report model differs from the template-mask report model"
    def _int_field(obj, key):
        try:
            return int(obj.get(key) or 0)
        except (TypeError, ValueError):
            return None

    mask_ps, parity_ps = _int_field(mask, "per_stratum"), _int_field(parity, "per_stratum")
    if mask_ps is None or parity_ps is None:
        return "template-mask/render-parity report per_stratum is not a number (malformed)"
    if mask_ps < 2 or parity_ps < 2:
        return "template-mask/render-parity reports must sample at least 2 rows per stratum"
    if not (parity.get("assistant_turn_suffix") or "").strip():
        return "render-parity report missing assistant_turn_suffix"
    if mask.get("dataset_sha256") != dataset_sha:
        return "template-mask report dataset_sha256 is stale"
    tmpl = mask.get("chat_template_sha256")
    if not tmpl:
        return "template-mask report missing chat_template_sha256"
    try:
        strata = _dataset_strata(dataset_path)
    except Exception as exc:
        return f"dataset unreadable for the strata check: {exc}"
    mask_rows = mask.get("results") or []
    if not mask_rows:
        return "template-mask report has no rows"
    mask_covered = {str(r.get("stratum")) for r in mask_rows}
    missing = sorted(strata - mask_covered)
    if missing:
        return "template-mask report misses stratum/strata: " + ", ".join(missing)
    bad_mask = [r.get("index") for r in mask_rows
                if not (r.get("prefix_ok") and r.get("suffix_ok"))]
    if bad_mask:
        return f"template-mask rows failed: {bad_mask[:5]}"
    if parity.get("status") != "pass":
        return f"render-parity report status is {parity.get('status')!r} (not pass)"
    if parity.get("dataset_sha256") != dataset_sha:
        return "render-parity report dataset_sha256 is stale"
    if parity.get("chat_template_sha256") != tmpl:
        return "render-parity report chat_template_sha256 differs from the template-mask report"
    rows = parity.get("results") or []
    if not rows:
        return "render-parity report has no rows"
    missing_p = sorted(strata - {str(r.get("stratum")) for r in rows})
    if missing_p:
        return "render-parity report misses stratum/strata: " + ", ".join(missing_p)
    bad = [r.get("index") for r in rows
           if not (r.get("raw_equal") and (r.get("full_raw_equal") or r.get("full_close_equal")))]
    if bad:
        return f"render-parity rows not equal: {bad[:5]}"
    return None


def _active_bypass(args, tuple_hash=None):
    """Return (active_entries, error_string). A ledger/verification failure
    fails closed AND is surfaced in the report (round-3 HIGH)."""
    try:
        from bypasses import check as _bypass_check
    except ImportError:
        from ops.bypasses import check as _bypass_check
    bpath = getattr(args, "bypasses", None) or default_bypasses_path()
    secret = getattr(args, "bypass_secret", None)
    try:
        active = _bypass_check("pre_train_gate", date.today().isoformat(),
                               path=bpath, secret_path=secret, subject=tuple_hash)
    except Exception as exc:
        return [], f"bypass ledger rejected: {exc!r}"
    return active, None


def evaluate(args):
    report = {"decision": "DENY", "tuple_hash": None, "reason": "", "checks": {}}
    # (0) registry must exist (fail closed on a missing/deleted registry)
    registry_path = getattr(args, "registry", None) or default_registry_path()
    rp = Path(registry_path)
    if not rp.is_file():
        report["reason"] = f"registry missing or unreadable: {registry_path}"
        return False, report
    try:
        entries = load_registry(str(rp))
    except Exception as exc:
        report["reason"] = f"registry unreadable: {exc}"
        return False, report
    if not entries:
        report["reason"] = ("registry is empty (0 entries): refusing to run without a lineage "
                            "record (seed a GENESIS entry with ops/registry.py write_genesis)")
        return False, report

    # base model hash: computed from the file; --base-sha must agree if given
    base_model = getattr(args, "base_model", None)
    if not base_model:
        report["reason"] = "base model file required to verify base_sha (--base-model)"
        return False, report
    try:
        base_sha = path_sha256(base_model)
    except OSError as exc:
        report["reason"] = f"base model unreadable: {exc}"
        return False, report
    claimed = getattr(args, "base_sha", None)
    if claimed and claimed != base_sha:
        report["reason"] = f"base_sha {claimed} does not match the base model file hash {base_sha}"
        return False, report
    report["checks"]["base_sha"] = base_sha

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
        serving_hash, _serving_detail = serving_hash_for(args.serving, preset=getattr(args, "preset", None))
    except Exception as exc:
        report["reason"] = f"hyperparams/serving unreadable: {exc}"
        return False, report
    report["checks"]["hyperparams_hash"] = hyperparams_hash
    report["checks"]["serving_hash"] = serving_hash
    report["checks"]["hyperparams"] = hyperparams
    tuple_hash = compute_tuple_hash(base_sha, dataset_sha, script_sha, hyperparams_hash, serving_hash)
    report["tuple_hash"] = tuple_hash

    # (a) retried tuple / rejected lineage requires a valid change spec; an
    # active signed owner bypass may override ONLY this denial.
    prior = [
        e for e in entries
        if e.get("tuple_hash") == tuple_hash
        or (e.get("verdict") in ("REJECTED", "NO_CHANGE")
            and (e.get("base_sha") == base_sha or e.get("dataset_sha") == dataset_sha))
    ]
    report["checks"]["prior_entries"] = len(prior)
    report["checks"]["change_spec_sha256"] = None
    if prior:
        violation = None
        if not getattr(args, "change_spec", None):
            violation = "no --change-spec supplied"
        else:
            violation = _change_spec_violation(args.change_spec, prior, str(rp),
                                               tuple_hash=tuple_hash,
                                               owner_secret_path=getattr(args, "owner_secret", None))
        if violation:
            active, bypass_err = _active_bypass(args, tuple_hash)
            if bypass_err:
                report["checks"]["bypass_ledger_error"] = bypass_err
            report["checks"]["active_bypasses"] = [b.get("id") for b in active]
            if active:
                report["checks"]["bypass_used"] = active[0].get("id")
                report["checks"]["bypass_used_entry_hash"] = active[0].get("entry_hash")
            else:
                report["reason"] = f"{DENY_RETRY_REASON} ({violation})"
                return False, report
        else:
            report["checks"]["change_spec"] = str(args.change_spec)
            # single-use contract: the gate reports the consumed spec hash; the
            # CALLER (scripts/train_qwen35_v2.py) persists it as
            # change_spec_sha256 on the registry entry it appends on start,
            # which is what makes the spec single-use on the next evaluate().
            report["checks"]["change_spec_sha256"] = hashlib.sha256(
                Path(args.change_spec).read_bytes()).hexdigest()

    # (b) dataset contract
    config = getattr(args, "contract_config", None) or default_contract_config()
    try:
        ok, dataset_report = _validate_dataset(args.dataset, config,
                                               holdout_path=getattr(args, "holdout", None),
                                               battery_config=getattr(args, "battery_config", None))
    except Exception as exc:
        report["reason"] = f"dataset contract check error: {exc}"
        return False, report
    report["checks"]["dataset_contract"] = dataset_report
    if not ok:
        report["reason"] = "dataset contract validation failed"
        return False, report

    # (c) fresh decontamination report covering dev AND test pools at current sha
    dec_path = getattr(args, "decontamination_report", None)
    if not dec_path or not Path(dec_path).is_file():
        report["reason"] = "decontamination report missing"
        return False, report
    try:
        decontam = json.loads(Path(dec_path).read_text(encoding="utf-8"))
    except Exception as exc:
        report["reason"] = f"decontamination report unreadable: {exc}"
        return False, report
    report["checks"]["decontamination_report"] = str(dec_path)
    try:
        dv = _decontam_violation(decontam, dataset_sha, getattr(args, "dev_pool", None),
                                 getattr(args, "test_pool", None))
    except Exception as exc:  # malformed report fields fail closed, never crash
        dv = f"decontamination report malformed: {exc!r}"
    if dv:
        report["reason"] = dv
        return False, report

    # (d) fresh, hash-bound, all-strata template-mask and render-parity reports
    try:
        mv = _mask_parity_violation(getattr(args, "template_mask_report", None),
                                    getattr(args, "render_parity_report", None),
                                    args.dataset, dataset_sha)
    except Exception as exc:  # malformed report fields fail closed, never crash
        mv = f"template-mask/render-parity report malformed: {exc!r}"
    if mv:
        report["reason"] = mv
        return False, report
    report["checks"]["template_mask_report"] = str(getattr(args, "template_mask_report"))
    report["checks"]["render_parity_report"] = str(getattr(args, "render_parity_report"))

    report["decision"] = "ALLOW"
    report["reason"] = "all gate checks passed"
    return True, report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Pre-training gate (fail-closed).")
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--base-sha", default=None)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--holdout", default=None)
    parser.add_argument("--script", required=True)
    parser.add_argument("--hyperparams", required=True)
    parser.add_argument("--serving", required=True)
    parser.add_argument("--preset", default=None)
    parser.add_argument("--registry", default=None)
    parser.add_argument("--change-spec", default=None)
    parser.add_argument("--decontamination-report", required=True)
    parser.add_argument("--dev-pool", required=True)
    parser.add_argument("--test-pool", required=True)
    parser.add_argument("--contract-config", default=None)
    parser.add_argument("--battery-config", default=None)
    parser.add_argument("--bypasses", default=None)
    parser.add_argument("--bypass-secret", default=None)
    parser.add_argument("--template-mask-report", default=None)
    parser.add_argument("--render-parity-report", default=None)
    parser.add_argument("--owner-secret", default=None,
                        help="owner secret file for the signed change-spec approval")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    if args.registry is None:
        args.registry = str(default_registry_path())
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
