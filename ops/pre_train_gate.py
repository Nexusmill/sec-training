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

try:  # imported as ops.pre_train_gate (the normal path for tests and scripts)
    from ops import signing as _signing
    from ops.validate_dataset import validate as _validate_dataset
    from ops.registry import (change_spec_used, compute_tuple_hash, hash_json, load_registry,
                              verify_anchor)
except ImportError:  # run with ops/ on sys.path
    import signing as _signing
    from validate_dataset import validate as _validate_dataset
    from registry import (change_spec_used, compute_tuple_hash, hash_json, load_registry,
                          verify_anchor)

DENY_RETRY_REASON = "rejected tuple/lineage retried without a dated post-reject change spec"
DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
OWNER_APPROVAL_RE = re.compile(r"(?im)^[ \t]*[\*_#>\-]*[ \t]*owner approval[ \t]*[\*_]*[ \t]*:")
OWNER_APPROVAL_LINE_RE = re.compile(r"(?im)^[ \t]*[\*_#>\-]*[ \t]*owner approval[ \t]*[\*_]*[ \t]*:[ \t]*(.*)$")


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


# Tests point this at a temp ledger; the CLI has NO --bypasses override.
BYPASSES_PATH = None

# Tests point this at a temp registry; the CLI has NO --registry override.
REGISTRY_PATH = None
# Tests point this at a temp git repo root holding HEAD trust roots.
TRUST_ROOT = None


def default_registry_path():
    return repo_root() / "experiments" / "registry.jsonl"


def _is_hex64(v):
    return isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v.lower())


def _valid_anchor_dict(d):
    if not isinstance(d, dict):
        return False
    c = d.get("count")
    if isinstance(c, bool) or not isinstance(c, int) or c < 1:
        return False
    return _is_hex64(d.get("head"))


def _pinned_registry_anchor():
    """Out-of-band trusted anchor from git HEAD: the committed
    experiments/registry.jsonl.head, else derived from the committed registry's
    last chained entry. Returns a dict {"count", "head"} or None on any git
    failure / missing or empty committed registry (the gate then fails closed;
    no bootstrap fail-open path)."""
    import subprocess
    root = str(repo_root())
    try:
        head_ok = subprocess.run(["git", "-C", root, "rev-parse", "--verify", "HEAD"],
                                 capture_output=True, text=True, timeout=15)
        if head_ok.returncode != 0:
            return None
        r = subprocess.run(["git", "-C", root, "show",
                            "HEAD:experiments/registry.jsonl.head"],
                           capture_output=True, text=True, timeout=15)
        if r.returncode == 0 and r.stdout.strip():
            data = json.loads(r.stdout)
            if _valid_anchor_dict(data):
                return {"count": data["count"], "head": data["head"].lower()}
            return None
        if r.returncode == 0:
            return None
        r2 = subprocess.run(["git", "-C", root, "show",
                             "HEAD:experiments/registry.jsonl"],
                            capture_output=True, text=True, timeout=15)
        if r2.returncode != 0:
            return None
        lines = [json.loads(l) for l in r2.stdout.splitlines() if l.strip()]
        if not lines:
            return None
        if _is_hex64(lines[-1].get("entry_hash")) and len(lines) >= 1:
            return {"count": len(lines), "head": lines[-1]["entry_hash"].lower()}
        if not lines[-1].get("entry_hash"):
            # pre-chain legacy registry at HEAD: derive the deterministic chain
            # the migration produces, so the pinned head still anchors history
            prev = "GENESIS"
            for entry in lines:
                entry = dict(entry)
                entry.pop("entry_hash", None)
                entry["prev_hash"] = prev
                entry["entry_hash"] = hash_json(
                    {k: v for k, v in entry.items() if k != "entry_hash"})
                prev = entry["entry_hash"]
            return {"count": len(lines), "head": prev}
        if _is_hex64(lines[-1].get("entry_hash")):
            return {"count": len(lines), "head": lines[-1]["entry_hash"].lower()}
        return None
    except Exception:
        return None


REQUIRED_HYPERPARAMS = ("lr", "epochs", "batch", "maxlen", "seed")


def _finite_number(value, name):
    import math
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"hyperparam {name} must be a number, got {value!r}")
    if not math.isfinite(float(value)):
        raise ValueError(f"hyperparam {name} must be finite, got {value!r}")
    return float(value)


def _positive_int(value, name, minimum=1):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"hyperparam {name} must be an integer, got {value!r}")
    if value < minimum:
        raise ValueError(f"hyperparam {name} must be >= {minimum}, got {value!r}")
    return value


def validate_hyperparams(hp):
    """Required keys present AND in a sane positive range; returns hp or raises
    ValueError (the trainer turns it into a clean config error before the gate)."""
    if not isinstance(hp, dict):
        raise ValueError("hyperparams must be a JSON object")
    missing = [k for k in REQUIRED_HYPERPARAMS if k not in hp]
    if missing:
        raise ValueError("hyperparams missing required key(s): " + ", ".join(missing))
    lr = _finite_number(hp["lr"], "lr")
    if lr <= 0:
        raise ValueError(f"hyperparam lr must be > 0, got {hp['lr']!r}")
    _positive_int(hp["epochs"], "epochs", 1)
    _positive_int(hp["batch"], "batch", 1)
    _positive_int(hp["maxlen"], "maxlen", 1)
    _positive_int(hp["seed"], "seed", 0)
    if "max_steps" in hp:
        _positive_int(hp["max_steps"], "max_steps", 0)
    if "merge" in hp and not isinstance(hp["merge"], bool):
        raise ValueError(f"hyperparam merge must be a boolean, got {hp['merge']!r}")
    for key in ("eval_every", "eval_batch", "patience", "lora_r", "lora_alpha"):
        if key in hp:
            _positive_int(hp[key], key, 1)
    for key in ("min_lr_ratio", "lora_dropout", "clip_grad_norm"):
        if key in hp:
            _finite_number(hp[key], key)
    if "clip_grad_norm" in hp and float(hp["clip_grad_norm"]) < 0:
        raise ValueError(f"hyperparam clip_grad_norm must be >= 0, got {hp['clip_grad_norm']!r}")
    if "min_lr_ratio" in hp and not (0 <= float(hp["min_lr_ratio"]) <= 1):
        raise ValueError(f"hyperparam min_lr_ratio must be in [0, 1], got {hp['min_lr_ratio']!r}")
    if "lora_dropout" in hp and not (0 <= float(hp["lora_dropout"]) <= 1):
        raise ValueError(f"hyperparam lora_dropout must be in [0, 1], got {hp['lora_dropout']!r}")
    curriculum = hp.get("curriculum", "random")
    if curriculum not in ("random", "kg"):
        raise ValueError(f"hyperparam curriculum must be 'random' or 'kg', got {curriculum!r}")
    if "curriculum_buckets" in hp:
        _positive_int(hp["curriculum_buckets"], "curriculum_buckets", 1)
    if "kg_hub_count" in hp:
        _positive_int(hp["kg_hub_count"], "kg_hub_count", 1)
    kg_align_weight = _finite_number(hp["kg_align_weight"], "kg_align_weight") if "kg_align_weight" in hp else 0.0
    if kg_align_weight < 0:
        raise ValueError(f"hyperparam kg_align_weight must be >= 0, got {kg_align_weight!r}")
    if curriculum == "kg" or kg_align_weight > 0:
        mpath = hp.get("kg_manifest")
        msha = hp.get("kg_manifest_sha256")
        if not isinstance(mpath, str) or not mpath.strip():
            raise ValueError("hyperparam kg_manifest (non-empty path string) is required for KG curriculum/alignment")
        if (not isinstance(msha, str) or len(msha) != 64
                or any(c not in "0123456789abcdef" for c in msha)):
            raise ValueError("hyperparam kg_manifest_sha256 must be 64 lowercase hex chars for KG curriculum/alignment")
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


def approval_message(approval_sha, tuple_hash, date_str):
    """The exact bytes the owner signs (Ed25519, pinned public key) for a
    change-spec approval: change-spec|<approval-free sha>|<tuple_hash>|<date>."""
    return f"change-spec|{approval_sha}|{tuple_hash}|{date_str}".encode("utf-8")


def _change_spec_violation(change_spec_path, prior_entries, registry_path, tuple_hash=None):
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
    matches = list(OWNER_APPROVAL_LINE_RE.finditer(text))
    if not matches:
        return "change spec has no 'Owner approval:' line"
    if len(matches) > 1:
        return "change spec has more than one 'Owner approval:' line (ambiguous approval; refuse)"
    value = matches[0].group(1).strip()
    if value.lower() in _APPROVAL_NEGATIVE:
        return f"change spec owner approval is not affirmative ({value!r})"
    am = re.match(r"^(\d{4}-\d{2}-\d{2})\s+([0-9a-fA-F]{128})$", value)
    if not am:
        return ("change spec owner approval must be '<YYYY-MM-DD> <ed25519 signature hex>' "
                "(signed by the owner key over change-spec|approval_free_sha256|tuple_hash|date)")
    approval_date, signature = am.group(1), am.group(2).lower()
    try:
        parsed_date = date.fromisoformat(approval_date)
    except ValueError:
        return f"change spec owner approval date is not a valid calendar date ({approval_date!r})"
    if latest_prior:
        try:
            latest_parsed = date.fromisoformat(str(latest_prior)[:10])
        except ValueError:
            latest_parsed = None
        if latest_parsed is not None and parsed_date <= latest_parsed:
            return f"change spec owner approval date {approval_date} is not strictly after the latest prior rejection ({latest_prior})"
    if parsed_date > date.today():
        return f"change spec owner approval date {approval_date} is in the future"
    if not tuple_hash:
        return "change spec approval cannot be verified: tuple_hash missing"
    message = approval_message(approval_payload_sha(text), tuple_hash, approval_date)
    if not _signing.verify(message, signature):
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


def _mask_parity_violation(mask_path, parity_path, dataset_path, dataset_sha, preset=None):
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
    mask_model, parity_model = mask.get("model"), parity.get("model")
    if not isinstance(mask_model, str) or not mask_model.strip():
        return "template-mask report model is missing or empty"
    if not isinstance(parity_model, str) or not parity_model.strip():
        return "render-parity report model is missing or empty"
    if parity_model != mask_model:
        return "render-parity report model differs from the template-mask report model"
    server_model = parity.get("server_model")
    if not isinstance(server_model, str) or len(server_model.strip()) < 3 or server_model.strip().lower() == "x":
        return f"render-parity report server_model is missing or not a real model id ({server_model!r})"
    if not isinstance(preset, str) or not preset.strip():
        return "preset is required (--preset must be supplied and bound to server_model)"
    if server_model.strip() != preset.strip():
        return (f"render-parity report server_model {server_model!r} does not match "
                f"--preset {preset!r}")
    if isinstance(mask.get("per_stratum"), bool) or isinstance(parity.get("per_stratum"), bool):
        return "template-mask/render-parity report per_stratum must be an integer, not a boolean"
    if not isinstance(mask.get("per_stratum"), int) or not isinstance(parity.get("per_stratum"), int):
        return "template-mask/render-parity report per_stratum is not an integer (malformed)"
    mask_ps, parity_ps = mask.get("per_stratum"), parity.get("per_stratum")
    if mask_ps < 2 or parity_ps < 2:
        return "template-mask/render-parity reports must sample at least 2 rows per stratum"
    suffix = parity.get("assistant_turn_suffix")
    if not isinstance(suffix, str) or not re.match(r"^<\|[A-Za-z0-9_]+\|>\n?$", suffix):
        return f"render-parity report assistant_turn_suffix is not a template end-of-turn token ({suffix!r})"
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
    bpath = BYPASSES_PATH or str(default_bypasses_path())
    try:
        active = _bypass_check("pre_train_gate", date.today().isoformat(),
                               path=bpath, subject=tuple_hash)
    except Exception as exc:
        return [], f"bypass ledger rejected: {exc!r}"
    return active, None



def verified_sft_receipts_check(dataset_path, dataset_cfg, policy, receipts_path):
    """Verify Phase 1 receipts for phase='verified_sft' datasets (fail-closed -> (ok, reason)).

    Binds receipts cryptographically to the exact dataset file sha256 and license manifest sha256
    via fields inside the Ed25519-signed reexecution audit payload (never trusts unsigned receipt
    JSON alone to bind evidence), and requires explicit non-empty teacher_kind provenance.
    """
    try:
        from ops import reexec_audit as _ra, ingest_license_gate as _ilg
    except ImportError:
        import reexec_audit as _ra
        import ingest_license_gate as _ilg
    try:
        if not receipts_path:
            return False, "phase1 receipts missing for verified_sft dataset"
        rec = json.loads(Path(receipts_path).read_text(encoding="utf-8"))
        if not isinstance(rec, dict):
            return False, "phase1 receipts JSON must be an object"
        min_vt = int(policy["min_verified_traces"])
        mtr = dataset_cfg.get("min_train_rows")
        if isinstance(mtr, bool) or not isinstance(mtr, int) or mtr < min_vt:
            return False, f"contract min_train_rows {mtr!r} below policy min_verified_traces {min_vt}"
        ds_bytes = Path(dataset_path).read_bytes()
        ds_sha = hashlib.sha256(ds_bytes).hexdigest()
        nrows = sum(1 for l in ds_bytes.decode("utf-8").splitlines() if l.strip())
        if nrows < min_vt:
            return False, f"dataset row count {nrows} below min_verified_traces {min_vt}"
        rec_ds_sha = rec.get("dataset_sha256")
        if not _is_hex64(rec_ds_sha) or rec_ds_sha.lower() != ds_sha:
            return False, f"receipts dataset_sha256 {rec_ds_sha!r} does not match gated dataset sha256 {ds_sha}"
        lp = rec.get("license_manifest_path")
        if not lp or not Path(lp).is_file():
            return False, "license_manifest_path missing or unreadable"
        lm_bytes = Path(lp).read_bytes()
        lm_sha = hashlib.sha256(lm_bytes).hexdigest()
        teacher_kind = rec.get("teacher_kind")
        if not isinstance(teacher_kind, str) or not teacher_kind.strip():
            return False, f"teacher_kind missing or invalid ({teacher_kind!r}) — explicit provenance required (fail closed)"
        teacher_kind = teacher_kind.strip()
        ap = rec.get("reexec_audit_path")
        aok, aprobs = _ra.verify_audit_report_file(
            ap or "", policy, expected_dataset_sha256=ds_sha, expected_license_manifest_sha256=lm_sha,
            expected_teacher_kind=teacher_kind)
        if not aok:
            return False, "reexec audit report failed verification (dataset/license/teacher binding or signature): " + "; ".join(aprobs[:3])
        lok, lrep = _ilg.evaluate_manifest(lm_bytes, policy_path=policy.get("license_policy_path"), scope="train")
        if lrep.get("manifest_sha256") != lm_sha:
            return False, f"license evaluation consumed sha {lrep.get('manifest_sha256')!r} != bound manifest sha {lm_sha}"
        if not lok:
            return False, f"license manifest failed ingest_license_gate ({len(lrep.get('problems', []))} problems)"
        if teacher_kind != "local_open_weight":
            cp = rec.get("legal_clearance_path")
            if not cp or not Path(cp).is_file():
                return False, "non-local teacher lacks legal_clearance_path file"
            cdoc = json.loads(Path(cp).read_text(encoding="utf-8"))
            if not isinstance(cdoc, dict) or cdoc.get("permitted_for_training") is not True:
                return False, "legal clearance JSON invalid or permitted_for_training not true"
            pl = {k: v for k, v in cdoc.items() if k != "signature"}
            if not _signing.verify(_signing.canonical_record_bytes(pl), cdoc.get("signature")):
                return False, "legal clearance Ed25519 signature invalid"
    except Exception as exc:
        return False, f"phase1 receipt verification error (fail closed): {exc}"
    return True, None


def evaluate(args):
    report = {"decision": "DENY", "tuple_hash": None, "reason": "", "checks": {}}
    try:
        _signing.require_out_of_band_fingerprint(root=TRUST_ROOT)
    except ValueError as exc:
        report["reason"] = f"out-of-band owner key fingerprint check failed: {exc}"
        return False, report
    if not isinstance(getattr(args, "preset", None), str) or not args.preset.strip():
        report["reason"] = "preset is required (--preset must be supplied and bound to server_model)"
        return False, report
    # (0) registry must exist (fail closed on a missing/deleted registry)
    registry_path = REGISTRY_PATH or default_registry_path()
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
    # history integrity: the registry is a hash chain and its head/count anchor
    # must agree; ALWAYS verify against the git-HEAD pinned anchor so wiping
    # the registry or pointing at a temp file cannot erase rejections.
    _pinned = _pinned_registry_anchor()
    if _pinned is None:
        report["reason"] = ("registry history integrity check failed: pinned anchor from git HEAD "
                            "is unavailable (fail closed)")
        return False, report
    _anchor_err = verify_anchor(str(rp), required=True, pinned=_pinned)
    if _anchor_err:
        report["reason"] = f"registry history integrity check failed: {_anchor_err}"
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
                                               tuple_hash=tuple_hash)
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
        _head_bytes = _signing.verify_file_matches_head("spec/dataset_contract.json", path=config, root=TRUST_ROOT)
        _cfg = json.loads(_head_bytes.decode("utf-8"))
    except (ValueError, OSError) as exc:
        report["reason"] = f"dataset contract trust-root check failed: {exc}"
        return False, report
    if not isinstance(_cfg, dict):
        report["reason"] = "dataset contract JSON must be an object (fail closed)"
        return False, report
    # (b2) phase0 HEAD-verified dataset policy: dataset_v4 freeze and verified_sft Phase 1 receipts
    try:
        _pol_raw = _signing.verify_file_matches_head("spec/phase0_dataset_policy.json", root=TRUST_ROOT)
        _pol = json.loads(_pol_raw.decode("utf-8"))
        if not isinstance(_pol, dict):
            raise ValueError("phase0 policy is not a JSON object")
    except Exception as exc:
        report["reason"] = f"phase0 dataset policy trust-root check failed (fail closed): {exc}"
        return False, report
    if _pol.get("dataset_v4_frozen") is True and dataset_sha == _pol.get("dataset_v4_train_sha256"):
        report["reason"] = "dataset_v4 is frozen against LoRA sweeps by HEAD-pinned phase0_dataset_policy"
        return False, report
    _vphase = _pol.get("verified_sft_phase_name") or "verified_sft"
    if _cfg.get("phase") == _vphase:
        _rok, _rwhy = verified_sft_receipts_check(
            args.dataset, _cfg, _pol, getattr(args, "phase1_receipts", None))
        if not _rok:
            report["reason"] = f"phase1 receipts check failed: {_rwhy}"
            return False, report
    _want_pool = str(_cfg.get("test_pool_sha256") or "").strip().lower()
    _tp = getattr(args, "test_pool", None)
    if not _is_hex64(_want_pool) or not _tp or not Path(_tp).is_file():
        report["reason"] = ("contract test_pool_sha256 invalid or --test-pool missing (fail closed)")
        return False, report
    try:
        _got_pool = path_sha256(_tp)
    except OSError as exc:
        report["reason"] = f"--test-pool unreadable (fail closed): {exc}"
        return False, report
    if _got_pool != _want_pool:
        report["reason"] = f"--test-pool sha256 {_got_pool} does not match contract test_pool_sha256 {_want_pool}"
        return False, report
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
                                    args.dataset, dataset_sha,
                                    preset=getattr(args, "preset", None))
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

def review_accept_owner_approval(record_path, artifact_path, provenance_path,
                                contract_artifact_sha256, now=None):
    """Review-intake acceptance validator: owner signature/hash bindings AND open `exp` review window.

    Per spec v1.2.4 `exp` bounds ONLY review acceptance, not historical dataset build/verify.
    Dataset build paths (build_mix_v4, validate_dataset) intentionally do NOT call this; this is
    the production review-intake validator for registering a new approval sha during review.
    Calls signing.approval_review_window_open (real enforcement, not dead code)."""
    rb = Path(record_path).read_bytes()
    ab = Path(artifact_path).read_bytes()
    pb = Path(provenance_path).read_bytes()
    rec = _signing.verify_curated_refusals_approval(rb, ab, pb, contract_artifact_sha256)
    if not _signing.approval_review_window_open(rec, now=now):
        raise ValueError(f"owner approval review window closed (exp={rec.get('exp')!r})")
    return rec


def main(argv=None):
    argv_list = list(argv) if argv is not None else sys.argv[1:]
    if "--review-accept-approval" in argv_list:
        ip = argparse.ArgumentParser(prog="pre_train_gate.py --review-accept-approval")
        ip.add_argument("--review-accept-approval", required=True)
        ip.add_argument("--approval-artifact", required=True)
        ip.add_argument("--approval-provenance", required=True)
        ip.add_argument("--approval-contract-sha", required=True)
        ia = ip.parse_args(argv_list)
        try:
            review_accept_owner_approval(ia.review_accept_approval, ia.approval_artifact,
                                         ia.approval_provenance, ia.approval_contract_sha, now=None)
        except Exception as exc:
            print("APPROVAL REVIEW DENY: " + str(exc), flush=True)
            return 1
        print("APPROVAL REVIEW ACCEPT", flush=True)
        return 0
    parser = argparse.ArgumentParser(description="Pre-training gate (fail-closed).")
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--base-sha", default=None)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--holdout", default=None)
    parser.add_argument("--script", required=True)
    parser.add_argument("--hyperparams", required=True)
    parser.add_argument("--serving", required=True)
    parser.add_argument("--preset", required=True)
    parser.add_argument("--change-spec", default=None)
    parser.add_argument("--decontamination-report", required=True)
    parser.add_argument("--dev-pool", required=True)
    parser.add_argument("--test-pool", required=True)
    parser.add_argument("--contract-config", default=None)
    parser.add_argument("--phase1-receipts", default=None)
    parser.add_argument("--battery-config", default=None)
    parser.add_argument("--template-mask-report", default=None)
    parser.add_argument("--render-parity-report", default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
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
