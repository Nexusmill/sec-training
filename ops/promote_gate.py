#!/usr/bin/env python3
"""Post-training promotion gate (round-4 hardened).

Every passing artifact must BIND to the trained tuple and to each other; no
artifact is trusted on a bare `pass: true`.

  registry   latest entry for the tuple exists, is PENDING, carries real
             lineage, and is not a smoke run (max_steps == 0)
  verdict    verdict == IMPROVED, replicated is True, no legacy/invalid reasons,
             every guardrail is literal True, verdict.tuple_hash == tuple, and a
             candidate model sha is present (artifact_hash)
  serving    pass is True, model_sha256 == candidate model sha,
             models_ini_sha256 present, min_completion_tokens >= 1 and met
  fidelity   pass is True, model_sha256 == candidate model sha
  provenance verify_envelope OK; exact_run_config_match is True; not
             HISTORICAL_RECONSTRUCTED; base/dataset/script/hyperparams hashes and
             the q8 sha and models_ini sha/preset match the registry and reports
  portability one artifact per target with pass True and model_sha256 == the
             candidate sha, or an ACTIVE signed bypass bound to this tuple
             (checked at today's date with subject=tuple_hash)

The registry append copies bypass_used / bypass_used_entry_hash; an unknown or
sentinel tuple appends nothing.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ops"))
try:
    from ops import bypasses as bypasses_mod
    from ops import provenance as provenance_mod
    from ops import registry as registry_mod
except ImportError:
    import bypasses as bypasses_mod
    import provenance as provenance_mod
    import registry as registry_mod

PORTABILITY_TARGETS = ("rocm", "intel-arc", "basalt", "strata")
# Tests point this at a temp ledger; the CLI has NO --bypasses override.
BYPASSES_PATH = None


def _load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _norm_sha(value):
    """Accept 'sha256:<hex>' or bare hex; returns lowercase hex or None."""
    if not isinstance(value, str):
        return None
    v = value.strip().lower()
    if v.startswith("sha256:"):
        v = v[len("sha256:"):]
    if len(v) >= 16 and all(c in "0123456789abcdef" for c in v):
        return v
    return None


def _tuple_known(tuple_hash, registry_path):
    """The tuple's LATEST registry entry must be a PENDING, non-smoke record
    with real lineage. Returns (entry, reason)."""
    if tuple_hash == "0" * 64:
        return None, "all-zero tuple_hash is the GENESIS sentinel, not a trained tuple"
    try:
        entry = registry_mod.latest_for_tuple(tuple_hash, registry_path)
    except Exception as exc:
        return None, f"registry unreadable: {exc!r}"
    if entry is None:
        return None, f"tuple_hash {tuple_hash[:12]}... has no registry entry (recorded at training start)"
    if entry.get("verdict") == "GENESIS":
        return None, "GENESIS sentinel row is not a trained tuple"
    if entry.get("verdict") != "PENDING":
        return None, f"latest registry verdict for the tuple is {entry.get('verdict')!r} (promotion needs PENDING)"
    missing = [f for f in ("base_sha", "dataset_sha", "script_sha", "hyperparams_hash", "serving_hash")
               if not entry.get(f) or entry.get(f) == "unknown"]
    if missing:
        return None, "registry entry for the tuple is missing lineage field(s): " + ", ".join(missing)
    if int(entry.get("max_steps") or 0) > 0 or entry.get("smoke") is True:
        return None, "tuple is a smoke run (max_steps > 0): not promotion-eligible"
    return entry, None


def check_verdict(v, tuple_hash):
    reasons = []
    if v.get("verdict") != "IMPROVED":
        reasons.append(f"verdict is {v.get('verdict')!r}, not IMPROVED")
    if v.get("replicated") is not True:
        reasons.append("verdict is not replicated (replicated must be literal True)")
    if v.get("legacy_missing_config_hash") or v.get("legacy_unverified"):
        reasons.append("verdict comes from a legacy (pre-config_hash) comparison")
    if v.get("invalid_reasons"):
        reasons.append(f"verdict carries invalid_reasons: {v['invalid_reasons'][:2]}")
    if v.get("tuple_hash") != tuple_hash:
        reasons.append(f"verdict tuple_hash {v.get('tuple_hash')!r} does not match --tuple-hash")
    guard = v.get("guardrails")
    if not isinstance(guard, dict) or not guard:
        reasons.append("verdict carries no guardrails object")
    else:
        for key, ok in guard.items():
            if ok is not True:
                reasons.append(f"guardrail not passing: {key}={ok!r}")
    return reasons


def check_serving(s, model_sha):
    reasons = []
    if s.get("pass") is not True:
        reasons.append(f"serving gate pass={s.get('pass')!r}: {s.get('reasons')}")
    if _norm_sha(s.get("model_sha256")) != model_sha:
        reasons.append("serving gate model_sha256 does not match the verdict's candidate artifact_hash")
    if not _norm_sha(s.get("models_ini_sha256")):
        reasons.append("serving gate report lacks models_ini_sha256")
    mct = s.get("min_completion_tokens")
    if isinstance(mct, bool) or not isinstance(mct, int) or mct < 1:
        reasons.append("serving gate report lacks a positive integer min_completion_tokens")
    else:
        got = (s.get("measurement") or {}).get("completion_tokens")
        if isinstance(got, bool) or not isinstance(got, int) or got < mct:
            reasons.append(f"serving measurement completion_tokens={got!r} below min_completion_tokens={mct}")
    return reasons


def check_fidelity(e, model_sha):
    reasons = []
    if e.get("pass") is not True:
        reasons.append(f"export fidelity pass={e.get('pass')!r}: {e.get('reasons')}")
    if _norm_sha(e.get("model_sha256")) != model_sha:
        reasons.append("export fidelity model_sha256 does not match the verdict's candidate artifact_hash")
    return reasons


def check_provenance(env, entry, model_sha, serving):
    reasons = []
    try:
        ok, why = provenance_mod.verify_envelope(env)
    except Exception as exc:
        return [f"provenance envelope unreadable: {exc!r}"]
    if not ok:
        reasons.append(f"provenance verify failed: {why[:3]}")
    if env.get("exact_run_config_match") is not True:
        reasons.append("provenance exact_run_config_match is not True (reconstructed envelope cannot promote)")
    if str(env.get("lineage_status") or "").upper() == "HISTORICAL_RECONSTRUCTED":
        reasons.append("provenance lineage_status is HISTORICAL_RECONSTRUCTED")
    for key, field in (("base", "base_sha"), ("dataset", "dataset_sha"), ("script", "script_sha")):
        blob = env.get(key) or {}
        if _norm_sha(blob.get("sha256")) != _norm_sha(entry.get(field)):
            reasons.append(f"provenance {key}.sha256 does not match the registry {field}")
    if env.get("hyperparams_hash") != entry.get("hyperparams_hash"):
        reasons.append("provenance hyperparams_hash does not match the registry hyperparams_hash")
    q8 = env.get("q8") or {}
    if _norm_sha(q8.get("sha256")) != model_sha:
        reasons.append("provenance q8.sha256 does not match the verdict's candidate artifact_hash")
    mi = env.get("models_ini") or {}
    if _norm_sha(mi.get("sha256")) != _norm_sha(serving.get("models_ini_sha256")):
        reasons.append("provenance models_ini.sha256 does not match the serving gate models_ini_sha256")
    if serving.get("preset") and mi.get("preset") and mi.get("preset") != serving.get("preset"):
        reasons.append("provenance models_ini.preset does not match the serving gate preset")
    return reasons


def check_portability(portability_dir, model_sha, tuple_hash, today):
    reasons = []
    waived = None
    if portability_dir:
        d = Path(portability_dir)
        for target in PORTABILITY_TARGETS:
            p = d / (target + ".json")
            if not p.is_file():
                reasons.append(f"portability artifact missing: {p}")
                continue
            try:
                art = _load(p)
            except Exception as exc:
                reasons.append(f"portability artifact unreadable: {p}: {exc}")
                continue
            if art.get("pass") is not True:
                reasons.append(f"portability artifact not pass: {p}")
            if _norm_sha(art.get("model_sha256")) != model_sha:
                reasons.append(f"portability artifact {target} model_sha256 does not match the candidate")
    else:
        reasons.append("portability artifacts not supplied (--portability-dir)")
    if not reasons:
        return [], None, []
    # a signed, ACTIVE bypass bound to this tuple (today's date, subject=tuple)
    try:
        active = bypasses_mod.check("portability", today, path=BYPASSES_PATH,
                                    subject=tuple_hash)
        if active:
            waived = active[0]
            return [], waived.get("id"), reasons
    except Exception as exc:
        return reasons + [f"portability bypass ledger rejected: {exc!r}"], None, reasons
    return reasons, None, reasons


def evaluate(args, today=None):
    today = today or date.today().isoformat()
    report = {"decision": "REJECT", "reasons": [], "checks": {}}
    entry, lineage_reason = _tuple_known(args.tuple_hash, args.registry)
    report["checks"]["tuple_lineage"] = [lineage_reason] if lineage_reason else []
    if lineage_reason:
        report["reasons"].append(lineage_reason)
    try:
        v = _load(args.verdict)
    except Exception as exc:
        report["reasons"].append(f"verdict unreadable: {exc}")
        return False, report
    report["checks"]["verdict"] = check_verdict(v, args.tuple_hash)
    model_sha = _norm_sha((v.get("candidate") or {}).get("artifact_hash"))
    if model_sha is None:
        report["checks"]["verdict"].append("verdict lacks a candidate artifact_hash model sha")
    try:
        s = _load(args.serving_gate)
        report["checks"]["serving_gate"] = check_serving(s, model_sha)
    except Exception as exc:
        s = {}
        report["checks"]["serving_gate"] = [f"serving gate unreadable: {exc}"]
    try:
        e = _load(args.export_fidelity)
        report["checks"]["export_fidelity"] = check_fidelity(e, model_sha)
    except Exception as exc:
        report["checks"]["export_fidelity"] = [f"export fidelity unreadable: {exc}"]
    try:
        env = _load(args.provenance)
        if entry is None:
            report["checks"]["provenance"] = ["provenance not checked: tuple has no registry lineage"]
        else:
            report["checks"]["provenance"] = check_provenance(env, entry, model_sha, s)
    except Exception as exc:
        report["checks"]["provenance"] = [f"provenance envelope unreadable: {exc}"]
    port_reasons, waived_id, port_all = check_portability(
        getattr(args, "portability_dir", None), model_sha, args.tuple_hash, today)
    report["checks"]["portability"] = port_reasons
    if waived_id:
        report["checks"]["portability_bypass"] = waived_id
        report["portability_waived_reasons"] = port_all
    for k, v2 in report["checks"].items():
        if isinstance(v2, list):
            report["reasons"].extend(v2)
    ok = not report["reasons"]
    report["decision"] = "ACCEPT" if ok else "REJECT"
    report["tuple_hash"] = args.tuple_hash
    report["date"] = today
    report["verdict_path"] = args.verdict
    if waived_id:
        try:
            w = next(x for x in bypasses_mod.check("portability", today, path=BYPASSES_PATH,
                                                   subject=args.tuple_hash)
                     if x.get("id") == waived_id)
            report["bypass_used"] = w.get("id")
            report["bypass_used_entry_hash"] = w.get("entry_hash")
        except Exception:
            pass
    return ok, report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tuple-hash", required=True)
    ap.add_argument("--verdict", required=True)
    ap.add_argument("--serving-gate", required=True)
    ap.add_argument("--export-fidelity", required=True)
    ap.add_argument("--provenance", required=True)
    ap.add_argument("--portability-dir", default=None)
    ap.add_argument("--registry", default=str(registry_mod.default_registry_path()))
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    today = date.today().isoformat()
    ok, report = evaluate(args, today=today)
    if report["checks"].get("tuple_lineage"):
        report["registry_appended"] = False
        report["registry_append_skipped"] = "tuple has no registry lineage"
        ok = False
    else:
        try:
            prior = registry_mod.latest_for_tuple(args.tuple_hash, args.registry) or {}
            entry = dict(prior)
            entry.update({
                "date": today, "tuple_hash": args.tuple_hash,
                "verdict": "ACCEPTED" if ok else "REJECTED",
                "verdict_path": args.verdict,
                "note": ("promote_gate ACCEPT" if ok else "promote_gate REJECT: " + "; ".join(report["reasons"])[:300]),
            })
            if report.get("bypass_used"):
                entry["bypass_used"] = report["bypass_used"]
                entry["bypass_used_entry_hash"] = report["bypass_used_entry_hash"]
            for f in ("base_sha", "dataset_sha", "script_sha", "hyperparams", "hyperparams_hash",
                      "serving_hash", "max_steps", "smoke"):
                if f in prior:
                    entry[f] = prior[f]
            entry.setdefault("change_spec", "")
            registry_mod.record(entry, args.registry)
            report["registry_appended"] = True
        except Exception as exc:
            report["registry_appended"] = False
            report["reasons"].append(f"registry append failed: {exc!r}")
            ok = False
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(report["decision"])
    for r in report["reasons"]:
        print("  -", r)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
