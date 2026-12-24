#!/usr/bin/env python3
"""Post-training promotion gate (round-3 review HIGH: the loop from training to
ACCEPTED in the registry was prose only).

Checks, in order, and appends the terminal registry record:
  verdict.json      verdict == IMPROVED, replicated, no legacy_unverified, guardrails ok
  serving gate      pass == True (>= 200 tok/s on the shipped preset)
  export fidelity   pass == True
  provenance        envelope verifies (ops.provenance.verify_envelope)
  portability       one passing artifact per target (ROCm, Intel Arc, Basalt, Strata),
                    or a signed, unexpired bypass entry with scope "portability"

Usage:
  python ops/promote_gate.py --tuple-hash <hex> --verdict v.json --serving-gate s.json \
      --export-fidelity e.json --provenance p.json --portability-dir <dir> \
      [--registry experiments/registry.jsonl] [--bypasses bypasses.jsonl --bypass-secret key] \
      [--date YYYY-MM-DD] [--out report.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ops"))
import provenance as provenance_mod
import registry as registry_mod

PORTABILITY_TARGETS = ("rocm", "intel-arc", "basalt", "strata")


def _load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def check_verdict(v):
    reasons = []
    if v.get("verdict") != "IMPROVED":
        reasons.append(f"verdict is {v.get('verdict')!r}, not IMPROVED")
    if not v.get("replicated"):
        reasons.append("verdict is not replicated")
    if v.get("legacy_missing_config_hash") or v.get("legacy_unverified"):
        reasons.append("verdict comes from a legacy (pre-config_hash) comparison")
    if v.get("invalid_reasons"):
        reasons.append(f"verdict carries invalid_reasons: {v['invalid_reasons'][:2]}")
    guard = v.get("guardrails")
    if not isinstance(guard, dict) or not guard:
        reasons.append("verdict carries no guardrails object")
    else:
        for key, ok in guard.items():
            # fail closed: only a literal boolean True counts as passing
            if ok is not True:
                reasons.append(f"guardrail not passing: {key}={ok!r}")
    return reasons


def check_portability(portability_dir):
    """Each target needs <dir>/<target>.json with pass == True."""
    reasons = []
    if not portability_dir:
        return ["portability artifacts not supplied (--portability-dir)"]
    d = Path(portability_dir)
    for target in PORTABILITY_TARGETS:
        p = d / (target + ".json")
        if not p.is_file():
            reasons.append(f"portability artifact missing: {p}")
            continue
        try:
            if _load(p).get("pass") is not True:
                reasons.append(f"portability artifact not pass: {p}")
        except Exception as exc:
            reasons.append(f"portability artifact unreadable: {p}: {exc}")
    return reasons


def _tuple_known(tuple_hash, registry_path):
    """The tuple must already exist in the registry (the trainer records a
    PENDING entry on start); promotion cannot invent lineage for an unknown tuple."""
    try:
        entries = registry_mod.load_registry(registry_path)
    except Exception as exc:
        return f"registry unreadable: {exc!r}"
    if tuple_hash == "0" * 64:
        return "all-zero tuple_hash is the GENESIS sentinel, not a trained tuple"
    prior = next((e for e in entries
                  if e.get("tuple_hash") == tuple_hash and e.get("verdict") != "GENESIS"), None)
    if prior is None:
        return f"tuple_hash {tuple_hash[:12]}... has no registry entry (recorded at training start)"
    missing = [f for f in ("base_sha", "dataset_sha", "script_sha", "hyperparams_hash", "serving_hash")
               if not prior.get(f) or prior.get(f) == "unknown"]
    if missing:
        return "registry entry for the tuple is missing lineage field(s): " + ", ".join(missing)
    return None


def evaluate(args):
    report = {"decision": "REJECT", "reasons": [], "checks": {}}
    try:
        v = _load(args.verdict)
    except Exception as exc:
        report["reasons"].append(f"verdict unreadable: {exc}")
        return False, report
    report["checks"]["tuple_lineage"] = ([] if not _tuple_known(args.tuple_hash, args.registry)
                                         else [_tuple_known(args.tuple_hash, args.registry)])
    report["checks"]["verdict"] = check_verdict(v)
    try:
        s = _load(args.serving_gate)
        report["checks"]["serving_gate"] = [] if s.get("pass") is True else [f"serving gate pass={s.get('pass')!r}: {s.get('reasons')}"]
    except Exception as exc:
        report["checks"]["serving_gate"] = [f"serving gate unreadable: {exc}"]
    try:
        e = _load(args.export_fidelity)
        report["checks"]["export_fidelity"] = [] if e.get("pass") is True else [f"export fidelity pass={e.get('pass')!r}: {e.get('reasons')}"]
    except Exception as exc:
        report["checks"]["export_fidelity"] = [f"export fidelity unreadable: {exc}"]
    try:
        env = _load(args.provenance)
        ok, why = provenance_mod.verify_envelope(env)
        report["checks"]["provenance"] = [] if ok else [f"provenance verify failed: {why[:3]}"]
    except Exception as exc:
        report["checks"]["provenance"] = [f"provenance envelope unreadable: {exc}"]
    port = check_portability(getattr(args, "portability_dir", None))
    if port:
        waived = False
        try:
            from bypasses import check as bypass_check
            active = bypass_check("portability", args.date or date.today().isoformat(),
                                  path=getattr(args, "bypasses", None) or None,
                                  secret_path=getattr(args, "bypass_secret", None))
            waived = bool(active)
            if waived:
                report["checks"]["portability_bypass"] = active[0].get("id")
        except Exception as exc:
            report["checks"]["portability_bypass_error"] = repr(exc)
        report["checks"]["portability"] = [] if waived else port
    else:
        report["checks"]["portability"] = []
    for k, v2 in report["checks"].items():
        if isinstance(v2, list):
            report["reasons"].extend(v2)
    ok = not report["reasons"]
    report["decision"] = "ACCEPT" if ok else "REJECT"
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
    ap.add_argument("--bypasses", default=None)
    ap.add_argument("--bypass-secret", default=None)
    ap.add_argument("--date", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    ok, report = evaluate(args)
    day = args.date or date.today().isoformat()
    report["tuple_hash"] = args.tuple_hash
    report["date"] = day
    report["verdict_path"] = args.verdict
    if report["checks"].get("tuple_lineage"):
        # never write a lineage-less row for an unknown/sentinel tuple: that would
        # pollute the registry and could trigger change-spec denials on later runs
        report["registry_appended"] = False
        report["registry_append_skipped"] = "tuple has no registry lineage"
        ok = False
        if args.out:
            Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(report["decision"])
        for r in report["reasons"]:
            print("  -", r)
        return 1
    try:
        prior = next((e for e in registry_mod.load_registry(args.registry)
                      if e.get("tuple_hash") == args.tuple_hash and e.get("verdict") != "GENESIS"), None)
        entry = dict(prior or {})
        entry.update({
            "date": day, "tuple_hash": args.tuple_hash,
            "verdict": "ACCEPTED" if ok else "REJECTED",
            "verdict_path": args.verdict,
            "note": ("promote_gate ACCEPT" if ok else "promote_gate REJECT: " + "; ".join(report["reasons"])[:300]),
        })
        for f in ("base_sha", "dataset_sha", "script_sha", "hyperparams", "hyperparams_hash", "serving_hash"):
            if f not in entry:
                entry[f] = (prior or {}).get(f) or "unknown"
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
