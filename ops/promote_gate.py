#!/usr/bin/env python3
"""Post-training promotion gate (round-4 hardened).

Every passing artifact must BIND to the trained tuple and to each other; no
artifact is trusted on a bare `pass: true`.

  registry   latest entry for the tuple exists, is PENDING, carries real
             lineage, max_steps is a present exact int == 0, and no smoke marker
             (smoke absent or literal False)
  verdict    verdict == IMPROVED, replicated is True, no legacy/invalid reasons,
             every guardrail in REQUIRED_GUARDRAILS is literal True, verdict.tuple_hash == tuple,
             verdict.serving_hash == the registry entry serving_hash, verdict.pool_hash ==
             the contracted test pool sha256 (--test-pool required; pinned in the
             git-HEAD-verified dataset contract test_pool_sha256), and a candidate
             model sha is present (artifact_hash)
  serving    pass is True, model_sha256 == candidate model sha,
             models_ini_sha256 present, min_completion_tokens >= 1024 and met by the
             measured completion_tokens, finite measured tok_s >= 200.0 (and >= a
             reported min_tok_s when present)
  fidelity   pass is True, model_sha256 == candidate model sha
  provenance verify_envelope OK; exact_run_config_match is True; not
             HISTORICAL_RECONSTRUCTED; base/dataset/script/hyperparams hashes and
             the q8 sha and models_ini sha/preset match the registry and reports;
             pool.sha256 present and == verdict.pool_hash
  portability one artifact per target with pass True and model_sha256 == the
             candidate sha, or an ACTIVE signed bypass bound to this tuple
             (checked at today's date with subject=tuple_hash)

The registry append copies bypass_used / bypass_used_entry_hash; an unknown or
sentinel tuple appends nothing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ops"))
try:
    from ops import bypasses as bypasses_mod
    from ops import override_ledger as override_ledger_mod
    from ops import provenance as provenance_mod
    from ops import registry as registry_mod
    from ops import signing as signing_mod
except ImportError:
    import bypasses as bypasses_mod
    import override_ledger as override_ledger_mod
    import provenance as provenance_mod
    import registry as registry_mod
    import signing as signing_mod

PORTABILITY_TARGETS = ("rocm", "intel-arc", "basalt", "strata")
# Required guardrail keys in verdict.json (matches sec-training/tests/test_promote_gate.py).
REQUIRED_GUARDRAILS = ("refusal_kept", "tool_json_valid")
MIN_COMPLETION_TOKENS = 1024
MIN_TOK_S = 200.0
# Tests point these at temp files; the CLI has NO --bypasses/--registry/--contract override.
BYPASSES_PATH = None
REGISTRY_PATH = None
CONTRACT_PATH = None
OVERRIDE_LEDGER_PATH = str(ROOT / "spec" / "override_ledger.json")
OVERRIDE_ANCHOR_PATH = None
AMENDMENT_ROOT = None


def _read_contract_snapshot():
    """Read verified contract bytes ONCE -> (raw_bytes, pin_err, load_err). ValueError -> domain pin_err."""
    try:
        if CONTRACT_PATH:
            raw = Path(CONTRACT_PATH).read_bytes()
        else:
            raw = signing_mod.verify_file_matches_head("spec/dataset_contract.json")
    except ValueError as exc:
        return None, f"dataset contract HEAD verification failed (domain, fail closed): {exc}", None
    except Exception as exc:
        return None, None, f"dataset contract unreadable (transient): {exc}"
    return raw, None, None


def _pin_from_raw(raw, field):
    try:
        cfg = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        return None, f"dataset contract invalid (not JSON): {exc}"
    if not isinstance(cfg, dict):
        return None, "dataset contract invalid (not a JSON object)"
    sha = _norm_sha(cfg.get(field))
    if sha is None:
        return None, f"dataset contract lacks a valid 64-hex {field} (fail closed)"
    return sha, None


def _contract_pool_sha(field="test_pool_sha256"):
    """Return (sha, pin_err, load_err) for `field` from a single verified contract snapshot."""
    raw, pin_err, load_err = _read_contract_snapshot()
    if raw is None:
        return None, pin_err, load_err
    sha, perr = _pin_from_raw(raw, field)
    return sha, perr, None


def _contract_pool_pins():
    """Return (test_sha, dev_sha, test_pin_err, dev_pin_err, load_err) from ONE verified contract read."""
    raw, common_pin_err, load_err = _read_contract_snapshot()
    if raw is None:
        return None, None, common_pin_err, common_pin_err, load_err
    t_sha, t_err = _pin_from_raw(raw, "test_pool_sha256")
    d_sha, d_err = _pin_from_raw(raw, "dev_pool_sha256")
    return t_sha, d_sha, t_err, d_err, None

def _registry_path():
    return Path(REGISTRY_PATH) if REGISTRY_PATH else registry_mod.default_registry_path()


def _pinned_registry_anchor():
    """Out-of-band trusted anchor from git HEAD (delegates to pre_train_gate)."""
    try:
        from ops import pre_train_gate as _ptg
    except ImportError:
        import pre_train_gate as _ptg
    try:
        return _ptg._pinned_registry_anchor()
    except Exception:
        return None


def _file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"expected JSON object in {path}")
    return data


def _norm_sha(value):
    """Accept 'sha256:<64-hex>' or bare 64-hex; returns lowercase hex or None."""
    if not isinstance(value, str):
        return None
    v = value.strip().lower()
    if v.startswith("sha256:"):
        v = v[len("sha256:"):]
    if len(v) == 64 and all(c in "0123456789abcdef" for c in v):
        return v
    return None


def _tuple_known(tuple_hash, registry_path):
    """The tuple's LATEST registry entry must be a PENDING, non-smoke record
    with real lineage. Returns (entry, reason)."""
    if tuple_hash == "0" * 64:
        return None, "all-zero tuple_hash is the GENESIS sentinel, not a trained tuple"
    try:
        entry = registry_mod.latest_for_tuple(tuple_hash, str(registry_path))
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
    max_steps = entry.get("max_steps")
    smoke = entry.get("smoke")
    if (isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps != 0
            or (smoke is not None and smoke is not False)):
        return None, ("tuple is a smoke run (max_steps must be a present exact int 0 and "
                      "smoke absent or literal False): not promotion-eligible")
    return entry, None


def check_verdict(v, tuple_hash, entry=None, expected_pool_sha=None, expected_dev_pool_sha=None):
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
    v_serving = _norm_sha(v.get("serving_hash"))
    if v_serving is None:
        reasons.append("verdict lacks a valid 64-hex serving_hash")
    elif entry is not None:
        e_serving = _norm_sha(entry.get("serving_hash"))
        if e_serving is None or v_serving != e_serving:
            reasons.append("verdict serving_hash does not match the registry entry serving_hash")
    v_pool = _norm_sha(v.get("pool_hash"))
    if v_pool is None:
        reasons.append("verdict lacks a valid 64-hex pool_hash")
    elif expected_pool_sha is not None:
        e_pool = _norm_sha(expected_pool_sha)
        if e_pool is None or v_pool != e_pool:
            reasons.append("verdict pool_hash does not match the contracted test pool sha256")
    if expected_dev_pool_sha is not None:
        v_dpool = _norm_sha(v.get("dev_pool_hash"))
        if v_dpool is None or v_dpool != _norm_sha(expected_dev_pool_sha):
            reasons.append("verdict dev_pool_hash does not match contracted dev_pool_sha256 (or missing)")
    guard = v.get("guardrails")
    if not isinstance(guard, dict) or not guard:
        reasons.append("verdict carries no guardrails object")
    else:
        missing_g = [k for k in REQUIRED_GUARDRAILS if k not in guard]
        if missing_g:
            reasons.append("guardrails missing required key(s): " + ", ".join(missing_g))
        for key, ok in guard.items():
            if ok is not True:
                reasons.append(f"guardrail not passing: {key}={ok!r}")
    return reasons


def check_serving(s, model_sha, min_completion_tokens=MIN_COMPLETION_TOKENS, min_tok_s=MIN_TOK_S):
    if s.get("mode") == "throughput_ignore_eos":
        # Pure throughput check: requires literal ignore_eos=True, matching N probe lengths,
        # full-length completions >= floor AND strict numeric min_tok_s (no silent skip of malformed values).
        reasons = []
        if s.get("ignore_eos") is not True:
            reasons.append("throughput_ignore_eos report must set literal ignore_eos=True")
        if s.get("pass") is not True:
            reasons.append(f"serving throughput gate pass={s.get('pass')!r}: {s.get('reasons')}")
        if model_sha is not None and _norm_sha(s.get("model_sha256")) != model_sha:
            reasons.append("serving throughput model_sha256 does not match candidate artifact_hash")
        if not _norm_sha(s.get("models_ini_sha256")):
            reasons.append("serving throughput report lacks a valid 64-hex models_ini_sha256")
        meas_list = s.get("measurements")
        nprobes = s.get("n_probes")
        if isinstance(nprobes, bool) or not isinstance(nprobes, int) or nprobes < 1:
            reasons.append(f"throughput report n_probes={nprobes!r} must be a positive integer")
        if not isinstance(meas_list, list) or not meas_list:
            reasons.append("serving throughput report lacks a non-empty measurements list")
            return reasons
        if isinstance(nprobes, int) and not isinstance(nprobes, bool) and len(meas_list) != nprobes:
            reasons.append(f"measurements count {len(meas_list)} != declared n_probes {nprobes}")
        probe_tok = s.get("probe_tokens")
        if isinstance(probe_tok, bool) or not isinstance(probe_tok, int) or probe_tok < 1:
            reasons.append(f"throughput report probe_tokens={probe_tok!r} must be a positive integer")
            return reasons
        floor = max(1, int(0.95 * probe_tok))
        rmin = s.get("min_tok_s", None)
        req_tps = float(min_tok_s)
        if rmin is None:
            reasons.append("serving throughput report lacks required min_tok_s threshold")
        elif isinstance(rmin, bool) or not isinstance(rmin, (int, float)) or not math.isfinite(rmin):
            reasons.append(f"serving throughput min_tok_s={rmin!r} is not a finite number")
        else:
            req_tps = max(req_tps, float(rmin))
        vals = []
        for m in meas_list:
            v = m.get("tok_s") if isinstance(m, dict) else None
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                reasons.append(f"invalid tok_s entry {v!r} in throughput measurements")
            else:
                vals.append(float(v))
            ct = m.get("completion_tokens") if isinstance(m, dict) else None
            if isinstance(ct, bool) or not isinstance(ct, int) or ct < floor:
                reasons.append(f"throughput measurement completion_tokens={ct!r} below probe sanity floor {floor}")
        if vals and min(vals) < req_tps:
            reasons.append(
                f"serving throughput min tok_s={min(vals)} below required min_tok_s={req_tps} "
                "(min-of-N enforced, never median)")
        return reasons
    reasons = []
    if s.get("pass") is not True:
        reasons.append(f"serving gate pass={s.get('pass')!r}: {s.get('reasons')}")
    if model_sha is not None and _norm_sha(s.get("model_sha256")) != model_sha:
        reasons.append("serving gate model_sha256 does not match the verdict's candidate artifact_hash")
    if not _norm_sha(s.get("models_ini_sha256")):
        reasons.append("serving gate report lacks a valid 64-hex models_ini_sha256")
    mct = s.get("min_completion_tokens")
    meas = s.get("measurement") or {}
    if not isinstance(meas, dict):
        meas = {}
    if isinstance(mct, bool) or not isinstance(mct, int) or mct < min_completion_tokens:
        reasons.append(
            f"serving gate min_completion_tokens={mct!r} below required floor {min_completion_tokens}"
        )
    else:
        got = meas.get("completion_tokens")
        if isinstance(got, bool) or not isinstance(got, int) or got < mct:
            reasons.append(f"serving measurement completion_tokens={got!r} below min_completion_tokens={mct}")
    report_min_tps = s.get("min_tok_s")
    required_tps = float(min_tok_s)
    if report_min_tps is not None:
        if isinstance(report_min_tps, bool) or not isinstance(report_min_tps, (int, float)) or not math.isfinite(report_min_tps):
            reasons.append(f"serving gate min_tok_s={report_min_tps!r} is not a finite number")
        elif float(report_min_tps) < float(min_tok_s):
            reasons.append(f"serving gate min_tok_s={report_min_tps!r} below required floor {min_tok_s}")
        else:
            required_tps = max(required_tps, float(report_min_tps))
    tok_s = meas.get("tok_s")
    if isinstance(tok_s, bool) or not isinstance(tok_s, (int, float)) or not math.isfinite(tok_s):
        reasons.append(f"serving measurement tok_s={tok_s!r} is missing or not a finite number")
    elif float(tok_s) < required_tps:
        reasons.append(f"serving measurement tok_s={tok_s!r} below required min_tok_s={required_tps}")
    return reasons


def check_fidelity(e, model_sha):
    reasons = []
    if e.get("pass") is not True:
        reasons.append(f"export fidelity pass={e.get('pass')!r}: {e.get('reasons')}")
    if model_sha is not None and _norm_sha(e.get("model_sha256")) != model_sha:
        reasons.append("export fidelity model_sha256 does not match the verdict's candidate artifact_hash")
    return reasons


def check_provenance(env, entry, model_sha, serving, verdict=None):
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
    if model_sha is not None and _norm_sha(q8.get("sha256")) != model_sha:
        reasons.append("provenance q8.sha256 does not match the verdict's candidate artifact_hash")
    if serving is not None:
        mi = env.get("models_ini") or {}
        if _norm_sha(mi.get("sha256")) != _norm_sha(serving.get("models_ini_sha256")):
            reasons.append("provenance models_ini.sha256 does not match the serving gate models_ini_sha256")
        s_preset = serving.get("preset")
        m_preset = mi.get("preset")
        if not isinstance(s_preset, str) or not s_preset.strip():
            reasons.append("serving gate report lacks a non-empty preset")
        elif not isinstance(m_preset, str) or not m_preset.strip():
            reasons.append("provenance models_ini.preset is missing or empty")
        elif m_preset.strip() != s_preset.strip():
            reasons.append("provenance models_ini.preset does not match the serving gate preset")
    pool_blob = env.get("pool") or {}
    env_pool_sha = _norm_sha(pool_blob.get("sha256")) if isinstance(pool_blob, dict) else None
    if env_pool_sha is None:
        reasons.append("provenance pool.sha256 is missing or not a valid 64-hex sha256")
    elif verdict is not None and _norm_sha(verdict.get("pool_hash")) != env_pool_sha:
        reasons.append("verdict pool_hash does not match provenance pool.sha256")
    return reasons


def check_portability(portability_dir, model_sha, tuple_hash, today):
    reasons = []
    unreadable = []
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
                msg = f"portability artifact unreadable: {p}: {exc}"
                reasons.append(msg)
                unreadable.append(msg)
                continue
            if art.get("pass") is not True:
                reasons.append(f"portability artifact not pass: {p}")
            if model_sha is not None and _norm_sha(art.get("model_sha256")) != model_sha:
                reasons.append(f"portability artifact {target} model_sha256 does not match the candidate")
    else:
        reasons.append("portability artifacts not supplied (--portability-dir)")
    if not reasons:
        return [], None, [], []
    # a signed, ACTIVE bypass bound to this tuple (today's date, subject=tuple)
    try:
        active = bypasses_mod.check("portability", today, path=BYPASSES_PATH,
                                    subject=tuple_hash)
        if active:
            waived = active[0]
            if not isinstance(waived, dict) or not waived.get("id") or not waived.get("entry_hash"):
                return reasons + ["portability bypass entry missing id or entry_hash"], None, reasons, unreadable
            return [], dict(waived), reasons, []
    except Exception as exc:
        msg = f"portability bypass ledger rejected: {exc!r}"
        return reasons + [msg], None, reasons, unreadable + [msg]
    return reasons, None, reasons, unreadable

def _amendment_evidence_ok(ev):
    """True only for 64-hex amendment_sha256 matching real bytes of safe relative amendment_path under AMENDMENT_ROOT."""
    am = ev.get("amendment_sha256")
    ap = ev.get("amendment_path")
    if not (isinstance(am, str) and len(am) == 64 and all(c in "0123456789abcdef" for c in am.lower())):
        return False
    if not (isinstance(ap, str) and ap.strip() and not Path(ap).is_absolute() and ".." not in Path(ap).parts):
        return False
    root = Path(AMENDMENT_ROOT) if AMENDMENT_ROOT else ROOT
    try:
        rp = root.resolve()
        fp = (rp / ap).resolve()
        if fp != rp and rp not in fp.parents:
            return False
        if not fp.is_file():
            return False
        return hashlib.sha256(fp.read_bytes()).hexdigest() == am.lower()
    except Exception:
        return False


def evaluate(args, today=None):
    today = today or date.today().isoformat()
    registry_path = _registry_path()
    transient_errors = []
    domain_failures = []
    report = {"decision": "REJECT", "reasons": [], "checks": {},
              "transient_errors": transient_errors, "domain_failures": domain_failures}
    try:
        signing_mod.require_out_of_band_fingerprint()
    except ValueError as exc:
        msg = f"out-of-band owner key fingerprint check failed: {exc}"
        domain_failures.append(msg)
        report["checks"]["owner_key_fingerprint"] = [msg]
        report["reasons"].append(msg)
    _pinned = _pinned_registry_anchor()
    if _pinned is None:
        anchor_reason = ("registry history integrity check failed: pinned anchor from git HEAD "
                         "is unavailable (fail closed)")
    else:
        _anchor_err = registry_mod.verify_anchor(str(registry_path), required=True, pinned=_pinned)
        anchor_reason = f"registry history integrity check failed: {_anchor_err}" if _anchor_err else None
    report["checks"]["registry_anchor"] = [anchor_reason] if anchor_reason else []
    if anchor_reason:
        report["reasons"].append(anchor_reason)
    entry, lineage_reason = _tuple_known(args.tuple_hash, registry_path)
    report["checks"]["tuple_lineage"] = [lineage_reason] if lineage_reason else []
    if lineage_reason:
        report["reasons"].append(lineage_reason)

    # --- test & dev pools: BOTH pins from ONE immutable verified contract snapshot ---
    pinned_sha, dev_pin_sha, pin_err, dev_pin_err, pin_load_err = _contract_pool_pins()
    test_pool_reasons = []
    if pin_load_err:
        transient_errors.append(pin_load_err)
        test_pool_reasons.append(pin_load_err)
    if pin_err:
        domain_failures.append(pin_err)
        test_pool_reasons.append(pin_err)
    pool_sha = None
    test_pool_path = getattr(args, "test_pool", None)
    if not test_pool_path:
        msg = "test pool not supplied (--test-pool is required; fail closed)"
        domain_failures.append(msg)
        test_pool_reasons.append(msg)
    else:
        try:
            pool_sha = _file_sha256(test_pool_path)
        except Exception as exc:
            msg = f"test pool unreadable: {exc}"
            transient_errors.append(msg)
            test_pool_reasons.append(msg)
        else:
            if pinned_sha is not None and pool_sha != pinned_sha:
                msg = ("test pool sha256 does not match the contracted "
                       f"test_pool_sha256 ({pool_sha} != {pinned_sha})")
                domain_failures.append(msg)
                test_pool_reasons.append(msg)
    report["checks"]["test_pool"] = test_pool_reasons
    expected_pool_sha = pool_sha if pool_sha is not None else pinned_sha

    dev_pool_reasons = []
    if pin_load_err:
        dev_pool_reasons.append(pin_load_err)  # NOT added twice to transient_errors
    if dev_pin_err:
        domain_failures.append(dev_pin_err)
        dev_pool_reasons.append(dev_pin_err)
    dev_pool_path = getattr(args, "dev_pool", None)
    if not dev_pool_path:
        msg = "dev pool not supplied (--dev-pool is required; fail closed)"
        domain_failures.append(msg)
        dev_pool_reasons.append(msg)
    else:
        try:
            dev_sha = _file_sha256(dev_pool_path)
        except Exception as exc:
            msg = f"dev pool unreadable: {exc}"
            transient_errors.append(msg)
            dev_pool_reasons.append(msg)
        else:
            if dev_pin_sha is not None and dev_sha != dev_pin_sha:
                msg = (f"dev pool sha256 does not match the contracted dev_pool_sha256 "
                       f"({dev_sha} != {dev_pin_sha})")
                domain_failures.append(msg)
                dev_pool_reasons.append(msg)
    report["checks"]["dev_pool"] = dev_pool_reasons

    # --- verdict (primary evidence; unreadable -> transient; independent checks still run) ---
    verdict_ok = True
    try:
        v = _load(args.verdict)
    except Exception as exc:
        verdict_ok = False
        v = None
        msg = f"verdict unreadable: {exc}"
        transient_errors.append(msg)
        report["checks"]["verdict"] = [msg]
    model_sha = None
    if verdict_ok:
        report["checks"]["verdict"] = check_verdict(
            v, args.tuple_hash, entry=entry, expected_pool_sha=expected_pool_sha, expected_dev_pool_sha=dev_pin_sha)
        model_sha = _norm_sha((v.get("candidate") or {}).get("artifact_hash"))
        if model_sha is None:
            report["checks"]["verdict"].append(
                "verdict lacks a valid 64-hex candidate artifact_hash model sha")

    # --- serving gate (model_sha optional when the verdict is unreadable) ---
    serving_ok = True
    s = None
    try:
        s = _load(args.serving_gate)
        report["checks"]["serving_gate"] = check_serving(s, model_sha)
    except Exception as exc:
        serving_ok = False
        s = None
        msg = f"serving gate unreadable: {exc}"
        transient_errors.append(msg)
        report["checks"]["serving_gate"] = [msg]

    # --- export fidelity (model_sha optional when the verdict is unreadable) ---
    try:
        e = _load(args.export_fidelity)
        report["checks"]["export_fidelity"] = check_fidelity(e, model_sha)
    except Exception as exc:
        msg = f"export fidelity unreadable: {exc}"
        transient_errors.append(msg)
        report["checks"]["export_fidelity"] = [msg]

    # --- provenance: runs whenever the envelope is readable; serving/model_sha optional ---
    try:
        env = _load(args.provenance)
        if entry is None:
            report["checks"]["provenance"] = ["provenance not checked: tuple has no registry lineage"]
        else:
            prov_reasons = check_provenance(
                env, entry, model_sha,
                s if (serving_ok and s is not None) else None,
                verdict=v if verdict_ok else None)
            if prov_reasons and prov_reasons[0].startswith("provenance envelope unreadable:"):
                transient_errors.extend(prov_reasons)
            report["checks"]["provenance"] = prov_reasons
    except Exception as exc:
        msg = f"provenance envelope unreadable: {exc}"
        transient_errors.append(msg)
        report["checks"]["provenance"] = [msg]

    # --- portability: model_sha optional when the verdict is unreadable ---
    port_reasons, waived, port_all, port_unreadable = check_portability(
        getattr(args, "portability_dir", None), model_sha, args.tuple_hash, today)
    report["checks"]["portability"] = port_reasons
    if port_unreadable:
        transient_errors.extend(port_unreadable)
    if waived:
        report["checks"]["portability_bypass"] = waived.get("id")
        report["portability_waived_reasons"] = port_all
        report["bypass_used"] = waived.get("id")
        report["bypass_used_entry_hash"] = waived.get("entry_hash")
        report["bypass_scope_type"] = (
            "tuple_bound" if (waived.get("tuple_hash") or waived.get("subject")) else "scope_wide"
        )
    # --- signed override ledger: ONE locked atomic read of chain+anchor via verify_for_gate ---
    ledger_override_reasons = []
    lpath = OVERRIDE_LEDGER_PATH or str(ROOT / "spec" / "override_ledger.json")
    def _load_anchor_bytes():
        if OVERRIDE_ANCHOR_PATH:
            return Path(OVERRIDE_ANCHOR_PATH).read_bytes()
        return signing_mod.verify_file_matches_head("spec/override_ledger_anchor.json")
    _lstat, _lrs, lentries, adoc = override_ledger_mod.verify_for_gate(lpath, _load_anchor_bytes)
    if _lstat == "io_error":
        # Transient lock/storage I/O failure -> transient classification (main() will NOT persist deterministic REJECTED)
        for r in (_lrs or ["override ledger I/O error"]):
            if r not in transient_errors:
                transient_errors.append(r)
            ledger_override_reasons.append(r)
    elif _lstat != "ok":
        ledger_override_reasons.extend("override ledger integrity failure: " + str(r) for r in (_lrs or ["unknown"])[:6])
    else:
        cap = adoc.get("diagnostic_only_skip_max")
        dcount = sum(1 for ent in lentries[1:] if (ent.get("event") or {}).get("type") == "diagnostic_skip")
        if dcount > cap:
            ledger_override_reasons.append(f"diagnostic_skip count {dcount} exceeds HEAD-pinned anchor cap {cap}")
        for ent in lentries[1:]:
            ev = ent.get("event") or {}
            if ev.get("type") == "override" and not _amendment_evidence_ok(ev):
                ledger_override_reasons.append(
                    "unamended or invalid-amendment override in signed ledger (requires 64-hex amendment_sha256 matching "
                    "existing amendment_path file bytes; blocks promotion)")
    report["checks"]["override_ledger"] = ledger_override_reasons
    for k, v2 in report["checks"].items():
        if isinstance(v2, list):
            for item in v2:
                if item not in report["reasons"]:
                    report["reasons"].append(item)
    transient_set = set(transient_errors)
    for reason in report["reasons"]:
        if reason not in transient_set and reason not in domain_failures:
            domain_failures.append(reason)
    ok = not report["reasons"]
    report["decision"] = "ACCEPT" if ok else "REJECT"
    report["tuple_hash"] = args.tuple_hash
    report["date"] = today
    report["verdict_path"] = args.verdict
    return ok, report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tuple-hash", required=True)
    ap.add_argument("--verdict", required=True)
    ap.add_argument("--serving-gate", required=True)
    ap.add_argument("--export-fidelity", required=True)
    ap.add_argument("--provenance", required=True)
    ap.add_argument("--portability-dir", default=None)
    ap.add_argument("--test-pool", required=True)
    ap.add_argument("--dev-pool", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    today = date.today().isoformat()
    registry_path = _registry_path()
    ok, report = evaluate(args, today=today)
    if report["checks"].get("registry_anchor"):
        report["registry_appended"] = False
        report["registry_append_skipped"] = "registry anchor check failed"
        ok = False
    elif report["checks"].get("tuple_lineage"):
        report["registry_appended"] = False
        report["registry_append_skipped"] = "tuple has no registry lineage"
        ok = False
    elif report.get("transient_errors") and not report.get("domain_failures"):
        report["registry_appended"] = False
        report["registry_append_skipped"] = "transient/unreadable input error (not a domain rejection)"
        ok = False
    else:
        try:
            prior = registry_mod.latest_for_tuple(args.tuple_hash, str(registry_path)) or {}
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
                if report.get("bypass_scope_type"):
                    entry["bypass_scope_type"] = report["bypass_scope_type"]
            for f in ("base_sha", "dataset_sha", "script_sha", "hyperparams", "hyperparams_hash",
                      "serving_hash", "max_steps", "smoke"):
                if f in prior:
                    entry[f] = prior[f]
            entry.setdefault("change_spec", "")
            registry_mod.record(entry, str(registry_path))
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
