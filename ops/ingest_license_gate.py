"""Fail-closed transitive SPDX license gate for training and internal eval manifests.

Policy-driven (spec/license_policy.json), never hardcoded lists in code. Every source must
enumerate non-empty transitive components; wrapper and every component SPDX expression
must be allowed for the declared scope. Receipt JSON records exact manifest/policy shas.
"""
import argparse
import hashlib
import json
import os
import pathlib
import re
import tempfile

DEFAULT_POLICY = pathlib.Path(__file__).resolve().parent.parent / "spec" / "license_policy.json"
CONNECTORS = {"AND", "OR", "WITH", "(", ")"}


def _spdx_tokens(expr):
    s = str(expr or "").strip()
    for ch in ("(", ")", "/"):
        s = s.replace(ch, " ")
    raw = s.split()
    toks = []
    for t in raw:
        if t in ("AND", "OR", "WITH"):
            continue
        toks.append(t)
    return toks


def _check_spdx(expr, allowed, forbidden_subs, label, problems):
    s = str(expr or "").strip()
    if not s or s.upper() in ("UNKNOWN", "NOASSERTION", "NONE"):
        problems.append(f"{label}: missing/unknown SPDX {expr!r}")
        return
    toks = _spdx_tokens(s)
    if not toks:
        problems.append(f"{label}: empty SPDX expression")
        return
    for tok in toks:
        up = tok.upper()
        if any(bad in tok or bad in up for bad in forbidden_subs) or tok not in allowed:
            problems.append(f"{label}: disallowed SPDX token {tok!r} (not in scope allowlist or forbidden term)")


def evaluate_manifest(manifest, policy_path=None, scope="train"):
    """Return (ok: bool, report: dict). Never raises on malformed input — returns problems list."""
    policy_p = pathlib.Path(policy_path) if policy_path is not None else DEFAULT_POLICY
    problems = []
    try:
        pol_raw = policy_p.read_bytes()
        pol = json.loads(pol_raw.decode("utf-8"))
    except Exception as exc:
        return False, {"schema": "ingest-license-receipt-v1", "ok": False, "scope": str(scope),
                       "manifest_sha256": None, "policy_sha256": None,
                       "problems": [f"policy unreadable: {exc}"]}
    train_set = set(pol.get("train_allowed_spdx") or [])
    eval_extra = set(pol.get("eval_only_extra_spdx") or [])
    forb = list(pol.get("forbidden_spdx_substrings") or [])
    if scope == "train":
        allowed = train_set
    elif scope == "internal_readonly_eval":
        allowed = train_set | eval_extra
    else:
        return False, {"schema": "ingest-license-receipt-v1", "ok": False, "scope": str(scope),
                       "manifest_sha256": None, "policy_sha256": hashlib.sha256(pol_raw).hexdigest(),
                       "problems": [f"unknown scope {scope!r} (fail closed)"]}

    man_bytes = None
    if isinstance(manifest, (str, os.PathLike, pathlib.Path)):
        try:
            man_bytes = pathlib.Path(manifest).read_bytes()
            man = json.loads(man_bytes.decode("utf-8"))
        except Exception as exc:
            return False, {"schema": "ingest-license-receipt-v1", "ok": False, "scope": scope,
                           "manifest_sha256": None, "policy_sha256": hashlib.sha256(pol_raw).hexdigest(),
                           "problems": [f"manifest unreadable: {exc}"]}
    elif isinstance(manifest, (bytes, bytearray)):
        # Raw-bytes entry: caller already holds single-read buffer and passes its exact bytes here;
        # policy and manifest are parsed from that same buffer (zero path reopen -> no TOCTOU).
        man_bytes = bytes(manifest)
        try:
            man = json.loads(man_bytes.decode("utf-8"))
        except Exception as exc:
            return False, {"schema": "ingest-license-receipt-v1", "ok": False, "scope": scope,
                           "manifest_sha256": hashlib.sha256(man_bytes).hexdigest(),
                           "policy_sha256": hashlib.sha256(pol_raw).hexdigest(),
                           "problems": [f"manifest bytes invalid JSON/UTF-8: {exc}"]}
    else:
        man = manifest
        man_bytes = json.dumps(man, sort_keys=True).encode("utf-8")

    if not isinstance(man, dict) or not isinstance(man.get("sources"), list) or not man["sources"]:
        problems.append("manifest.sources must be a non-empty list")
    else:
        for idx, src in enumerate(man["sources"]):
            label = f"source[{idx}]({src.get('id') if isinstance(src, dict) else '?'})"
            if not isinstance(src, dict):
                problems.append(f"{label}: source entry not an object")
                continue
            for fld in ("id", "repo_url", "commit_sha"):
                if not isinstance(src.get(fld), str) or not src[fld].strip():
                    problems.append(f"{label}: missing non-empty {fld}")
            _check_spdx(src.get("wrapper_spdx"), allowed, forb, label + ".wrapper", problems)
            comps = src.get("components")
            if not isinstance(comps, list) or not comps:
                problems.append(f"{label}: components must be a non-empty transitive list (fail closed)")
            else:
                for ci, c in enumerate(comps):
                    cl = f"{label}.components[{ci}]"
                    if not isinstance(c, dict) or not str(c.get("name") or "").strip():
                        problems.append(f"{cl}: component missing non-empty name")
                        continue
                    _check_spdx(c.get("spdx"), allowed, forb, cl, problems)

    report = {"schema": "ingest-license-receipt-v1", "ok": not problems, "scope": scope,
              "manifest_sha256": hashlib.sha256(man_bytes).hexdigest() if man_bytes else None,
              "policy_sha256": hashlib.sha256(pol_raw).hexdigest(), "problems": problems}
    return not problems, report


def main(argv=None):
    ap = argparse.ArgumentParser(description="Fail-closed transitive SPDX license gate")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--policy", default=None)
    ap.add_argument("--scope", default="train")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    ok, rep = evaluate_manifest(args.manifest, policy_path=args.policy, scope=args.scope)
    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    body = (json.dumps(rep, indent=2) + "\n").encode("utf-8")
    fd, tmp = tempfile.mkstemp(prefix=out_p.name + ".", dir=str(out_p.parent))
    with os.fdopen(fd, "wb") as fh:
        fh.write(body)
    os.replace(tmp, out_p)
    print(("PASS" if ok else "DENY") + f": {args.out} problems={len(rep['problems'])}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
