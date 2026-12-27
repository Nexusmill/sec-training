"""Signed frontier program contract loader (Ed25519 or ECDSA P-384 signature + optional git HEAD binding)."""
import json
from decimal import Decimal
import math
from pathlib import Path

try:
    from ops import signing
except ImportError:
    import signing

REL_DEFAULT = "spec/frontier_program_contract.json"

REQUIRED_NUMERIC = (
    "min_verified_tasks", "min_verified_traces", "reexec_audit_min_pass", "reexec_audit_n",
    "kl_max", "g_veto_rate_max", "eval_window_steps", "r_veto_reward", "lambda_min", "lambda_max",
    "benign_refusal_max", "diagnostic_only_skip_max", "superiority_delta", "non_inferiority_margin",
    "min_tok_s_4b", "budget_ceiling_usd",
)
POSITIVE_INT_KEYS = ("min_verified_tasks", "min_verified_traces", "reexec_audit_n", "eval_window_steps")


def make_envelope(payload: dict, private_key_path=None, signer=None, confirm_budget_ceiling=None) -> dict:
    p = dict(payload)
    body = signing.canonical_record_bytes(p)
    if signer is not None:
        if not callable(signer):
            raise ValueError("signer must be callable")
        if "budget_ceiling_usd" in p:
            b = p["budget_ceiling_usd"]
            cb = confirm_budget_ceiling
            ok_b = False
            try:
                if cb is not None and not isinstance(cb, bool) and not isinstance(b, bool) and isinstance(b, (int, float)):
                    ok_b = (Decimal(str(cb)) == Decimal(str(b)))
            except Exception:
                ok_b = False
            if not ok_b:
                raise ValueError(
                    "hardware signing of program contract requires explicit confirm_budget_ceiling matching budget_ceiling_usd"
                )
        sig = signer(body)
    else:
        if not private_key_path:
            raise ValueError("private_key_path required when signer not provided")
        sig = signing.sign(str(private_key_path), body)
    return {"schema": "frontier-program-contract-v1", "payload": p, "signature": sig}


def _num(payload, k):
    v = payload.get(k)
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None


def validate_payload(payload) -> list:
    problems = []
    if not isinstance(payload, dict):
        return ["payload is not a JSON object"]
    for k in REQUIRED_NUMERIC:
        if k not in payload or payload[k] is None:
            problems.append(f"missing or null required numeric key: {k}")
        else:
            v = payload[k]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                problems.append(f"key {k} must be finite number (not bool), got {v!r}")
    for k in POSITIVE_INT_KEYS:
        v = payload.get(k)
        if v is not None and (isinstance(v, bool) or not isinstance(v, int) or v < 1):
            problems.append(f"key {k} must be positive int, got {v!r}")
    if payload.get("dataset_v4_frozen") is not True and payload.get("dataset_v4_frozen") is not False:
        problems.append("dataset_v4_frozen must be a boolean")
    sha = payload.get("dataset_v4_train_sha256")
    if not isinstance(sha, str) or len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha.lower()):
        problems.append("dataset_v4_train_sha256 must be a 64-hex string")
    if _num(payload, "kl_max") is not None and _num(payload, "kl_max") <= 0:
        problems.append("kl_max must be > 0")
    if _num(payload, "g_veto_rate_max") is not None and not (0 < _num(payload, "g_veto_rate_max") < 1):
        problems.append("g_veto_rate_max must be in (0, 1)")
    if _num(payload, "r_veto_reward") is not None and _num(payload, "r_veto_reward") >= 0:
        problems.append("r_veto_reward must be negative (< 0)")
    if (_num(payload, "lambda_min") is not None and _num(payload, "lambda_max") is not None
            and not (0 < _num(payload, "lambda_min") <= _num(payload, "lambda_max"))):
        problems.append("lambda bounds must satisfy 0 < lambda_min <= lambda_max")
    if _num(payload, "reexec_audit_min_pass") is not None and not (0 < _num(payload, "reexec_audit_min_pass") <= 1):
        problems.append("reexec_audit_min_pass must be in (0, 1]")
    if _num(payload, "diagnostic_only_skip_max") is not None and _num(payload, "diagnostic_only_skip_max") < 0:
        problems.append("diagnostic_only_skip_max must be >= 0")
    if _num(payload, "budget_ceiling_usd") is not None and _num(payload, "budget_ceiling_usd") <= 0:
        problems.append("budget_ceiling_usd must be > 0")
    return problems


def load_program_contract(path=None, expected_head=True, rel=REL_DEFAULT):
    """Return (payload_dict, None) on success, else (None, error_message). Never raises."""
    try:
        if expected_head:
            raw = signing.verify_file_matches_head(rel)
        else:
            if path is None:
                return None, "contract path required when expected_head=False"
            raw = Path(path).read_bytes()
        env = json.loads(raw.decode("utf-8"))
        if not isinstance(env, dict) or not isinstance(env.get("payload"), dict):
            return None, "contract envelope malformed (expected payload object)"
        payload = env["payload"]
        problems = validate_payload(payload)
        if problems:
            return None, "contract schema invalid: " + "; ".join(problems[:6])
        if not signing.verify(signing.canonical_record_bytes(payload), env.get("signature")):
            return None, "contract Ed25519 signature invalid"
        return dict(payload), None
    except Exception as exc:
        return None, f"contract load failed: {exc}"
