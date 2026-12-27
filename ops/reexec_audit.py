"""Re-execution audit report builder/verifier with exact Wilson 95% bounds and Ed25519 signing."""
import json
import math
from pathlib import Path

try:
    from ops import signing
except ImportError:
    import signing

Z95 = 1.959963984540054
SCHEMA = "reexec-audit-v1"


def _check_kn(passes, n):
    if isinstance(passes, bool) or isinstance(n, bool) or not isinstance(passes, int) or not isinstance(n, int):
        raise ValueError("passes and n must be ints (not bool)")
    if n <= 0 or passes < 0 or passes > n:
        raise ValueError(f"invalid counts passes={passes} n={n}")


def wilson_lower_95(passes: int, n: int) -> float:
    """Standard two-sided 95% Wilson score lower bound (z=1.959964)."""
    _check_kn(passes, n)
    p = passes / n
    den = 1.0 + Z95 * Z95 / n
    num = p + Z95 * Z95 / (2.0 * n) - Z95 * math.sqrt(p * (1.0 - p) / n + Z95 * Z95 / (4.0 * n * n))
    return num / den


def wilson_cc_lower_95(passes: int, n: int) -> float:
    """Continuity-corrected two-sided 95% Wilson lower bound (Newcombe-style k-0.5 substitution; k=0 -> 0.0)."""
    _check_kn(passes, n)
    if passes == 0:
        return 0.0
    p = (passes - 0.5) / n
    den = 1.0 + Z95 * Z95 / n
    num = p + Z95 * Z95 / (2.0 * n) - Z95 * math.sqrt(p * (1.0 - p) / n + Z95 * Z95 / (4.0 * n * n))
    return num / den


def build_signed_report(outcomes, seed: int, private_key_path, dataset_sha256=None, license_manifest_sha256=None, teacher_kind=None) -> dict:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be int")
    vals = [bool(x) for x in outcomes]
    passes = sum(1 for x in vals if x)
    payload = {"schema": SCHEMA, "seed": seed, "n": len(vals), "passes": passes,
               "pass_rate": (passes / len(vals) if vals else 0.0),
               "wilson_lower_95": (wilson_lower_95(passes, len(vals)) if vals else 0.0),
               "wilson_cc_lower_95": (wilson_cc_lower_95(passes, len(vals)) if vals else 0.0)}
    if dataset_sha256 is not None:
        payload["dataset_sha256"] = str(dataset_sha256)
    if license_manifest_sha256 is not None:
        payload["license_manifest_sha256"] = str(license_manifest_sha256)
    if teacher_kind is not None:
        payload["teacher_kind"] = str(teacher_kind).strip()
    doc = dict(payload)
    doc["signature"] = signing.sign(str(private_key_path), signing.canonical_record_bytes(payload))
    return doc


def verify_audit_doc(doc, program_contract, expected_dataset_sha256=None, expected_license_manifest_sha256=None, expected_teacher_kind=None) -> tuple:
    problems = []
    try:
        if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
            return False, ["audit report schema mismatch"]
        if expected_dataset_sha256 is not None and doc.get("dataset_sha256") != expected_dataset_sha256:
            problems.append(f"audit dataset_sha256 binding mismatch (got {str(doc.get('dataset_sha256'))[:16]} expected {str(expected_dataset_sha256)[:16]})")
        if expected_license_manifest_sha256 is not None and doc.get("license_manifest_sha256") != expected_license_manifest_sha256:
            problems.append("audit license_manifest_sha256 binding mismatch (replayed audit or swapped license manifest)")
        if expected_teacher_kind is not None and doc.get("teacher_kind") != expected_teacher_kind:
            problems.append(f"audit teacher_kind binding mismatch (signed={doc.get('teacher_kind')!r} vs receipts {expected_teacher_kind!r})")
        n = doc.get("n")
        passes = doc.get("passes")
        _check_kn(passes, n)
        seed = doc.get("seed")
        if isinstance(seed, bool) or not isinstance(seed, int):
            problems.append("seed must be an int")
        want_n = int(program_contract["reexec_audit_n"])
        if n != want_n:
            problems.append(f"audit n={n} != contract reexec_audit_n={want_n}")
        want_rate = float(program_contract["reexec_audit_min_pass"])
        if passes / n < want_rate:
            problems.append(f"pass rate {passes/n:.4f} below contract min {want_rate:.4f}")
        wl = wilson_lower_95(passes, n)
        wcc = wilson_cc_lower_95(passes, n)
        if not (wl > 0.95 and wcc > 0.95):
            problems.append(f"Wilson 95% lower bounds not both > 0.95 (std={wl:.4f}, cc={wcc:.4f})")
        payload = {k: v for k, v in doc.items() if k != "signature"}
        if not signing.verify(signing.canonical_record_bytes(payload), doc.get("signature")):
            problems.append("audit report Ed25519 signature invalid (or unsigned)")
    except Exception as exc:
        return False, [f"audit verification error (fail closed): {exc}"]
    return not problems, problems


def verify_audit_report_file(path, program_contract, expected_dataset_sha256=None, expected_license_manifest_sha256=None, expected_teacher_kind=None) -> tuple:
    try:
        raw = Path(path).read_bytes()
        doc = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        return False, [f"audit report unreadable: {exc}"]
    return verify_audit_doc(doc, program_contract, expected_dataset_sha256=expected_dataset_sha256,
                            expected_license_manifest_sha256=expected_license_manifest_sha256,
                            expected_teacher_kind=expected_teacher_kind)
