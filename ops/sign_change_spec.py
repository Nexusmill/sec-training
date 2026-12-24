#!/usr/bin/env python3
"""Owner-side helper: sign a change spec's Owner approval line (Ed25519).

The pre-train gate accepts a retried rejected tuple only when the change spec
carries an Ed25519 signature, made with the owner private key (held outside the
repository) over change-spec|approval-free spec sha256|tuple_hash|date, and
verifiable under the pinned public key spec/owner_ed25519_public.key:

    python ops/sign_change_spec.py --spec spec/change_spec_YYYY-MM-DD.md \
        --tuple-hash <hex> --owner-key ~/.nexusmill/sec-owner-ed25519.key [--date YYYY-MM-DD]

The date defaults to today. The private key is never printed or copied into
the repository.
"""
from __future__ import annotations

import argparse
import os
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ops"))
try:
    from ops import pre_train_gate as pg
    from ops import signing as _signing
except ImportError:
    import pre_train_gate as pg
    import signing as _signing


def _safe_write(path, text):
    """Write -> fsync -> reread -> byte-compare -> atomic replace (G8 semantics,
    self-contained: no machine-specific helper path)."""
    target = Path(path)
    data = text.encode("utf-8")
    tmp = target.with_name(target.name + ".tmp-sign")
    with open(tmp, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    if tmp.read_bytes() != data:
        tmp.unlink(missing_ok=True)
        raise SystemExit("safe write failed: reread bytes differ from the payload")
    os.replace(tmp, target)
    if target.read_bytes() != data:
        raise SystemExit("safe write failed: final bytes differ from the payload")
    return target


def sign(spec_path, tuple_hash, private_key_path, sign_date=None):
    p = Path(spec_path)
    text = p.read_bytes().decode("utf-8")
    day = sign_date or date.today().isoformat()
    dummy = "0" * 128
    line_dummy = "Owner approval: %s %s" % (day, dummy)
    if pg.OWNER_APPROVAL_LINE_RE.search(text):
        new = pg.OWNER_APPROVAL_LINE_RE.sub(lambda m: line_dummy, text, count=1)
    else:
        sep = "" if (not text or text.endswith("\n")) else "\n"
        new = text + sep + line_dummy
    approval_sha = pg.approval_payload_sha(new)
    message = pg.approval_message(approval_sha, tuple_hash, day)
    signature = _signing.sign(private_key_path, message)
    line_real = "Owner approval: %s %s" % (day, signature)
    final = pg.OWNER_APPROVAL_LINE_RE.sub(lambda m: line_real, new, count=1)
    if pg.approval_payload_sha(final) != approval_sha:
        raise SystemExit("approval payload digest changed while signing (refusing)")
    _safe_write(p, final)
    return signature


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--spec", required=True)
    ap.add_argument("--tuple-hash", required=True)
    ap.add_argument("--owner-key", required=True,
                    help="owner Ed25519 private key (outside the repository)")
    ap.add_argument("--date", default=None)
    args = ap.parse_args(argv)
    sig = sign(args.spec, args.tuple_hash, args.owner_key, args.date)
    print("signed %s with signature %s..." % (args.spec, sig[:16]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
