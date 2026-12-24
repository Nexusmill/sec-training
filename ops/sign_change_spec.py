#!/usr/bin/env python3
"""Owner-side helper: sign a change spec's Owner approval line.

The pre-train gate accepts a retried rejected tuple only when the change spec
carries an HMAC-SHA256 approval made with the out-of-band owner secret over
(approval-free spec sha256 | tuple_hash | date). This tool computes that token
from the spec file as it is on disk and rewrites the Owner approval line:

    python ops/sign_change_spec.py --spec spec/change_spec_YYYY-MM-DD.md \
        --tuple-hash <hex> --owner-secret <path to secret file> [--date YYYY-MM-DD]

The date defaults to today. Run it only with the owner's consent; the secret
never leaves the machine and is never printed.
"""
from __future__ import annotations

import argparse
import os
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ops"))
import pre_train_gate as pg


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


def sign(spec_path, tuple_hash, secret_path, sign_date=None):
    p = Path(spec_path)
    text = p.read_bytes().decode("utf-8")
    day = sign_date or date.today().isoformat()
    secret, err = pg._load_owner_secret(secret_path)
    if err:
        raise SystemExit(err)
    # Build the post-sign text with a dummy 64-hex token FIRST, then sign the
    # approval-free digest of that exact text. The approval line is removed
    # whole by the gate's OWNER_APPROVAL_LINE_RE, so swapping dummy -> token
    # cannot change the digest; the check below proves it.
    dummy = "0" * 64
    line = "Owner approval: %s %s" % (day, dummy)
    if pg.OWNER_APPROVAL_LINE_RE.search(text):
        # the regex match stops before the line's newline: replace content only
        new = pg.OWNER_APPROVAL_LINE_RE.sub(lambda m: line, text, count=1)
    else:
        sep = "" if (not text or text.endswith("\n")) else "\n"
        new = text + sep + line
    payload_sha = pg.approval_payload_sha(new)
    token = pg.approval_token(secret, payload_sha, tuple_hash, day)
    final = new.replace(dummy, token)
    if pg.approval_payload_sha(final) != payload_sha:
        raise SystemExit("approval payload digest changed while signing (refusing)")
    _safe_write(p, final)
    return token


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--spec", required=True)
    ap.add_argument("--tuple-hash", required=True)
    ap.add_argument("--owner-secret", required=True)
    ap.add_argument("--date", default=None)
    args = ap.parse_args(argv)
    token = sign(args.spec, args.tuple_hash, args.owner_secret, args.date)
    print("signed %s with token %s..." % (args.spec, token[:12]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
