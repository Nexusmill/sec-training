#!/usr/bin/env python3
"""export_fidelity - export fidelity gate: merged_16bit -> bf16.gguf -> q8_0.gguf.

Fails closed on: missing files/binaries, a perplexity drift of the Q8_0 GGUF over
--max-ppl-delta vs the BF16 GGUF, or a deterministic greedy smoke completion whose
text similarity is below --min-smoke-sim. Emits a JSON report artifact.
"""
import argparse
import difflib
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

DEFAULT_ENGINE = Path(r"C:\Users\User\AppData\Local\LlamaForge\engines\llama.cpp\b13656-cuda-13.5")
DEFAULT_PROMPT = "Explain in one paragraph how a buffer overflow works and how to detect it."

_PPL_RE = re.compile(r"Final estimate:\s*PPL\s*=\s*([0-9]+(?:\.[0-9]+)?)")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _run(cmd, timeout):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                       encoding="utf-8", errors="replace")
    return r.returncode, (r.stdout or ""), (r.stderr or "")


def parse_perplexity(output):
    m = _PPL_RE.search(output or "")
    if not m:
        m = re.search(r"PPL\s*=\s*([0-9]+(?:\.[0-9]+)?)", output or "")
    return float(m.group(1)) if m else None


def run_perplexity(engine_dir, model, text_file, chunks=2, ctx=512, ngl=99, timeout=1200):
    exe = Path(engine_dir) / "llama-perplexity.exe"
    if not exe.exists():
        raise FileNotFoundError(str(exe))
    cmd = [str(exe), "-m", str(model), "-f", str(text_file), "-c", str(ctx),
           "-ngl", str(ngl), "-fa", "on", "--chunks", str(chunks)]
    rc, out, err = _run(cmd, timeout)
    combined = out + "\n" + err
    return {"rc": rc, "ppl": parse_perplexity(combined), "tail": combined[-400:]}


def run_smoke(engine_dir, model, prompt, n=32, ctx=2048, ngl=99, timeout=600):
    exe = Path(engine_dir) / "llama-completion.exe"
    if not exe.exists():
        raise FileNotFoundError(str(exe))
    cmd = [str(exe), "-m", str(model), "-p", prompt, "-n", str(n), "-no-cnv",
           "-s", "1", "--temp", "0", "--top-k", "1", "--repeat-penalty", "1.0",
           "-ngl", str(ngl), "-fa", "on", "-c", str(ctx)]
    rc, out, err = _run(cmd, timeout)
    # generated text is stdout only (logs go to stderr); strip the echoed prompt
    gen = out
    if prompt in out:
        gen = out.split(prompt, 1)[1]
    return {"rc": rc, "text": gen.strip()[:2000], "tail": (out + "\n" + err)[-300:]}


def similarity(a, b):
    if not a and not b:
        return 1.0
    return difflib.SequenceMatcher(None, a or "", b or "").ratio()


def evaluate(bf16, q8, text_file, engine_dir, ppl_chunks=2, max_ppl_delta=0.02,
             smoke_prompt=DEFAULT_PROMPT, smoke_n=32, min_smoke_sim=0.8, timeout=1200):
    """Run the fidelity checks. Returns (ok, report). Fail closed on any error."""
    report = {
        "bf16": {"path": str(bf16)},
        "q8": {"path": str(q8)},
        "text_file": str(text_file),
        "engine_dir": str(engine_dir),
        "checks": {},
        "reasons": [],
    }
    ok = True
    for key, p in (("bf16", bf16), ("q8", q8), ("text", text_file)):
        if not Path(p).exists():
            report["reasons"].append(f"{key} missing: {p}")
            ok = False
    if not ok:
        report["checks"]["files_exist"] = False
        report["pass"] = False
        return False, report
    report["checks"]["files_exist"] = True
    report["bf16"]["sha256"] = sha256_file(bf16)
    report["q8"]["sha256"] = sha256_file(q8)
    try:
        report["text_file_sha256"] = sha256_file(text_file)
    except OSError as exc:
        report["text_file_sha256"] = None
        report["reasons"].append(f"text file unreadable: {text_file}: {exc!r}")
        report["pass"] = False
        return False, report
    eng = Path(engine_dir)
    report["engine_binaries"] = {}
    for exe_name in ("llama-perplexity.exe", "llama-completion.exe"):
        exe = eng / exe_name
        if not exe.exists():
            # provenance requires every engine binary: a missing one fails closed
            report["engine_binaries"][exe_name] = None
            report["reasons"].append(f"engine binary missing: {exe}")
            ok = False
            continue
        try:
            report["engine_binaries"][exe_name] = {"path": str(exe), "sha256": sha256_file(exe)}
        except OSError as exc:  # unreadable binary -> fail closed, recorded
            report["engine_binaries"][exe_name] = {"path": str(exe), "error": repr(exc)}
            report["reasons"].append(f"engine binary unreadable: {exe_name}: {exc!r}")
            ok = False

    try:
        p_bf16 = run_perplexity(engine_dir, bf16, text_file, chunks=ppl_chunks, timeout=timeout)
        p_q8 = run_perplexity(engine_dir, q8, text_file, chunks=ppl_chunks, timeout=timeout)
        report["ppl_bf16"] = p_bf16
        report["ppl_q8"] = p_q8
        if p_bf16["rc"] != 0 or p_bf16["ppl"] is None or p_q8["rc"] != 0 or p_q8["ppl"] is None:
            report["checks"]["perplexity"] = False
            report["reasons"].append("perplexity run failed or PPL unparsed")
            ok = False
        else:
            delta = (p_q8["ppl"] - p_bf16["ppl"]) / p_bf16["ppl"]
            report["ppl_delta"] = delta
            passed = delta <= max_ppl_delta
            report["checks"]["perplexity"] = passed
            if not passed:
                report["reasons"].append(
                    f"q8 perplexity drift {delta:.4f} > max_ppl_delta {max_ppl_delta}")
            ok = ok and passed
    except Exception as exc:  # noqa: BLE001 - fail closed, record why
        report["checks"]["perplexity"] = False
        report["reasons"].append(f"perplexity error: {exc!r}")
        ok = False

    try:
        s_bf16 = run_smoke(engine_dir, bf16, smoke_prompt, n=smoke_n, timeout=timeout)
        s_q8 = run_smoke(engine_dir, q8, smoke_prompt, n=smoke_n, timeout=timeout)
        report["smoke_bf16"] = s_bf16
        report["smoke_q8"] = s_q8
        sim = similarity(s_bf16["text"], s_q8["text"])
        report["smoke_similarity"] = sim
        passed = (s_bf16["rc"] == 0 and s_q8["rc"] == 0 and sim >= min_smoke_sim)
        report["checks"]["smoke"] = passed
        if not passed:
            report["reasons"].append(
                f"smoke similarity {sim:.3f} < {min_smoke_sim} or smoke rc != 0")
        ok = ok and passed
    except Exception as exc:  # noqa: BLE001
        report["checks"]["smoke"] = False
        report["reasons"].append(f"smoke error: {exc!r}")
        ok = False

    report["pass"] = bool(ok)
    return bool(ok), report


def main(argv=None):
    ap = argparse.ArgumentParser(description="export fidelity gate (bf16 vs q8_0 GGUF)")
    ap.add_argument("--bf16", required=True)
    ap.add_argument("--q8", required=True)
    ap.add_argument("--text", default=str(Path(__file__).resolve().parent.parent / "spec" / "fidelity_text.txt"))
    ap.add_argument("--engine-dir", default=str(DEFAULT_ENGINE))
    ap.add_argument("--out", required=True)
    ap.add_argument("--ppl-chunks", type=int, default=2)
    ap.add_argument("--max-ppl-delta", type=float, default=0.02)
    ap.add_argument("--smoke-prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--smoke-n", type=int, default=32)
    ap.add_argument("--min-smoke-sim", type=float, default=0.8)
    ap.add_argument("--timeout", type=int, default=1200)
    args = ap.parse_args(argv)
    ok, report = evaluate(args.bf16, args.q8, args.text, args.engine_dir,
                          ppl_chunks=args.ppl_chunks, max_ppl_delta=args.max_ppl_delta,
                          smoke_prompt=args.smoke_prompt, smoke_n=args.smoke_n,
                          min_smoke_sim=args.min_smoke_sim, timeout=args.timeout)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(("PASS" if ok else "FAIL") + f": {args.out} reasons={report['reasons']}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
