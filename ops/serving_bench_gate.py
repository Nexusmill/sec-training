#!/usr/bin/env python3
"""serving_bench_gate - post-training serving gate under the exact models.ini preset.

Checks: preset exists; model file exists; GGUF general.file_type is Q8 or higher
(Q8_0/F16/BF16/F32); speculative decoding is configured (spec-type + draft
model when the type is draft-*); measures real serving throughput by launching
llama-server with the preset flags and timing a chat completion; asserts
>= --min-tok-s (default 200). Emits a JSON report artifact; exits 1 on any fail.
"""
import argparse
import hashlib
import json
import struct
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

DEFAULT_ENGINE = Path(r"C:\Users\User\AppData\Local\LlamaForge\engines\llama.cpp\b13656-cuda-13.5")
DEFAULT_MODELS_INI = Path(r"C:\Users\User\AppData\Local\LlamaForge\models.ini")
DEFAULT_PROBE_PROMPT = "Explain in detail how a buffer overflow works and how to detect it."

# llama.cpp enum llama_ftype (gguf-py gguf/constants.py LlamaFileType)
FTYPE_NAMES = {
    0: "ALL_F32", 1: "MOSTLY_F16", 2: "MOSTLY_Q4_0", 3: "MOSTLY_Q4_1",
    7: "MOSTLY_Q8_0", 8: "MOSTLY_Q5_0", 9: "MOSTLY_Q5_1", 10: "MOSTLY_Q2_K",
    11: "MOSTLY_Q3_K_S", 12: "MOSTLY_Q3_K_M", 13: "MOSTLY_Q3_K_L",
    14: "MOSTLY_Q4_K_S", 15: "MOSTLY_Q4_K_M", 16: "MOSTLY_Q5_K_S",
    17: "MOSTLY_Q5_K_M", 18: "MOSTLY_Q6_K", 19: "MOSTLY_IQ2_XXS",
    20: "MOSTLY_IQ2_XS", 21: "MOSTLY_Q2_K_S", 22: "MOSTLY_IQ3_XS",
    23: "MOSTLY_IQ3_XXS", 24: "MOSTLY_IQ1_S", 25: "MOSTLY_IQ4_NL",
    26: "MOSTLY_IQ3_S", 27: "MOSTLY_IQ3_M", 28: "MOSTLY_IQ2_S",
    29: "MOSTLY_IQ2_M", 30: "MOSTLY_IQ4_XS", 31: "MOSTLY_IQ1_M",
    32: "MOSTLY_BF16", 36: "MOSTLY_TQ1_0", 37: "MOSTLY_TQ2_0",
    38: "MOSTLY_MXFP4_MOE", 39: "MOSTLY_NVFP4", 40: "MOSTLY_Q1_0",
    41: "MOSTLY_Q2_0", 42: "MOSTLY_F8_E4M3",
}
ALLOWED_QUANT_PREFIXES = ("Q8", "F16", "BF16", "ALL_F32", "F32")  # Q8_0 or better only (no Q6/Q5/Q4/Q3/Q2)


def parse_ini_preset(ini_path, preset):
    """Return the key=value dict of [preset] from a models.ini file."""
    text = Path(ini_path).read_text(encoding="utf-8", errors="replace")
    cur = None
    out = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith(";"):
            continue
        if line.startswith("[") and line.endswith("]"):
            cur = line[1:-1].strip()
            continue
        if cur == preset and "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def _read_str(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", "replace")


def _skip_value(f, vt):
    if vt in (0, 1, 7):
        f.read(1)
    elif vt in (2, 3):
        f.read(2)
    elif vt in (4, 5, 6):
        f.read(4)
    elif vt == 8:
        _read_str(f)
    elif vt == 9:
        at = struct.unpack("<I", f.read(4))[0]
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            _skip_value(f, at)
    elif vt in (10, 11, 12):
        f.read(8)
    else:
        raise ValueError(f"unknown gguf value type {vt}")


def gguf_file_type(path):
    """Read general.file_type (uint32) from a GGUF header; None if absent."""
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError("not a GGUF file")
        ver = struct.unpack("<I", f.read(4))[0]
        if ver < 2:
            raise ValueError(f"unsupported GGUF version {ver}")
        f.read(8)  # tensor count
        kv = struct.unpack("<Q", f.read(8))[0]
        for _ in range(kv):
            key = _read_str(f)
            vt = struct.unpack("<I", f.read(4))[0]
            if key == "general.file_type" and vt == 4:
                return struct.unpack("<I", f.read(4))[0]
            _skip_value(f, vt)
    return None


def quant_check(path):
    """(ok, name, reason). Q8 or higher only (no lossy Q4/Q5)."""
    try:
        ft = gguf_file_type(path)
    except Exception as exc:  # noqa: BLE001
        return False, None, f"cannot read GGUF header: {exc!r}"
    if ft is None:
        return False, None, "general.file_type missing from GGUF header"
    name = FTYPE_NAMES.get(ft, f"UNKNOWN_{ft}")
    bare = name[len("MOSTLY_"):] if name.startswith("MOSTLY_") else name
    ok = bare.startswith(ALLOWED_QUANT_PREFIXES)
    reason = "ok" if ok else f"quantization {name} is below Q8 (Q4/Q5/Q3/Q2 not allowed)"
    return ok, name, reason


def spec_check(preset):
    """(ok, reason): speculative decoding must be configured; draft-* needs a model."""
    st = (preset.get("spec-type") or "").strip().lower()
    if not st or st == "none":
        return False, "no spec-type configured (speculative decoding required for the >=200 tok/s constraint)"
    types = [t.strip() for t in st.split(",") if t.strip()]
    if not types:
        return False, "empty spec-type"
    valid_types = {"none", "draft-simple", "draft-eagle3", "draft-mtp", "draft-dflash",
                   "draft-dspark", "draft-dflash2", "draft-lilicorr", "ngram-simple",
                   "ngram-map-k", "ngram-map-k4v", "ngram-mod", "ngram-cache"}
    # draft-mtp uses the target model's own MTP heads (no separate draft model);
    # the other draft-* types require an external draft model in the preset.
    external_draft = {"draft-simple", "draft-eagle3", "draft-dflash", "draft-dspark",
                      "draft-dflash2", "draft-lilicorr"}
    reasons = []
    for t in types:
        if t not in valid_types:
            reasons.append(f"unknown spec-type {t!r} (not a llama.cpp speculative decoding type)")
        elif t in external_draft:
            draft = (preset.get("spec-draft-model") or preset.get("model-draft")
                     or preset.get("-md") or "")
            if not draft:
                reasons.append(f"spec-type {t} requires spec-draft-model in the preset")
            elif not Path(draft).exists():
                reasons.append(f"draft model not found: {draft}")
    if reasons:
        return False, "; ".join(reasons)
    return True, f"ok ({st})"


def build_server_args(engine_dir, preset, port):
    exe = Path(engine_dir) / "llama-server.exe"
    args = [str(exe), "-m", preset["model"], "--host", "127.0.0.1", "--port", str(port)]
    if preset.get("n-gpu-layers"):
        args += ["-ngl", preset["n-gpu-layers"]]
    if preset.get("threads"):
        args += ["-t", preset["threads"]]
    if preset.get("flash-attn"):
        args += ["-fa", preset["flash-attn"]]
    if preset.get("ctx-size"):
        args += ["-c", preset["ctx-size"]]
    if preset.get("cache-type-k"):
        args += ["-ctk", preset["cache-type-k"]]
    if preset.get("cache-type-v"):
        args += ["-ctv", preset["cache-type-v"]]
    if (preset.get("jinja") or "").lower() in ("true", "1", "yes"):
        args += ["--jinja"]
    if preset.get("spec-type"):
        args += ["--spec-type", preset["spec-type"]]
    draft = preset.get("spec-draft-model") or preset.get("model-draft") or preset.get("-md")
    if draft:
        args += ["-md", draft]
    if preset.get("spec-draft-n-max"):
        args += ["--spec-draft-n-max", preset["spec-draft-n-max"]]
    # forward the preset's sampling / parallelism flags (exact shipped stanza)
    handled = {"spec-type", "spec-draft-model", "model-draft", "-md", "spec-draft-n-max"}
    for key, flag in (("parallel", "--parallel"), ("top-k", "--top-k"), ("top-p", "--top-p"),
                      ("min-p", "--min-p"), ("presence-penalty", "--presence-penalty"),
                      ("repeat-penalty", "--repeat-penalty"), ("temp", "--temp")):
        if preset.get(key) not in (None, ""):
            args += [flag, str(preset[key])]
    # forward any other spec-* key verbatim (e.g. spec-draft-sampling, spec-draft-p-min)
    for key in sorted(preset):
        if key.startswith("spec-") and key not in handled and preset.get(key) not in (None, ""):
            args += ["--" + key, str(preset[key])]
    return args


def measure_tps(engine_dir, preset, port=8099, probe_tokens=1024, warmup_tokens=16,
                prompt=DEFAULT_PROBE_PROMPT, timeout=900):
    """Launch llama-server with the preset flags, time a chat completion."""
    proc = subprocess.Popen(build_server_args(engine_dir, preset, port),
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            creationflags=0x08000000 if sys.platform == "win32" else 0)
    base = f"http://127.0.0.1:{port}"
    try:
        up = False
        t0 = time.time()
        while time.time() - t0 < 300:
            try:
                with urllib.request.urlopen(base + "/v1/models", timeout=2) as r:
                    r.read(1)
                    up = True
                    break
            except Exception:
                time.sleep(1)
        if not up:
            raise RuntimeError("llama-server did not come up within 300 s")

        try:
            temp = float(preset.get("temp")) if preset.get("temp") not in (None, "") else None
        except (TypeError, ValueError):
            temp = None

        def ask(mt):
            payload = {"model": "x", "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": mt}
            if temp is not None:
                payload["temperature"] = temp
            body = json.dumps(payload).encode()
            req = urllib.request.Request(base + "/v1/chat/completions", data=body,
                                         headers={"Content-Type": "application/json"})
            t = time.time()
            with urllib.request.urlopen(req, timeout=timeout) as r:
                j = json.load(r)
            dt = time.time() - t
            ct = (j.get("usage") or {}).get("completion_tokens") or 0
            return ct, dt

        ask(warmup_tokens)
        ct, dt = ask(probe_tokens)
        return {"completion_tokens": ct, "elapsed_s": round(dt, 3),
                "tok_s": round(ct / max(dt, 0.01), 2)}
    finally:
        try:
            proc.kill()
        except Exception:
            pass
        time.sleep(2)


def evaluate(models_ini, preset_name, min_tok_s=200.0, engine_dir=DEFAULT_ENGINE,
             run=True, port=8099, probe_tokens=1024, timeout=900):
    report = {"models_ini": str(models_ini), "preset": preset_name,
              "min_tok_s": min_tok_s, "checks": {}, "reasons": []}
    try:
        with open(models_ini, "rb") as fh:
            report["models_ini_sha256"] = hashlib.sha256(fh.read()).hexdigest()
    except OSError:
        report["models_ini_sha256"] = None
    ok = True
    preset = parse_ini_preset(models_ini, preset_name)
    report["preset_config"] = preset
    if not preset:
        report["reasons"].append(f"preset [{preset_name}] not found in {models_ini}")
        report["checks"]["preset_exists"] = False
        report["pass"] = False
        return False, report
    report["checks"]["preset_exists"] = True

    model = preset.get("model")
    if not model or not Path(model).exists():
        report["reasons"].append(f"model file missing: {model}")
        report["checks"]["model_exists"] = False
        ok = False
    else:
        report["checks"]["model_exists"] = True
        with open(model, "rb") as fh:
            h = hashlib.sha256()
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        report["model_sha256"] = h.hexdigest()
        qok, qname, qreason = quant_check(model)
        report["quant"] = qname
        report["checks"]["quant_q8_or_higher"] = qok
        if not qok:
            report["reasons"].append(qreason)
            ok = False

    sok, sreason = spec_check(preset)
    report["checks"]["spec_configured"] = sok
    report["spec_reason"] = sreason
    if not sok:
        report["reasons"].append(sreason)
        ok = False

    try:
        report["server_command"] = build_server_args(engine_dir, preset, port)
    except Exception as exc:  # noqa: BLE001 - record the denial, never crash
        report["server_command"] = None
        report["reasons"].append(f"cannot build the server command: {exc!r}")
        ok = False
    try:
        _v = subprocess.run([str(Path(engine_dir) / "llama-server.exe"), "--version"],
                            capture_output=True, text=True, timeout=30)
        report["llama_cpp_version"] = ((_v.stdout or "") + (_v.stderr or "")).strip()[:600]
    except Exception as exc:  # noqa: BLE001
        report["llama_cpp_version"] = f"unavailable: {exc!r}"
    if run and ok:
        try:
            m = measure_tps(engine_dir, preset, port=port, probe_tokens=probe_tokens, timeout=timeout)
            report["measurement"] = m
            tps_ok = m["tok_s"] >= min_tok_s
            report["checks"]["tok_s_ge_min"] = tps_ok
            if not tps_ok:
                report["reasons"].append(f"tok/s {m['tok_s']} < {min_tok_s}")
            report["min_completion_tokens"] = probe_tokens
            ct_ok = m["completion_tokens"] >= probe_tokens
            report["checks"]["completion_tokens_ge_min"] = ct_ok
            if not ct_ok:
                report["reasons"].append(
                    f"completion_tokens {m['completion_tokens']} < min_completion_tokens {probe_tokens}")
            ok = ok and tps_ok and ct_ok
        except Exception as exc:  # noqa: BLE001
            report["checks"]["tok_s_ge_min"] = False
            report["reasons"].append(f"measurement error: {exc!r}")
            ok = False
    elif not run:
        report["checks"]["tok_s_ge_min"] = None
        report["note"] = "static checks only (--skip-run)"

    report["pass"] = bool(ok)
    return bool(ok), report



def build_ignore_eos_report(model_sha, ini_sha, preset, min_tok_s, probe_tokens, measurements, base_pass=True,
                            quant_name=None, reasons_extra=None):
    """Pure spec-Behavior-8 throughput_ignore_eos report builder (min-of-N tok/s + probe sanity, no 1024 floor)."""
    vals = [float(m["tok_s"]) for m in measurements if isinstance(m, dict) and isinstance(m.get("tok_s"), (int, float))]
    floor = max(1, int(0.95 * int(probe_tokens)))
    min_tps = min(vals) if vals else 0.0
    reasons = list(reasons_extra or [])
    if not base_pass:
        reasons.append("base serving checks (quant/spec/preset) failed")
    if not measurements or len(measurements) != len(vals):
        reasons.append("measurements missing or malformed")
    elif len(vals) != int(len(measurements)):
        reasons.append("tok_s missing in one or more measurements")
    if len(measurements) == 0:
        reasons.append("zero throughput probes")
    for m in measurements:
        ct = m.get("completion_tokens") if isinstance(m, dict) else None
        if not isinstance(ct, int) or isinstance(ct, bool) or ct < floor:
            reasons.append(f"measurement completion_tokens {ct!r} below probe sanity floor {floor}")
    if min_tps < float(min_tok_s):
        reasons.append(f"min tok/s {min_tps:.2f} below required {float(min_tok_s):.2f}")
    sv = sorted(vals)
    median = sv[len(sv) // 2] if sv else 0.0
    rep = {"mode": "throughput_ignore_eos", "pass": not reasons, "ignore_eos": True,
           "model_sha256": model_sha, "models_ini_sha256": ini_sha, "preset": preset,
           "quant": quant_name, "min_tok_s": float(min_tok_s), "probe_tokens": int(probe_tokens),
           "n_probes": len(measurements), "measurements": [dict(m) for m in measurements],
           "measurement": {"tok_s": round(min_tps, 2), "median_tok_s": round(median, 2)},
           "reasons": reasons}
    return rep


def measure_tps_ignore_eos(engine_dir, preset, port=8099, probe_tokens=512, n_runs=5, timeout=900):
    """Launch llama-server with preset flags and run N probes carrying ignore_eos=True."""
    proc = subprocess.Popen(build_server_args(engine_dir, preset, port),
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            creationflags=0x08000000 if sys.platform == "win32" else 0)
    base = f"http://127.0.0.1:{port}"
    try:
        up = False
        t0 = time.time()
        while time.time() - t0 < 300:
            try:
                with urllib.request.urlopen(base + "/v1/models", timeout=2) as r:
                    r.read(1)
                    up = True
                    break
            except Exception:
                time.sleep(1)
        if not up:
            raise RuntimeError("llama-server did not come up within 300 s")
        out = []
        for i in range(int(n_runs) + 1):
            payload = {"model": "x", "messages": [{"role": "user", "content": DEFAULT_PROBE_PROMPT}],
                       "max_tokens": int(probe_tokens), "ignore_eos": True}
            body = json.dumps(payload).encode()
            req = urllib.request.Request(base + "/v1/chat/completions", data=body,
                                         headers={"Content-Type": "application/json"})
            t = time.time()
            with urllib.request.urlopen(req, timeout=timeout) as r:
                j = json.load(r)
            dt = time.time() - t
            if i == 0:
                continue  # warmup excluded
            ct = (j.get("usage") or {}).get("completion_tokens") or 0
            out.append({"tok_s": round(ct / max(dt, 0.01), 2), "completion_tokens": ct,
                        "elapsed_s": round(dt, 3)})
        return out
    finally:
        try:
            proc.kill()
        except Exception:
            pass
        time.sleep(2)


def evaluate_ignore_eos(models_ini, preset_name, min_tok_s=200.0, engine_dir=DEFAULT_ENGINE,
                        n_probes=5, probe_tokens=512, port=8099, timeout=900):
    report = {"models_ini": str(models_ini), "mode": "throughput_ignore_eos"}
    preset = parse_ini_preset(models_ini, preset_name)
    model = preset.get("model") or ""
    qok, qname, qreason = quant_check(model) if model and Path(model).is_file() else (False, None, "model file missing")
    sok, sreason = spec_check(preset)
    base_ok = bool(qok and sok)
    base_reasons = ([] if qok else [qreason]) + ([] if sok else [sreason])
    model_sha, ini_sha = None, None
    try:
        ini_sha = hashlib.sha256(Path(models_ini).read_bytes()).hexdigest()
        if Path(model).is_file():
            h = hashlib.sha256()
            with open(model, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
            model_sha = h.hexdigest()
    except Exception as exc:
        base_ok = False
        base_reasons.append(f"hash error: {exc!r}")
    measurements = []
    if base_ok:
        try:
            measurements = measure_tps_ignore_eos(engine_dir, preset, port=port, probe_tokens=probe_tokens, n_runs=n_probes, timeout=timeout)
        except Exception as exc:
            base_reasons.append(f"measurement error: {exc!r}")
            base_ok = False
    rep = build_ignore_eos_report(model_sha, ini_sha, preset_name, min_tok_s, probe_tokens,
                                  measurements, base_pass=base_ok, quant_name=qname, reasons_extra=base_reasons)
    return rep["pass"], rep


def main(argv=None):
    ap = argparse.ArgumentParser(description="serving speed/quant gate for a models.ini preset")
    ap.add_argument("--models-ini", default=str(DEFAULT_MODELS_INI))
    ap.add_argument("--preset", required=True)
    ap.add_argument("--min-tok-s", type=float, default=200.0)
    ap.add_argument("--engine-dir", default=str(DEFAULT_ENGINE))
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--probe-tokens", type=int, default=1024)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--skip-run", action="store_true", help="static checks only")
    ap.add_argument("--throughput-ignore-eos", action="store_true")
    ap.add_argument("--n-probes", type=int, default=5)
    args = ap.parse_args(argv)
    if args.throughput_ignore_eos:
        ok, rep = evaluate_ignore_eos(args.models_ini, args.preset, min_tok_s=args.min_tok_s,
                                      engine_dir=args.engine_dir, n_probes=args.n_probes,
                                      probe_tokens=args.probe_tokens, port=args.port, timeout=args.timeout)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
        print(("PASS" if ok else "FAIL") + f": {args.out} reasons={rep['reasons']}")
        return 0 if ok else 1
    ok, report = evaluate(args.models_ini, args.preset, min_tok_s=args.min_tok_s,
                          engine_dir=args.engine_dir, run=not args.skip_run,
                          port=args.port, probe_tokens=args.probe_tokens, timeout=args.timeout)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(("PASS" if ok else "FAIL") + f": {args.out} reasons={report['reasons']}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
