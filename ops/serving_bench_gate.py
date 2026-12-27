#!/usr/bin/env python3
"""serving_bench_gate - post-training serving gate under the exact models.ini preset.

Checks: preset exists; model file exists; GGUF general.file_type is Q8 or higher
(Q8_0/F16/BF16/F32); speculative decoding is configured (spec-type + draft
model when the type is draft-*); measures real serving throughput by launching
llama-server with the preset flags and timing a chat completion; asserts
>= --min-tok-s (default 200). Emits a JSON report artifact; exits 1 on any fail.
"""
import argparse
import contextlib
import hashlib
import json
import math
import os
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


def parse_ini_text(text, preset):
    """Pure parse of [preset] from already-loaded models.ini text (caller supplies snapshot text)."""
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


def parse_ini_preset(ini_path, preset):
    """Return the key=value dict of [preset] from a models.ini file (path wrapper over parse_ini_text)."""
    return parse_ini_text(Path(ini_path).read_text(encoding="utf-8", errors="replace"), preset)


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



def _is_hex64(s):
    return isinstance(s, str) and len(s) == 64 and all(c in "0123456789abcdef" for c in s.lower())


def _port_in_use(port):
    import socket
    s = socket.socket()
    s.settimeout(1.0)
    try:
        return s.connect_ex(("127.0.0.1", int(port))) == 0
    finally:
        try:
            s.close()
        except OSError:
            pass


def _established_server_pids(server_port, client_port):
    """Return owning PIDs of kernel TCP ESTABLISHED server-side rows for exact (server_port, client_port) tuple."""
    import ctypes
    import socket as _sock
    import struct
    TCP_TABLE_OWNER_PID_ALL = 5
    AF_INET = 2
    MIB_TCP_STATE_ESTAB = 5

    class MIB_TCPROW_OWNER_PID(ctypes.Structure):
        _fields_ = [("dwState", ctypes.c_ulong), ("dwLocalAddr", ctypes.c_ulong), ("dwLocalPort", ctypes.c_ulong),
                    ("dwRemoteAddr", ctypes.c_ulong), ("dwRemotePort", ctypes.c_ulong), ("dwOwningPid", ctypes.c_ulong)]

    iph = ctypes.windll.iphlpapi
    size = ctypes.c_ulong(0)
    iph.GetExtendedTcpTable(None, ctypes.byref(size), False, AF_INET, TCP_TABLE_OWNER_PID_ALL, 0)
    buf = (ctypes.c_ubyte * size.value)()
    rc = iph.GetExtendedTcpTable(buf, ctypes.byref(size), False, AF_INET, TCP_TABLE_OWNER_PID_ALL, 0)
    if rc != 0:
        raise OSError(f"GetExtendedTcpTable failed rc={rc}")
    num = struct.unpack_from("<I", bytes(buf[:4]))[0]
    rsz = ctypes.sizeof(MIB_TCPROW_OWNER_PID)
    pids = []
    for i in range(num):
        off = 4 + i * rsz
        r = MIB_TCPROW_OWNER_PID.from_buffer_copy(bytes(buf[off:off + rsz]))
        if r.dwState == MIB_TCP_STATE_ESTAB and _sock.ntohs(r.dwLocalPort & 0xFFFF) == int(server_port) and _sock.ntohs(r.dwRemotePort & 0xFFFF) == int(client_port):
            pids.append(r.dwOwningPid)
    return pids


def _verify_conn_owner(conn, server_port, expected_pid):
    """Verify the EXACT persistent TCP connection carrying the HTTP response is owned on the server side by expected_pid.

    Uses kernel GetExtendedTcpTable matching the live 5-tuple (remote server_port, local client_port of THIS conn.sock)
    immediately after response bytes are read on the same socket -> cannot be spoofed by HTTP strings and cannot race
    a different second connection.
    """
    if os.name != "nt":
        raise RuntimeError("kernel TCP connection ownership verification requires Windows")
    s = getattr(conn, "sock", None)
    if s is None:
        raise RuntimeError("HTTP connection socket closed before ownership verification")
    lport = s.getsockname()[1]
    peer = s.getpeername()
    if int(peer[1]) != int(server_port):
        raise RuntimeError(f"connection peer port {peer[1]} != expected server port {server_port}")
    pids = _established_server_pids(server_port, lport)
    if not pids or any(int(p) != int(expected_pid) for p in pids):
        raise RuntimeError(f"server-side owner PID of connection tuple ({lport}->{server_port}) is {pids}, expected spawned pid {expected_pid}")
    return True


def _verify_loaded_model_on_conn(conn, server_port, expected_pid, expected_model_real):
    """Verify process-owned /props (over verified persistent socket) reports loading expected_model_real.

    Sequence: GET /props on THIS connection -> read raw bytes -> _verify_conn_owner proves THIS socket's server-side
    kernel PID == expected_pid -> compare reported model_path realpath to expected_model_real realpath. Any foreign
    listener, wrong spawned model or alternate loaded file fails closed.
    """
    conn.request("GET", "/props")
    r = conn.getresponse()
    raw = r.read()
    if getattr(r, "status", 200) != 200:
        raise OSError(f"/props returned non-200 status {getattr(r, 'status', None)}")
    _verify_conn_owner(conn, server_port, expected_pid)
    props = json.loads(raw.decode("utf-8"))
    mp = props.get("model_path") if isinstance(props, dict) else None
    if not isinstance(mp, str) or not mp:
        raise RuntimeError(f"owned /props lacks model_path: {str(props)[:120]}")
    if os.path.normcase(os.path.realpath(mp)) != os.path.normcase(os.path.realpath(expected_model_real)):
        raise RuntimeError(f"loaded model_path {mp!r} != expected locked model {expected_model_real!r}")


def _apply_timeout_to_conn(conn, timeout):
    """Apply caller timeout to both HTTPConnection and already-connected socket."""
    conn.timeout = float(timeout)
    if getattr(conn, "sock", None) is not None:
        conn.sock.settimeout(float(timeout))
    return True


def _safe_desc(v):
    try:
        return repr(v)[:60]
    except Exception:
        return "<" + type(v).__name__ + ">"


def _as_finite_float(v):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    try:
        f = float(v)
    except (OverflowError, ValueError, TypeError):
        return None
    return f if math.isfinite(f) else None


def _probe_tokens_ok(v):
    return isinstance(v, int) and not isinstance(v, bool) and 1 <= v <= 10_000_000


def _min_tok_s_valid(v):
    f = _as_finite_float(v)
    return f is not None and f > 0


def _config_reasons(probe_tokens, min_tok_s):
    rs = []
    if not _probe_tokens_ok(probe_tokens):
        rs.append(f"probe_tokens must be int in [1, 10000000], got {_safe_desc(probe_tokens)}")
    if not _min_tok_s_valid(min_tok_s):
        rs.append(f"min_tok_s must be finite numeric > 0, got {_safe_desc(min_tok_s)}")
    return rs


def _json_safe(v, _depth=0):
    if _depth > 16:
        return None
    if v is None or isinstance(v, (bool, str)):
        return v
    if isinstance(v, int):
        return v if abs(v) <= 10**15 else None
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, dict):
        return {(k if isinstance(k, str) else type(k).__name__): _json_safe(val, _depth + 1)
                for k, val in list(v.items())[:1000]}
    if isinstance(v, (list, tuple)):
        return [_json_safe(x, _depth + 1) for x in list(v)[:1000]]
    return f"<{type(v).__name__}>"


def _clean_measurement(m):
    if not isinstance(m, dict):
        return {}
    return _json_safe(m)


def _hash_open_file(fh):
    fh.seek(0)
    h = hashlib.sha256()
    while True:
        chunk = fh.read(1 << 20)
        if not chunk:
            break
        h.update(chunk)
    fh.seek(0)
    return h.hexdigest()


@contextlib.contextmanager
def _locked_model_read(path):
    """Hold model file under Windows OS sharing lock FILE_SHARE_READ (dwShareMode=0x1) for full read-only lifetime.

    Non-Windows hosts FAIL CLOSED with RuntimeError (no unprotected open fallback).
    """
    if os.name != "nt":
        raise RuntimeError("immutable model snapshot lock requires Windows CreateFileW sharing lock (this benchmark targets llama-server.exe); refusing unprotected non-Windows open")
    import ctypes
    import msvcrt
    from ctypes import wintypes
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateFileW.restype = wintypes.HANDLE
    kernel32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                                    wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    GENERIC_READ = 0x80000000
    OPEN_EXISTING = 3
    FILE_SHARE_READ = 0x00000001
    FILE_ATTRIBUTE_NORMAL = 0x00000080
    h = kernel32.CreateFileW(str(path), GENERIC_READ, FILE_SHARE_READ, None, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, None)
    invalid = wintypes.HANDLE(-1).value
    if not h or h == invalid:
        raise ctypes.WinError(ctypes.get_last_error())
    fh = None
    try:
        fd = msvcrt.open_osfhandle(int(h), os.O_RDONLY)
        fh = os.fdopen(fd, "rb")
        yield fh
    finally:
        if fh is not None:
            fh.close()
        else:
            kernel32.CloseHandle(h)


def build_ignore_eos_report(model_sha, ini_sha, preset, min_tok_s, probe_tokens, measurements, base_pass=True,
                            quant_name=None, reasons_extra=None):
    """Pure spec-Behavior-8 throughput_ignore_eos report builder (min-of-N tok/s + probe sanity, no 1024 floor)."""
    reasons = list(reasons_extra or []) if isinstance(reasons_extra, list) else []
    if not base_pass:
        reasons.append("base serving checks (quant/spec/preset) failed")
    reasons.extend(_config_reasons(probe_tokens, min_tok_s))
    if not _is_hex64(ini_sha):
        reasons.append("models_ini_sha256 missing or not a 64-hex sha256 digest (models.ini hash read failed)")
    if not _is_hex64(model_sha):
        reasons.append("model_sha256 missing or not a 64-hex sha256 digest (model hash read failed or not supplied)")
    measurements = measurements if isinstance(measurements, list) else []
    vals = []
    clean_meas = []
    malformed = 0
    for m in measurements:
        cm = _clean_measurement(m)
        clean_meas.append(cm)
        # Validate and aggregate the EXACT values that will appear in emitted measurements (no raw/clean divergence)
        tv = cm.get("tok_s") if isinstance(cm, dict) else None
        tvf = _as_finite_float(tv)
        ct = cm.get("completion_tokens") if isinstance(cm, dict) else None
        if tvf is not None:
            vals.append(tvf)
        else:
            malformed += 1
            reasons.append(f"invalid or non-finite measurement tok_s {_safe_desc(tv)}")
        if not isinstance(ct, int) or isinstance(ct, bool) or not (0 <= ct <= 10**12):
            reasons.append(f"measurement completion_tokens invalid {_safe_desc(ct)}")

    pt_val = probe_tokens if _probe_tokens_ok(probe_tokens) else 0
    floor = max(1, (pt_val * 95) // 100) if pt_val else 1
    for m in clean_meas:
        ct = m.get("completion_tokens") if isinstance(m, dict) else None
        if isinstance(ct, int) and not isinstance(ct, bool) and ct < floor:
            reasons.append(f"measurement completion_tokens {ct} below probe sanity floor {floor}")

    mtf = _as_finite_float(min_tok_s)
    mt_valid = mtf is not None and mtf > 0
    mt_val = mtf if mt_valid else 0.0

    min_tps = min(vals) if vals else 0.0
    if not measurements:
        reasons.append("zero throughput probes")
    if malformed:
        reasons.append(f"{malformed} malformed/non-finite measurements rejected")
    if mt_valid and (not vals or min_tps < mt_val):
        reasons.append(f"min tok/s {min_tps:.2f} below required {mt_val:.2f}")

    sv = sorted(vals)
    n = len(sv)
    median = (sv[n // 2] if n % 2 else (0.5 * sv[n // 2 - 1] + 0.5 * sv[n // 2])) if n else 0.0
    if not math.isfinite(median) or not math.isfinite(min_tps):
        reasons.append("computed min/median throughput non-finite")
        median = 0.0 if not math.isfinite(median) else median
        min_tps = 0.0 if not math.isfinite(min_tps) else min_tps
    rep = {"mode": "throughput_ignore_eos", "pass": (not reasons) and bool(base_pass), "ignore_eos": True,
           "model_sha256": model_sha if isinstance(model_sha, str) else None,
           "models_ini_sha256": ini_sha if isinstance(ini_sha, str) else None,
           "preset": preset if isinstance(preset, str) else f"<{type(preset).__name__}>",
           "quant": quant_name if isinstance(quant_name, str) or quant_name is None else f"<{type(quant_name).__name__}>",
           "min_tok_s": mt_val, "probe_tokens": pt_val,
           "n_probes": len(measurements), "measurements": clean_meas,
           "measurement": {"tok_s": round(min_tps, 2), "median_tok_s": round(median, 2)},
           "reasons": _json_safe(reasons)}
    return rep


def measure_tps_ignore_eos(engine_dir, preset, port=8099, probe_tokens=512, n_runs=5, timeout=900):
    """Launch llama-server and run N ignore_eos probes over ONE persistent HTTP connection.

    After EVERY response is read on that connection (readiness, warmup, and each measured probe),
    kernel GetExtendedTcpTable verifies the server-side owner PID of THAT connection's exact 5-tuple equals proc.pid.
    No unauthenticated HTTP self-report is trusted as process identity, and no second-connection identity race exists.
    """
    expected_model = (preset or {}).get("model") if isinstance(preset, dict) else None
    if not expected_model:
        raise RuntimeError("preset lacks model path required for benchmark")
    if not _probe_tokens_ok(probe_tokens):
        raise RuntimeError(f"invalid probe_tokens {_safe_desc(probe_tokens)} — refusing to launch benchmark server")
    if _port_in_use(port):
        raise RuntimeError(f"port {port} already in use before launching benchmark llama-server — refusing to measure unrelated listener")
    import http.client
    server_args = build_server_args(engine_dir, preset, port)
    proc = subprocess.Popen(server_args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            creationflags=0x08000000 if sys.platform == "win32" else 0)
    conn = None
    try:
        t0 = time.time()
        up = False
        while time.time() - t0 < 300:
            if proc.poll() is not None:
                raise RuntimeError(f"llama-server exited early with rc={proc.returncode} during startup")
            try:
                conn = http.client.HTTPConnection("127.0.0.1", int(port), timeout=5)
                conn.request("GET", "/v1/models")
                r = conn.getresponse()
                r.read()
                if getattr(r, "status", 200) != 200:
                    raise OSError(f"llama-server not ready yet (HTTP status {r.status})")
                _verify_conn_owner(conn, int(port), proc.pid)
                _verify_loaded_model_on_conn(conn, int(port), proc.pid, expected_model)
                up = True
                break
            except RuntimeError:
                raise
            except Exception:
                try:
                    if conn is not None:
                        conn.close()
                except Exception:
                    pass
                conn = None
                if proc.poll() is not None:
                    raise RuntimeError(f"llama-server exited early while polling readiness")
                time.sleep(1)
        if not up or conn is None:
            raise RuntimeError("llama-server did not come up with verified process ownership within 300 s")
        _apply_timeout_to_conn(conn, timeout)
        out = []
        for i in range(int(n_runs) + 1):
            if proc.poll() is not None:
                raise RuntimeError(f"llama-server exited early before probe {i}")
            payload = {"model": "x", "messages": [{"role": "user", "content": DEFAULT_PROBE_PROMPT}],
                       "max_tokens": int(probe_tokens), "ignore_eos": True}
            body = json.dumps(payload).encode()
            t = time.time()
            try:
                conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                raw = resp.read()
            except (OSError, http.client.HTTPException) as exc:
                raise RuntimeError(f"persistent benchmark connection failed on probe {i}: {type(exc).__name__}") from exc
            if getattr(resp, "status", 200) != 200:
                raise RuntimeError(f"/v1/chat/completions returned HTTP {resp.status} on probe {i} — failed response never counted as throughput")
            dt = time.time() - t
            # Kernel-level owner PID check of the EXACT socket that just delivered `raw`
            _verify_conn_owner(conn, int(port), proc.pid)
            if proc.poll() is not None:
                raise RuntimeError(f"llama-server exited during probe {i}")
            j = json.loads(raw.decode("utf-8"))
            if i == 0:
                continue
            ct = (j.get("usage") or {}).get("completion_tokens") or 0
            out.append({"tok_s": round(ct / max(dt, 0.01), 2), "completion_tokens": ct,
                        "elapsed_s": round(dt, 3)})
        _verify_loaded_model_on_conn(conn, int(port), proc.pid, expected_model)
        return out
    finally:
        try:
            if conn is not None:
                conn.close()
        except Exception:
            pass
        try:
            proc.kill()
        except Exception:
            pass
        time.sleep(2)


def evaluate_ignore_eos(models_ini, preset_name, min_tok_s=200.0, engine_dir=DEFAULT_ENGINE,
                        n_probes=5, probe_tokens=512, port=8099, timeout=900):
    report = {"models_ini": str(models_ini), "mode": "throughput_ignore_eos"}
    try:
        ini_bytes = Path(models_ini).read_bytes()
        ini_sha = hashlib.sha256(ini_bytes).hexdigest()
    except Exception:
        ini_bytes = None
        ini_sha = None
    preset = None
    parse_err = "models.ini unreadable for hashing/parsing" if ini_bytes is None else None
    if ini_bytes is not None:
        try:
            preset = parse_ini_text(ini_bytes.decode("utf-8", errors="replace"), preset_name)
        except Exception as exc:
            parse_err = f"models.ini preset parse error: {type(exc).__name__}: {exc}"[:200]
            preset = None
    if parse_err or not isinstance(preset, dict) or not preset:
        why = parse_err or f"preset {preset_name!r} not found or empty in {models_ini}"
        rep = build_ignore_eos_report(None, ini_sha, preset_name, min_tok_s, probe_tokens, [],
                                      base_pass=False, reasons_extra=[why])
        return False, rep

    cfg_rs = _config_reasons(probe_tokens, min_tok_s)
    ini_sha_rs = ([] if _is_hex64(ini_sha) else ["models.ini sha256 read failed or invalid"])
    model_sha = None
    qname = None
    measurements = []
    base_ok = False
    base_reasons = []
    model_raw = preset.get("model") or ""
    try:
        # Resolve final real target path ONCE before locking (symlink retarget of alias path cannot redirect downstream)
        model_real = os.path.normcase(os.path.realpath(model_raw))
        server_preset = dict(preset, model=model_real)
        draft_keys = [k for k in ("spec-draft-model", "model-draft", "-md") if isinstance(preset.get(k), str) and preset.get(k).strip()]
        for dk in draft_keys:
            server_preset[dk] = os.path.normcase(os.path.realpath(server_preset[dk]))
        with contextlib.ExitStack() as _locks:
            model_fh = _locks.enter_context(_locked_model_read(model_real))
            for _dk in draft_keys:
                _locks.enter_context(_locked_model_read(server_preset[_dk]))
            model_sha = _hash_open_file(model_fh)
            model_sha_ok = _is_hex64(model_sha)
            qok, qname, qreason = quant_check(model_real) if model_real else (False, None, "model missing")
            sok, sreason = spec_check(server_preset)
            base_ok = bool(qok and sok and model_sha_ok and not cfg_rs and not ini_sha_rs)
            base_reasons = ([] if qok else [qreason]) + ([] if sok else [sreason]) + cfg_rs + ini_sha_rs
            if not model_sha_ok:
                base_reasons.append("model_sha256 missing/invalid from snapshot hash")
            if base_ok:
                try:
                    measurements = measure_tps_ignore_eos(engine_dir, server_preset, port=port, probe_tokens=probe_tokens,
                                                         n_runs=n_probes, timeout=timeout)
                except Exception as exc:
                    base_reasons.append(f"measurement error: {str(exc)[:300]}")
                    base_ok = False
    except Exception as exc:
        base_ok = False
        measurements = []
        base_reasons = base_reasons or []
        base_reasons.append(f"model lock/open/quant/hash error: {str(exc)[:250]}")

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
