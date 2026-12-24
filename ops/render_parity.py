"""transformers vs llama-server (--jinja) prompt-render byte-diff (HIGH 3.3).

Renders the prompt (first message, add_generation_prompt=True) with
transformers apply_chat_template and with the llama.cpp server
POST {endpoint}/apply-template, then byte-compares. Raw mismatch records
the first differing offset + context; normalized comparison (BOM stripped,
line endings unified, outer whitespace stripped) is reported separately.
Exit codes: 0 = byte-equal, 1 = mismatch, 2 = server unreachable (skipped,
NOT a pass).

The API key is read from the env var named by --api-key-env, falling back
to "router_local_key" (then "router_api_key") in
C:\\Users\\User\\AppData\\Local\\LlamaForge\\config.json.

Pure helpers (normalize, first_diff, extract_prompt, compare_renders) are
stdlib-only and unit-tested under Python 3.13.

Usage:
  python ops/render_parity.py --dataset <jsonl> --model unsloth/Qwen3.5-4B
      --samples 5 --endpoint http://127.0.0.1:8180
      --server-model qwen35-4b-cyber-v1 --api-key-env SEC_BATTERY_API_KEY
      --out report.json
"""
import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_CONFIG = r"C:\Users\User\AppData\Local\LlamaForge\config.json"


def normalize_render(text):
    """Normalize BOM, line endings and outer whitespace only."""
    return text.replace("\ufeff", "").replace("\r\n", "\n").replace("\r", "\n").strip()


def first_diff(a, b):
    """First differing offset between two strings (None when identical)."""
    if a == b:
        return None
    n = min(len(a), len(b))
    offset = next((i for i in range(n) if a[i] != b[i]), n)
    return {"offset": offset, "a_char": a[offset] if offset < len(a) else None,
            "b_char": b[offset] if offset < len(b) else None,
            "a_context": a[max(0, offset - 40):offset + 40],
            "b_context": b[max(0, offset - 40):offset + 40]}


def extract_prompt(payload):
    """Extract the rendered prompt from a llama.cpp /apply-template response.

    Handles {"prompt": "..."}, {"text": "..."} and nested
    {"data": {"prompt": "..."}} / {"result": {"prompt": "..."}} shapes.
    Returns None when no prompt string is present.
    """
    if not isinstance(payload, dict):
        return None
    for key in ("prompt", "text"):
        if isinstance(payload.get(key), str):
            return payload[key]
    for nested in ("data", "result"):
        inner = payload.get(nested)
        if isinstance(inner, dict):
            for key in ("prompt", "text"):
                if isinstance(inner.get(key), str):
                    return inner[key]
    return None


def compare_renders(transformers_text, server_text):
    raw_equal = transformers_text == server_text
    return {"raw_equal": raw_equal,
            "normalized_equal": normalize_render(transformers_text) == normalize_render(server_text),
            "first_diff": first_diff(transformers_text, server_text)}


def unwrap_tokenizer(tokenizer):
    inner = getattr(tokenizer, "tokenizer", None)
    if inner is not None and hasattr(inner, "apply_chat_template"):
        return inner
    return tokenizer


def resolve_api_key(env_name, config_path=DEFAULT_CONFIG):
    if env_name:
        value = os.environ.get(env_name)
        if value:
            return value
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
    except (OSError, ValueError):
        return None
    return cfg.get("router_local_key") or cfg.get("router_api_key")


def server_apply_template(endpoint, messages, server_model=None, api_key=None, timeout=10):
    body = {"messages": messages}
    if server_model:
        body["model"] = server_model
    req = urllib.request.Request(
        endpoint.rstrip("/") + "/apply-template", method="POST",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json",
                 **({"Authorization": "Bearer " + api_key} if api_key else {})})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    prompt = extract_prompt(payload)
    if prompt is None:
        raise ValueError("unrecognized /apply-template response shape: %r" % (payload,))
    return prompt


def assistant_turn_suffix(tokenizer):
    """The template's own assistant end-of-turn suffix (e.g. '<|im_end|>\\n').

    Derived from the tokenizer's chat template, never hardcoded. The training
    layout appends this suffix after the assistant content; llama-server's
    /apply-template omits it on the last assistant message because the serving
    model itself generates it to close the turn. Full-conversation parity is
    therefore server_render + suffix == transformers_render.
    """
    probe = "PARITY_PROBE_7Q"
    try:
        pre = tokenizer.apply_chat_template([{"role": "user", "content": probe}],
                                            tokenize=False, add_generation_prompt=True)
        full = tokenizer.apply_chat_template(
            [{"role": "user", "content": probe}, {"role": "assistant", "content": probe}],
            tokenize=False, add_generation_prompt=False)
    except Exception:
        return None
    idx = full.rfind(probe)
    if idx < 0 or not full.startswith(pre):
        return None
    suffix = full[idx + len(probe):]
    return suffix or None


def full_close_equal(transformers_text, server_text, suffix):
    """True when the server render plus the template's assistant end-of-turn
    suffix reproduces the transformers render byte for byte."""
    return bool(suffix) and (server_text + suffix) == transformers_text


def file_sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def chat_template_sha256(tokenizer):
    import hashlib
    tmpl = getattr(tokenizer, "chat_template", None) or ""
    return hashlib.sha256(str(tmpl).encode("utf-8")).hexdigest()


def stratified_sample(rows, per_stratum=2):
    """Deterministic: for every stratum present (sorted), take up to per_stratum
    rows spread across that stratum (gate_20261224 round-2 MEDIUM)."""
    if per_stratum < 1:
        raise ValueError("per_stratum must be >= 1")
    by = {}
    for i, r in enumerate(rows):
        by.setdefault(str(r.get("stratum")), []).append(i)
    out = []
    for s in sorted(by):
        idxs = by[s]
        k = min(per_stratum, len(idxs))
        if k == len(idxs):
            pick = idxs
        elif k == 1:
            pick = [idxs[len(idxs) // 2]]
        else:
            pick = [idxs[round(j * (len(idxs) - 1) / (k - 1))] for j in range(k)]
        for i in pick:
            out.append((i, rows[i]))
    return out


def sample_rows(rows, samples):
    if samples < 1:
        raise ValueError("samples must be >= 1")
    if samples >= len(rows):
        return list(enumerate(rows))
    if samples == 1:
        return [(0, rows[0])]
    indices = [round(i * (len(rows) - 1) / (samples - 1)) for i in range(samples)]
    return [(i, rows[i]) for i in dict.fromkeys(indices)]


def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError("%s:%d: invalid JSON: %s" % (path, lineno, exc)) from exc
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--model", default="unsloth/Qwen3.5-4B")
    ap.add_argument("--samples", type=int, default=0,
                    help="legacy evenly-spaced sample count (0 = stratified per-stratum sampling)")
    ap.add_argument("--per-stratum", type=int, default=2)
    ap.add_argument("--endpoint", default="http://127.0.0.1:8180")
    ap.add_argument("--server-model", default="qwen35-4b-cyber-v1")
    ap.add_argument("--api-key-env", default="SEC_BATTERY_API_KEY")
    ap.add_argument("--out", default=None)
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    args = ap.parse_args(argv)
    try:
        rows = load_jsonl(args.dataset)
        if not rows:
            print("error: dataset is empty", file=sys.stderr)
            return 1
    except (OSError, ValueError) as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 1
    # Server reachability first: an unreachable server is a skip (exit 2),
    # never a pass, and must not be masked by a tokenizer failure.
    try:
        server_apply_template(args.endpoint, [{"role": "user", "content": "ping"}],
                              server_model=args.server_model,
                              api_key=resolve_api_key(args.api_key_env, args.config))
    except (OSError, ValueError, urllib.error.URLError) as exc:
        report = {"dataset": args.dataset, "model": args.model, "endpoint": args.endpoint,
                  "server_model": args.server_model, "requested_samples": args.samples,
                  "status": "skipped: server unreachable", "n_samples": 0, "results": [],
                  "error": str(exc)}
        if args.out:
            out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
            with open(out, "w", encoding="utf-8", newline="\n") as f:
                json.dump(report, f, indent=2, ensure_ascii=False); f.write("\n")
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 2
    try:
        from transformers import AutoTokenizer  # lazy: stdlib-only import for tests
        tokenizer = unwrap_tokenizer(AutoTokenizer.from_pretrained(args.model))
    except Exception as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 1
    try:
        sampled = (sample_rows(rows, args.samples) if args.samples > 0
                   else stratified_sample(rows, args.per_stratum))
    except (ValueError, AttributeError, TypeError) as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 1
    suffix = assistant_turn_suffix(tokenizer)
    results = []
    for index, row in sampled:
        messages = row.get("messages") or []
        if not messages:
            results.append({"index": index, "stratum": row.get("stratum"),
                            "source": row.get("source"), "raw_equal": False,
                            "normalized_equal": False, "error": "row has no messages",
                            "first_diff": None})
            continue
        transformers_text = tokenizer.apply_chat_template(messages[:1], tokenize=False,
                                                          add_generation_prompt=True)
        try:
            server_text = server_apply_template(args.endpoint, messages[:1],
                                                server_model=args.server_model,
                                                api_key=resolve_api_key(args.api_key_env, args.config))
        except Exception as exc:
            results.append({"index": index, "stratum": row.get("stratum"),
                            "source": row.get("source"), "raw_equal": False,
                            "normalized_equal": False, "error": str(exc), "first_diff": None})
            continue
        result = {"index": index, "stratum": row.get("stratum"), "source": row.get("source")}
        result.update(compare_renders(transformers_text, server_text))
        # full-conversation render parity too (assistant turn + EOS/stop tokens)
        try:
            full_t = tokenizer.apply_chat_template(messages, tokenize=False,
                                                   add_generation_prompt=False)
            full_s = server_apply_template(args.endpoint, messages,
                                           server_model=args.server_model,
                                           api_key=resolve_api_key(args.api_key_env, args.config))
            fc = compare_renders(full_t, full_s)
            result["full_raw_equal"] = fc["raw_equal"]
            result["full_normalized_equal"] = fc["normalized_equal"]
            result["full_first_diff"] = fc["first_diff"]
            result["full_close_equal"] = full_close_equal(full_t, full_s, suffix)
        except Exception as exc:
            result["full_raw_equal"] = False
            result["full_normalized_equal"] = False
            result["full_first_diff"] = None
            result["full_close_equal"] = False
            result["full_error"] = str(exc)
        results.append(result)
    all_pass = bool(results) and all(
        r.get("raw_equal") and (r.get("full_raw_equal") or r.get("full_close_equal"))
        for r in results)
    report = {"dataset": args.dataset, "model": args.model, "endpoint": args.endpoint,
              "server_model": args.server_model,
              "requested_samples": args.samples if args.samples > 0 else None,
              "per_stratum": args.per_stratum,
              "dataset_sha256": file_sha256(args.dataset),
              "chat_template_sha256": chat_template_sha256(tokenizer),
              "assistant_turn_suffix": suffix,
              "n_samples": len(results), "status": "pass" if all_pass else "fail",
              "pass_basis": "raw_equal AND (full_raw_equal OR full_close_equal): server render plus "
                             "the template's assistant end-of-turn suffix equals the transformers render",
              "full_raw_equal_all": bool(results) and all(r.get("full_raw_equal") for r in results),
              "full_close_equal_all": bool(results) and all(r.get("full_close_equal") for r in results),
              "results": results}
    if args.out:
        out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(report, f, indent=2, ensure_ascii=False); f.write("\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
