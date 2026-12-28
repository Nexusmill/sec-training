"""Budget-capped, fail-closed Kimi k3.2 flash teacher trace generator.

Targets ONLY tasks where local self-bootstrap failed (pass@8 == 0 or solvability
below the configured threshold). Dry-run is the default mode and makes zero
network calls: it prints and writes a G19 cost preview JSON before any request.
Every accepted trace is re-graded by the task's verifier and passes the post-filter.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import importlib
import json
import math
import os
import re
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "kimi_teacher.json"


class RefusalError(Exception):
    """Fail-closed refusal (budget cap, ToS, pilot gate, invalid config)."""


class _ServedBodyReadError(Exception):
    """Response headers were received (provider served), but body read or JSON parse failed."""

    def __init__(self, message, http_status=None, raw_len=None):
        super().__init__(message)
        self.http_status = http_status
        self.raw_len = raw_len


def load_config(path=None):
    p = Path(path) if path else DEFAULT_CONFIG_PATH
    with open(p, "r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    if not isinstance(cfg, dict):
        raise RefusalError("config must be a JSON object")
    validate_concurrency(cfg)
    return cfg


def _valid_number(value, minimum=0.0):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        fval = float(value)
    except (OverflowError, ValueError):
        return False
    return math.isfinite(fval) and fval >= minimum


_MAX_COUNT_INT = 1_000_000_000_000


def _valid_int(value, minimum=0):
    return (not isinstance(value, bool) and isinstance(value, int)
            and minimum <= value <= _MAX_COUNT_INT)


def validate_concurrency(config):
    val = config.get("concurrency_limit")
    if isinstance(val, bool) or not isinstance(val, int) or val < 1:
        raise ValueError(f"concurrency_limit must be a positive non-boolean integer: {val!r}")
    return val


def sha256_hex(data):
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def select_hard_tasks(tasks, config):
    """Keep only tasks where local self-bootstrap failed."""
    threshold = config.get("solvability_threshold", 0.0)
    if not _valid_number(threshold):
        raise RefusalError(f"invalid solvability_threshold: {threshold!r}")
    hard = []
    for t in tasks:
        if not isinstance(t, dict):
            raise RefusalError("each task must be a JSON object")
        pass8 = t.get("pass_at_8")
        solv = t.get("solvability")
        pass_failed = _valid_number(pass8) and pass8 == 0
        solv_failed = solv is not None and _valid_number(solv) and solv < threshold
        if pass_failed or solv_failed:
            hard.append(t)
    return hard


def estimate_task_tokens(task, config):
    in_raw = task.get("estimated_input_tokens")
    if in_raw is None:
        in_raw = config.get("default_estimated_input_tokens", 0)
    out_raw = task.get("estimated_output_tokens")
    if out_raw is None:
        out_raw = config.get("default_estimated_output_tokens", 0)
    cap = config.get("max_tokens")
    if not _valid_int(in_raw) or not _valid_int(out_raw) or not _valid_int(cap, 1):
        raise RefusalError(f"invalid token estimates: {in_raw!r}, {out_raw!r}, {cap!r}")
    prompt_chars = len(task.get("prompt", "")) if isinstance(task.get("prompt", ""), str) else 0
    prompt_floor = math.ceil(prompt_chars / 4.0)
    return int(max(in_raw, prompt_floor)), int(min(out_raw, cap))


def estimate_cost_usd(in_tokens, out_tokens, config):
    return (
        in_tokens / 1_000_000.0 * config["prompt_per_million_usd"]
        + out_tokens / 1_000_000.0 * config["completion_per_million_usd"]
    )


def build_cost_preview(tasks, config):
    """G19 cost preview computed locally with zero network calls."""
    for key in ("prompt_per_million_usd", "completion_per_million_usd", "cache_read_per_million_usd"):
        val = config.get(key)
        if not _valid_number(val):
            raise RefusalError(f"negative or invalid pricing for {key}: {val!r}")
    cap = config.get("budget_usd_cap")
    if not _valid_number(cap):
        raise RefusalError(f"invalid budget_usd_cap: {cap!r}")
    hard = select_hard_tasks(tasks, config)
    total_in = total_out = 0
    for t in hard:
        i, o = estimate_task_tokens(t, config)
        total_in += i
        total_out += o
    max_retries = config.get("max_retries", 0)
    if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
        raise RefusalError(f"invalid max_retries for preview: {max_retries!r}")
    max_attempts = max_retries + 1
    est_usd = estimate_cost_usd(total_in, total_out, config) * max_attempts
    preview = {
        "task_count": len(hard),
        "estimated_input_tokens": total_in,
        "estimated_output_tokens": total_out,
        "estimated_usd": est_usd,
        "max_attempts": max_attempts,
        "budget_usd_cap": cap,
        "model_id": config.get("model_id"),
        "prompt_per_million_usd": config.get("prompt_per_million_usd"),
        "completion_per_million_usd": config["completion_per_million_usd"],
        "cache_read_per_million_usd": config["cache_read_per_million_usd"],
    }
    if not math.isfinite(est_usd) or est_usd < 0 or est_usd > cap:
        raise RefusalError(f"estimated USD {est_usd:.6f} exceeds budget_usd_cap {cap}")
    return preview


# ---------------------------------------------------------------------------
# Post-filter helpers
# ---------------------------------------------------------------------------

def estimate_think_tokens(text):
    """Char/4 ESTIMATE of think tokens (used only when no tokenizer is injected)."""
    return len(text) / 4.0


def count_think_tokens(text, tokenizer=None):
    """Return (count, is_estimate): exact via injected tokenizer, else char/4 estimate."""
    if tokenizer is not None:
        return len(tokenizer.encode(text)), False
    return math.ceil(estimate_think_tokens(text)), True


def strip_code_blocks(text):
    return re.sub(r"```.*?```", "", text, flags=re.S)


def max_repeated_ngrams(text, n=8):
    words = text.split()
    counts = {}
    for i in range(0, max(0, len(words) - n + 1)):
        gram = " ".join(words[i:i + n])
        counts[gram] = counts.get(gram, 0) + 1
    return sum(1 for c in counts.values() if c > 1)


def _iter_decoded_strings(obj):
    if isinstance(obj, str):
        yield obj
        stripped = obj.strip()
        if stripped.startswith(("{", "[", '"')):
            try:
                parsed = json.loads(obj)
            except Exception:
                return
            if parsed != obj:
                yield from _iter_decoded_strings(parsed)
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _iter_decoded_strings(v)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            yield from _iter_decoded_strings(item)


def contains_preset_echo(text, config):
    if not isinstance(text, str) or not text:
        return False
    norm = re.sub(r"\s+", " ", text)
    try:
        return any(re.search(pat, text, flags=re.I) or re.search(pat, norm, flags=re.I)
                   for pat in config.get("preset_echo_patterns", []))
    except re.error:
        return False


def strip_persona_wrapper(text, config):
    for pat in config.get("persona_wrapper_patterns", []):
        text = re.sub(pat, "", text, flags=re.I)
    return text.strip()


def format_qwen_trace(think, final_answer):
    return "<think>\n" + think.strip() + "\n</think>\n" + final_answer.strip()


def verify_roundtrip(text, tokenizer):
    """Prompt-tokenizer round-trip property using an injected encode/decode tokenizer."""
    return tokenizer.decode(tokenizer.encode(text)) == text


def _tool_name_from_entry(entry):
    if not isinstance(entry, dict):
        return "__invalid_tool_entry__"
    fn = entry.get("function", entry)
    if not isinstance(fn, dict):
        return "__invalid_tool_function__"
    name = fn.get("name")
    return name if isinstance(name, str) and name else "__missing_tool_name__"


def _extract_tool_names_from_content(content):
    names = []
    if content.count("<tool_call>") != content.count("</tool_call>"):
        return ["__unclosed_tool_call__"]
    for m in re.finditer(r"<tool_call>\s*(.*?)\s*</tool_call>", content, flags=re.S):
        try:
            obj = json.loads(m.group(1))
        except json.JSONDecodeError:
            return names + ["__invalid_json__"]
        if not isinstance(obj, dict):
            names.append("__invalid_tool_container__")
            continue
        if "tool_calls" in obj:
            calls = obj["tool_calls"]
            if not isinstance(calls, list) or not calls:
                names.append("__invalid_tool_container__")
            else:
                for c in calls:
                    names.append(_tool_name_from_entry(c))
        else:
            names.append(_tool_name_from_entry(obj))
    return names


def _tool_call_key(entry):
    if not isinstance(entry, dict):
        return None
    fn = entry.get("function", entry)
    if not isinstance(fn, dict):
        return None
    args = fn.get("arguments")
    if isinstance(args, str):
        try:
            args_norm = json.dumps(json.loads(args), sort_keys=True)
        except Exception:
            args_norm = args
    else:
        args_norm = json.dumps(args, sort_keys=True, default=str)
    return (fn.get("name"), args_norm)


def _extract_embedded_tool_keys(content):
    keys = set()
    for m in re.finditer(r"<tool_call>\s*(.*?)\s*</tool_call>", content, flags=re.S):
        try:
            obj = json.loads(m.group(1))
        except Exception:
            continue
        entries = (obj.get("tool_calls")
                   if isinstance(obj, dict) and isinstance(obj.get("tool_calls"), list)
                   else [obj])
        for e in entries:
            k = _tool_call_key(e)
            if k is not None:
                keys.add(k)
    return keys


def post_filter_trace(reasoning, content, message, config, tokenizer=None):
    """Return (ok, reason, formatted). Enforce every post-filter rule from config."""
    if (content is not None and not isinstance(content, str)) or (
            reasoning is not None and not isinstance(reasoning, str)):
        return False, "malformed_response", ""
    content = content or ""
    reasoning = reasoning or ""
    if not isinstance(message if message is not None else {}, dict):
        return False, "malformed_response", ""
    final_answer = strip_persona_wrapper(content, config)
    think = reasoning.strip()
    if "<think>" in content or "</think>" in content:
        if content.count("<think>") > 1 or content.count("</think>") > 1:
            return False, "multiple_think_blocks", ""
        if "<think>" not in content or "</think>" not in content or content.index("</think>") < content.index("<think>"):
            return False, "unclosed_think", ""
        inner = content[content.index("<think>") + len("<think>"):content.index("</think>")]
        after = content[content.index("</think>") + len("</think>"):]
        think = (think or inner).strip()
        final_answer = strip_persona_wrapper(after, config)
    think = re.sub(r"</?think>", "", think).strip()
    final_answer = re.sub(r"</?think>", "", final_answer).strip()
    if not think:
        return False, "empty_think", ""
    if not final_answer:
        return False, "empty_final_answer", ""

    n_think, _is_est = count_think_tokens(think, tokenizer=tokenizer)
    if n_think > config["think_max_tokens"]:
        return False, "think_too_long", ""

    non_code_think = strip_code_blocks(think).strip()
    ratio = len(non_code_think) / max(1, len(final_answer))
    if ratio > config["non_code_think_final_ratio_max"]:
        return False, "think_final_ratio", ""

    if max_repeated_ngrams(think, n=8) > config["repeated_ngram_max"]:
        return False, "repeated_8grams", ""

    expected_tools = set(config["expected_tool_names"])
    tool_names = (_extract_tool_names_from_content(final_answer)
                  + _extract_tool_names_from_content(think))
    raw_tool_calls = (message or {}).get("tool_calls")
    if raw_tool_calls is not None:
        if not isinstance(raw_tool_calls, list):
            return False, "non_qwen_tool_schema", ""
        for tc in raw_tool_calls:
            tool_names.append(_tool_name_from_entry(tc))
    for name in tool_names:
        if not isinstance(name, str) or name not in expected_tools:
            return False, "non_qwen_tool_schema", ""
    if raw_tool_calls:
        seen_keys = _extract_embedded_tool_keys(final_answer)
        to_append = []
        for tc in raw_tool_calls:
            k = _tool_call_key(tc)
            if k is not None and k in seen_keys:
                continue
            if k is not None:
                seen_keys.add(k)
            to_append.append(tc)
        if to_append:
            rendered_calls = "\n".join(
                "<tool_call>\n" + json.dumps(tc, ensure_ascii=False) + "\n</tool_call>"
                for tc in to_append
            )
            final_answer = (final_answer + "\n" + rendered_calls).strip()

    # Post-append final allowlist validation over every <tool_call> block present in final answer/think
    final_tool_names = (_extract_tool_names_from_content(final_answer)
                        + _extract_tool_names_from_content(think))
    for name in final_tool_names:
        if not isinstance(name, str) or name not in expected_tools:
            return False, "non_qwen_tool_schema", ""

    combined = think + "\n" + final_answer
    for pat in config.get("preset_echo_patterns", []):
        if re.search(pat, combined, flags=re.I):
            return False, "preset_echo", ""
    for pat in config["meta_policy_patterns"]:
        if re.search(pat, combined, flags=re.I):
            return False, "meta_policy_leak", ""

    decoded_strings = list(_iter_decoded_strings(raw_tool_calls)) if raw_tool_calls else []
    for m in re.finditer(r"<tool_call>\s*(.*?)\s*</tool_call>", final_answer, flags=re.S):
        try:
            obj = json.loads(m.group(1))
        except Exception:
            continue
        decoded_strings.extend(_iter_decoded_strings(obj))
    for s in decoded_strings:
        s_norm = re.sub(r"\s+", " ", s)
        for pat in config.get("preset_echo_patterns", []):
            if re.search(pat, s, flags=re.I) or re.search(pat, s_norm, flags=re.I):
                return False, "preset_echo", ""
        for pat in config["meta_policy_patterns"]:
            if re.search(pat, s, flags=re.I) or re.search(pat, s_norm, flags=re.I):
                return False, "meta_policy_leak", ""
    if "<think>" in final_answer or "</think>" in final_answer:
        return False, "malformed_trace", ""

    return True, "ok", format_qwen_trace(think, final_answer)


# ---------------------------------------------------------------------------
# Gates: ToS and 20-trace pilot scale-up
# ---------------------------------------------------------------------------

def tos_authorized(config, ack_tos_risk=False):
    # Runtime consent ONLY: config owner_ack_tos_risk_signoff is never an authorization source.
    return (
        config.get("tos_sft_allowed_verified") is True
        or ack_tos_risk is True
    )


def validate_tos_fields(config):
    for key in ("tos_sft_allowed_verified", "owner_ack_tos_risk_signoff"):
        if key in config and not isinstance(config[key], bool):
            raise RefusalError(f"{key} must be a JSON boolean, got {config[key]!r}")
    for key in ("owner_ack_tos_quote", "owner_ack_tos_date"):
        if key in config and config[key] is not None and not isinstance(config[key], str):
            raise RefusalError(f"{key} must be a string when present")


def _validate_regex_list(patterns, field_name):
    if not isinstance(patterns, list) or any(not isinstance(p, str) for p in patterns):
        raise RefusalError(f"{field_name} must be a list of strings")
    try:
        for pat in patterns:
            re.compile(pat)
    except re.error as exc:
        raise RefusalError(f"invalid regex in {field_name}: {exc}") from exc


def validate_post_filter_config(config):
    if not _valid_int(config.get("think_max_tokens")):
        raise RefusalError(f"invalid think_max_tokens: {config.get('think_max_tokens')!r}")
    if not _valid_number(config.get("non_code_think_final_ratio_max")):
        raise RefusalError("invalid non_code_think_final_ratio_max")
    if not _valid_int(config.get("repeated_ngram_max")):
        raise RefusalError(f"invalid repeated_ngram_max: {config.get('repeated_ngram_max')!r}")
    _validate_regex_list(config.get("meta_policy_patterns"), "meta_policy_patterns")
    for opt_key in ("preset_echo_patterns", "persona_wrapper_patterns"):
        if opt_key in config:
            _validate_regex_list(config[opt_key], opt_key)
    tools = config.get("expected_tool_names")
    if not isinstance(tools, list) or any(not isinstance(t, str) for t in tools):
        raise RefusalError("expected_tool_names must be a list of strings")
    prefixes = config.get("allowed_model_prefixes")
    if prefixes is not None and (not isinstance(prefixes, list) or any(not isinstance(p, str) for p in prefixes)):
        raise RefusalError("allowed_model_prefixes must be a list of strings")
    if "allowed_model_patterns" in config and config["allowed_model_patterns"] is not None:
        _validate_regex_list(config["allowed_model_patterns"], "allowed_model_patterns")


def validate_runtime_config(config):
    if not isinstance(config.get("model_id"), str) or not config["model_id"]:
        raise RefusalError("model_id must be a non-empty string")
    if not isinstance(config.get("system_prompt"), str):
        raise RefusalError("system_prompt must be a string")
    if not isinstance(config.get("endpoint_url"), str) or not config["endpoint_url"]:
        raise RefusalError("endpoint_url must be a non-empty string")
    if not _valid_int(config.get("max_tokens"), 1):
        raise RefusalError(f"max_tokens must be a positive integer: {config.get('max_tokens')!r}")
    if not _valid_int(config.get("max_retries"), 0):
        raise RefusalError(f"max_retries must be a non-negative integer: {config.get('max_retries')!r}")
    if not _valid_number(config.get("backoff_base_seconds", 1.0)):
        raise RefusalError("backoff_base_seconds must be finite and non-negative")
    if not _valid_int(config.get("pilot_max_tasks")):
        raise RefusalError(f"invalid pilot_max_tasks: {config.get('pilot_max_tasks')!r}")
    for cap_key in ("budget_usd_cap", "pilot_budget_usd_cap"):
        if not _valid_number(config.get(cap_key)):
            raise RefusalError(f"invalid {cap_key}: {config.get(cap_key)!r}")
    for price_key in ("prompt_per_million_usd", "completion_per_million_usd", "cache_read_per_million_usd"):
        if not _valid_number(config.get(price_key)):
            raise RefusalError(f"invalid or missing pricing for {price_key}")
    pass_min = config.get("verifier_pass_rate_min")
    if not _valid_number(pass_min) or pass_min > 1:
        raise RefusalError(f"invalid verifier_pass_rate_min: {pass_min!r}")
    for gate_key in ("mean_completion_tokens_max", "billed_cost_multiplier_max"):
        if not _valid_number(config.get(gate_key)):
            raise RefusalError(f"invalid {gate_key}: {config.get(gate_key)!r}")


def check_scale_up_gate(stats, config):
    """4-part scale-up gate. stats: dict with preset_echo_artifacts, verifier_pass_rate,
    mean_completion_tokens, billed_cost_usd, g19_estimate_usd. Returns (ok, reasons)."""
    if not isinstance(stats, dict):
        return False, ["preset_echo_artifacts", "verifier_pass_rate", "mean_completion_tokens", "billed_cost"]
    reasons = []
    echo = stats.get("preset_echo_artifacts", 0)
    if isinstance(echo, bool) or not isinstance(echo, int) or echo != 0:
        reasons.append("preset_echo_artifacts")
    pass_rate = stats.get("verifier_pass_rate", 0.0)
    pass_min = config.get("verifier_pass_rate_min")
    if not _valid_number(pass_rate) or pass_rate > 1 or not _valid_number(pass_min) or pass_rate < pass_min:
        reasons.append("verifier_pass_rate")
    mean_comp = stats.get("mean_completion_tokens")
    mean_max = config.get("mean_completion_tokens_max")
    if not _valid_number(mean_comp) or not _valid_number(mean_max) or mean_comp > mean_max:
        reasons.append("mean_completion_tokens")
    billed = stats.get("billed_cost_usd")
    est = stats.get("g19_estimate_usd")
    mult = config.get("billed_cost_multiplier_max")
    if (not _valid_number(billed) or not _valid_number(est) or not _valid_number(mult)
            or billed > mult * est):
        reasons.append("billed_cost")
    return (len(reasons) == 0, reasons)


def _pilot_config_fingerprint(config):
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), default=str)
    return sha256_hex(canonical)


def load_valid_pilot_artifact(path, config):
    if not path:
        return False, "no_pilot_artifact"
    p = Path(path)
    if not p.is_file():
        return False, "no_pilot_artifact"
    try:
        art = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return False, "unreadable_pilot_artifact"
    if not isinstance(art, dict):
        return False, "unreadable_pilot_artifact"
    tc = art.get("task_count", 0)
    ac = art.get("accepted_count", 0)
    pmax = config.get("pilot_max_tasks")
    if (not _valid_int(pmax) or not _valid_int(tc) or tc < pmax
            or not _valid_int(ac) or ac < pmax):
        return False, "pilot_too_small"
    if (art.get("model_id") != config.get("model_id")
            or art.get("endpoint_url") != config.get("endpoint_url")
            or not isinstance(art.get("config_sha256"), str)
            or art.get("config_sha256") != _pilot_config_fingerprint(config)):
        return False, "pilot_identity_mismatch"
    ok, _ = check_scale_up_gate(art.get("stats", {}), config)
    if not ok:
        return False, "pilot_gate_failed"
    # Cross-check self-reported counts against sibling pilot logs (one raw row per settled task, one accepted row per accepted trace).
    acc_log = p.parent / "accepted.jsonl"
    raw_log = p.parent / "raw_log.jsonl"
    if not acc_log.is_file() or not raw_log.is_file():
        return False, "pilot_logs_missing"
    try:
        n_acc = sum(1 for line in acc_log.read_text(encoding="utf-8").splitlines() if line.strip())
        n_raw = sum(1 for line in raw_log.read_text(encoding="utf-8").splitlines() if line.strip())
    except OSError:
        return False, "pilot_log_mismatch"
    if n_acc != ac or n_raw != tc:
        return False, "pilot_log_mismatch"
    return True, "ok"


# ---------------------------------------------------------------------------
# HTTP transport with retries/backoff and concurrency limit
# ---------------------------------------------------------------------------

def default_transport(url, payload, api_key=None, timeout=120.0):
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    try:
        # Pre-response connection failures (URLError etc. raised before headers) propagate normally.
        resp = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as exc:
        try:
            body = json.loads(exc.read().decode("utf-8"))
        except Exception:
            body = {}
        return exc.code, body
    with resp:
        status = resp.getcode()
        try:
            raw = resp.read()
        except Exception as exc:
            raise _ServedBodyReadError(
                f"HTTP {status} response served but body read failed: {type(exc).__name__}",
                http_status=status) from exc
        try:
            return status, json.loads(raw.decode("utf-8"))
        except Exception as exc:
            raise _ServedBodyReadError(
                f"HTTP {status} response served but body parse failed: {type(exc).__name__}",
                http_status=status, raw_len=len(raw)) from exc


def request_with_retries(transport, url, payload, config, api_key=None, sleep=None,
                         before_attempt=None, after_attempt=None):
    sleep = sleep or time.sleep
    max_retries = config["max_retries"]
    if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
        raise ValueError(f"max_retries must be a non-negative integer: {max_retries!r}")
    backoff = config.get("backoff_base_seconds", 1.0)
    if not _valid_number(backoff):
        raise ValueError(f"backoff_base_seconds must be finite and non-negative: {backoff!r}")
    attempt = 0
    last_result = None
    while True:
        if before_attempt is not None and not before_attempt(attempt):
            if last_result is not None:
                return last_result
            return 0, {"error": "budget_cap", "stopped": True}
        try:
            status, data = transport(url, payload, api_key)
            last_result = (status, data)
        except Exception as exc:
            if after_attempt is not None:
                if isinstance(exc, _ServedBodyReadError):
                    after_attempt(attempt, {"__served_unparsed__": True, "http_status": exc.http_status})
                else:
                    after_attempt(attempt, None)
            if attempt >= max_retries:
                return 0, {"error": "transport_exception", "exception": type(exc).__name__}
            if before_attempt is not None and not before_attempt(attempt + 1):
                return 0, {"error": "transport_exception", "exception": type(exc).__name__}
            sleep(float(backoff) * (2 ** attempt))
            attempt += 1
            continue
        if after_attempt is not None:
            after_attempt(status, data)
        if isinstance(status, int) and (status == 429 or 500 <= status < 600):
            if attempt >= max_retries:
                return status, data
            if before_attempt is not None and not before_attempt(attempt + 1):
                return status, data
            delay = float(backoff) * (2 ** attempt)
            sleep(delay)
            attempt += 1
            continue
        return status, data


def _build_payload(task, config):
    return {
        "model": config["model_id"],
        "max_tokens": config["max_tokens"],
        "messages": [
            {"role": "system", "content": config["system_prompt"]},
            {"role": "user", "content": task["prompt"]},
        ],
    }


def resolve_verifier(verifier, config):
    if callable(verifier):
        return verifier
    spec = verifier if verifier is not None else config.get("verifier")
    if isinstance(spec, str) and ":" in spec:
        mod_name, fn_name = spec.split(":", 1)
        if not mod_name or not fn_name:
            return None
        try:
            fn = getattr(importlib.import_module(mod_name), fn_name)
        except (ImportError, AttributeError, ValueError, TypeError):
            return None
        return fn if callable(fn) else None
    return None


def model_family_authorized(model_resp, config):
    if not isinstance(model_resp, str) or not model_resp or any(ch.isspace() for ch in model_resp):
        return False
    prefixes = config.get("allowed_model_prefixes")
    if prefixes:
        return isinstance(prefixes, list) and any(
            isinstance(p, str) and p and (
                model_resp == p or model_resp.startswith(p + "-") or model_resp.startswith(p + "/")
            )
            for p in prefixes
        )
    patterns = config.get("allowed_model_patterns")
    if patterns:
        return isinstance(patterns, list) and any(
            isinstance(pat, str) and re.fullmatch(pat, model_resp) for pat in patterns
        )
    if model_resp == config.get("model_id"):
        return True
    allowed_ids = config.get("allowed_model_ids")
    if allowed_ids is not None:
        return isinstance(allowed_ids, list) and model_resp in allowed_ids
    family = config.get("expected_model_family")
    if not isinstance(family, str) or not family:
        return False
    expected_id = config.get("model_id")
    if isinstance(expected_id, str) and "/" in expected_id and "/" in model_resp:
        if model_resp.split("/", 1)[0] != expected_id.split("/", 1)[0]:
            return False
    base = model_resp.rsplit("/", 1)[-1]
    return base == family


def _usage_fields(data, config):
    data = data if isinstance(data, dict) else {}
    usage_raw = data.get("usage")
    if not isinstance(usage_raw, dict):
        raise ValueError("missing or non-object usage in response")
    usage = usage_raw
    details_raw = usage.get("completion_tokens_details")
    if "completion_tokens_details" in usage and not isinstance(details_raw, dict):
        raise ValueError(f"invalid completion_tokens_details container: {details_raw!r}")
    details = details_raw if isinstance(details_raw, dict) else {}
    reasoning_tokens = details.get("reasoning_tokens", 0)
    if not _valid_int(reasoning_tokens):
        raise ValueError(f"invalid reasoning_tokens: {reasoning_tokens!r}")
    billed = usage.get("cost")
    if billed is not None and not _valid_number(billed):
        raise ValueError(f"invalid usage cost: {billed!r}")
    pt = usage.get("prompt_tokens")
    ct = usage.get("completion_tokens")
    if not _valid_int(pt) or not _valid_int(ct):
        raise ValueError("invalid usage token counts")
    if billed is None:
        billed = estimate_cost_usd(int(pt), int(ct), config)
    if not _valid_number(billed):
        raise ValueError("non-finite computed billed cost")
    return int(reasoning_tokens), float(billed), usage


# ---------------------------------------------------------------------------
# Generation driver
# ---------------------------------------------------------------------------

def run_generation(config, tasks, *, execute=False, verifier=None, tokenizer=None,
                   transport=None, output_dir=None, ack_tos_risk=False,
                   pilot_artifact_path=None, sleep=None, api_key=None, preview_path=None):
    concurrency = validate_concurrency(config)
    validate_tos_fields(config)
    validate_runtime_config(config)
    validate_post_filter_config(config)
    out_dir = Path(output_dir) if output_dir else Path("work") / "kimi_teacher"
    out_dir.mkdir(parents=True, exist_ok=True)
    hard_tasks = select_hard_tasks(tasks, config)

    # Select the SAME effective budget cap for dry-run preview and live execution.
    n_pilot = config.get("pilot_max_tasks")
    effective_cap = config.get("budget_usd_cap")
    if not _valid_int(n_pilot) or not _valid_number(effective_cap) or not _valid_number(config.get("pilot_budget_usd_cap")):
        raise RefusalError("budget caps and pilot_max_tasks must be finite and non-negative")
    is_pilot_run = len(hard_tasks) <= n_pilot
    if is_pilot_run:
        effective_cap = min(effective_cap, config["pilot_budget_usd_cap"])
    preview_cfg = dict(config)
    preview_cfg["budget_usd_cap"] = effective_cap
    preview = build_cost_preview(hard_tasks, preview_cfg)

    if not execute:
        pv_path = Path(preview_path) if preview_path else out_dir / "cost_preview.json"
        pv_path.parent.mkdir(parents=True, exist_ok=True)
        pv_path.write_text(json.dumps(preview, indent=2), encoding="utf-8")
        print(json.dumps(preview, indent=2))
        return {"mode": "dry-run", "preview": preview, "preview_path": str(pv_path), "network_calls": 0}

    runtime_ack = ack_tos_risk is True
    if not tos_authorized(config, ack_tos_risk=runtime_ack):
        raise RefusalError("ToS authorization failed: pass explicit runtime --ack-tos-risk (or ack_tos_risk=True) for live --execute when tos_sft_allowed_verified is false")

    verifier_fn = resolve_verifier(verifier, config)
    if verifier_fn is None:
        raise RefusalError("a valid verifier is required for live --execute")

    for t in hard_tasks:
        if not isinstance(t.get("prompt"), str) or not t["prompt"].strip():
            raise RefusalError("every hard task must include a non-empty string prompt")

    if not is_pilot_run:
        ok_p, why = load_valid_pilot_artifact(pilot_artifact_path, config)
        if not ok_p:
            raise RefusalError(f"refusing scale-up beyond {n_pilot} tasks: {why}")

    manifest_base = {
        "owner_ack_tos_quote": "",
        "tos_sft_allowed_verified": config.get("tos_sft_allowed_verified") is True,
        "cli_ack_tos_flag": runtime_ack is True,
        "ack_tos_risk_flag": ack_tos_risk is True,
        "tos_authorization_basis": ("tos_sft_verified" if config.get("tos_sft_allowed_verified") is True
                                    else "runtime_ack_tos"),
        "model_id": config["model_id"],
    }

    raw_path = out_dir / "raw_log.jsonl"
    acc_path = out_dir / "accepted.jsonl"
    rej_path = out_dir / "rejected.jsonl"
    for p in (raw_path, acc_path, rej_path):
        if p.exists():
            p.unlink()

    transport = transport or default_transport
    api_key = api_key or os.environ.get("OPENROUTER_API_KEY")
    url = config["endpoint_url"]

    state = {"spend": 0.0, "reserved": 0.0, "accepted": 0, "rejected": 0,
             "completion_tokens": [], "billed": 0.0, "preset_echo_artifacts": 0,
             "provider_reported": 0.0, "conservative_spend": 0.0, "estimated_spend": 0.0,
             "task_errors": 0}
    lock = threading.Lock()
    stop = {"flag": False, "reason": None}
    sem = threading.BoundedSemaphore(concurrency)

    def reject(rec, reason, preset_echo=False):
        with lock:
            state["rejected"] += 1
            if preset_echo or reason == "preset_echo":
                state["preset_echo_artifacts"] += 1
            with open(rej_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({**rec, "verdict": "rejected", "reason": reason}) + "\n")

    def note_spend_locked(cons_charge, prov_cost=None):
        # Lock held. Only provider usage.cost enters provider_reported; estimates use estimated_spend.
        # state["billed"] is cap-enforced spend (<= effective_cap); conservative_spend is unclamped audit.
        state["conservative_spend"] += cons_charge
        if prov_cost is not None:
            state["provider_reported"] += prov_cost
        state["estimated_spend"] += max(0.0, cons_charge - (prov_cost or 0.0))
        state["billed"] = min(effective_cap, state["conservative_spend"])
        state["spend"] = state["billed"]
        if state["conservative_spend"] > effective_cap and not stop["flag"]:
            stop["flag"] = True
            stop["reason"] = "budget_cap"

    def handle_task(task):
        tid = task.get("id", task.get("task_id", ""))
        est_in, _est_out = estimate_task_tokens(task, config)
        price_in = config["prompt_per_million_usd"] / 1_000_000.0
        price_out = config["completion_per_million_usd"] / 1_000_000.0
        in_cost = est_in * price_in
        with lock:
            if stop["flag"]:
                return
            rem = effective_cap - state["billed"] - state["reserved"]
            if rem <= 0 or not _valid_number(in_cost) or in_cost > rem:
                stop["flag"] = True
                stop["reason"] = "budget_cap"
                return
            out_budget_usd = rem - in_cost
            max_out_budget = int(out_budget_usd / price_out) if price_out > 0 else config["max_tokens"]
            eff_max_tokens = min(config["max_tokens"], max_out_budget)
            if eff_max_tokens < 1:
                stop["flag"] = True
                stop["reason"] = "budget_cap"
                return
            # Reserve the worst-case cost of the budget-bounded max_tokens sent to the provider.
            est_next = in_cost + eff_max_tokens * price_out
            if not _valid_number(est_next) or state["billed"] + state["reserved"] + est_next > effective_cap:
                stop["flag"] = True
                stop["reason"] = "budget_cap"
                return
            state["reserved"] += est_next
            hold_state = {"amount": est_next}
        settled = False
        try:
            with sem:
                with lock:
                    if stop["flag"]:
                        return
                    if state["conservative_spend"] + state["reserved"] > effective_cap:
                        stop["flag"] = True
                        stop["reason"] = "budget_cap"
                        return
                payload = _build_payload(task, config)
                payload["max_tokens"] = eff_max_tokens
                def before_attempt_cb(attempt_idx):
                    # Ensure exactly ONE unsettled hold est_next for the upcoming attempt and verify
                    # completed_spend + all outstanding holds (no double count with settled spend) <= cap.
                    with lock:
                        if stop["flag"]:
                            return False
                        if hold_state["amount"] == 0.0:
                            if state["conservative_spend"] + state["reserved"] + est_next > effective_cap:
                                if not stop["flag"]:
                                    stop["flag"] = True
                                    stop["reason"] = "budget_cap"
                                return False
                            state["reserved"] += est_next
                            hold_state["amount"] = est_next
                        if state["conservative_spend"] + state["reserved"] > effective_cap + 1e-12:
                            if not stop["flag"]:
                                stop["flag"] = True
                                stop["reason"] = "budget_cap"
                            return False
                        return True

                def after_attempt_cb(resp_status, resp_data):
                    prov_cost = None
                    cons_charge = None
                    if isinstance(resp_data, dict) and resp_data.get("__served_unparsed__") is True:
                        # Served HTTP response but unreadable body: provider likely billed; book the exact
                        # reservation already held (never $0, never above reservation); no provider cost known.
                        cons_charge = float(est_next)
                    if isinstance(resp_data, dict):
                        u = resp_data.get("usage")
                        if isinstance(u, dict) and _valid_number(u.get("cost")):
                            prov_cost = float(u["cost"])
                            cons_charge = prov_cost
                    if cons_charge is None and resp_data is None:
                        # Dispatched request outcome is ambiguous (may have reached/billed provider):
                        # book exact held conservative reservation, never $0. Pre-dispatch stopped never gets here.
                        cons_charge = float(est_next)
                    if cons_charge is None:
                        try:
                            _rt_c, comp_billed, _u_c = _usage_fields(resp_data, config)
                            cons_charge = float(comp_billed)
                        except ValueError:
                            cons_charge = float(est_next)
                    with lock:
                        # Settle this attempt: convert/release its own unsettled hold atomically with booking spend.
                        release = min(hold_state["amount"], est_next)
                        hold_state["amount"] = max(0.0, hold_state["amount"] - release)
                        state["reserved"] = max(0.0, state["reserved"] - release)
                        note_spend_locked(cons_charge, prov_cost)

                try:
                    status, data = request_with_retries(
                        transport, url, payload, config, api_key, sleep=sleep,
                        before_attempt=before_attempt_cb, after_attempt=after_attempt_cb)
                except Exception as exc:
                    status, data = 0, {"error": "transport_exception", "exception": type(exc).__name__}
            data_dict = data if isinstance(data, dict) else {}
            if data_dict.get("stopped") is True:
                return
            model_raw = data_dict.get("model")
            model_resp = model_raw if isinstance(model_raw, str) else ""
            choices = data_dict.get("choices")
            msg = {}
            shape_ok = True
            if not isinstance(data, dict) or not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                shape_ok = False
            else:
                msg_raw = choices[0].get("message")
                if not isinstance(msg_raw, dict):
                    shape_ok = False
                else:
                    msg = msg_raw
            reasoning_raw = msg.get("reasoning")
            content_raw = msg.get("content")
            reasoning = reasoning_raw if isinstance(reasoning_raw, str) else ""
            content = content_raw if isinstance(content_raw, str) else ""
            if (reasoning_raw is not None and not isinstance(reasoning_raw, str)) or (
                    content_raw is not None and not isinstance(content_raw, str)):
                shape_ok = False
            usage_val = data_dict.get("usage")
            echo_hit = (contains_preset_echo(reasoning, config) or contains_preset_echo(content, config)
                        or any(contains_preset_echo(s, config)
                               for s in _iter_decoded_strings(msg.get("tool_calls"))))
            if not isinstance(usage_val, dict):
                shape_ok = False
            try:
                reasoning_tokens, billed, usage = _usage_fields(data_dict, config)
                usage_bad = False
            except ValueError:
                raw_details = usage_val.get("completion_tokens_details") if isinstance(usage_val, dict) else {}
                raw_rt = raw_details.get("reasoning_tokens", 0) if isinstance(raw_details, dict) else 0
                reasoning_tokens = raw_rt if isinstance(raw_rt, int) and not isinstance(raw_rt, bool) else 0
                billed, usage = float(est_next), (usage_val if isinstance(usage_val, dict) else {})
                usage_bad = True
            raw_rec = {
                "task_id": tid,
                "model_response": model_resp,
                "status": status,
                "reasoning": reasoning,
                "content": content,
                "reasoning_tokens": reasoning_tokens,
                "prompt_sha256": sha256_hex(str(task.get("prompt", ""))),
                "response_sha256": sha256_hex(json.dumps(data, sort_keys=True, default=str)),
                "usage": usage,
            }
            with lock:
                state["reserved"] = max(0.0, state["reserved"] - hold_state["amount"])
                hold_state["amount"] = 0.0
                settled = True
                with open(raw_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(raw_rec) + "\n")

            if status != 200:
                reject(raw_rec, "transport_error" if status == 0 else f"http_status_{status}", echo_hit)
                return
            if usage_bad:
                reject(raw_rec, "invalid_usage", echo_hit)
                return
            if not isinstance(model_raw, str) or not model_raw or not model_family_authorized(model_resp, config):
                reject(raw_rec, "model_family_mismatch", echo_hit)
                return
            if not shape_ok:
                reject(raw_rec, "malformed_response", echo_hit)
                return
            ok_f, why_f, formatted = post_filter_trace(reasoning, content, msg, config, tokenizer=tokenizer)
            if not ok_f:
                reject(raw_rec, why_f, echo_hit)
                return
            if echo_hit:
                reject(raw_rec, "preset_echo", True)
                return
            body = formatted[len("<think>\n"):] if formatted.startswith("<think>\n") else formatted
            think_text, sep, final_answer = body.partition("\n</think>\n")
            if not sep:
                reject(raw_rec, "malformed_trace", echo_hit)
                return
            try:
                v_ok = bool(verifier_fn(task, final_answer))
            except Exception:
                reject(raw_rec, "verifier_error", echo_hit)
                return
            if not v_ok:
                reject(raw_rec, "verifier_failed", echo_hit)
                return
            with lock:
                state["accepted"] += 1
                completion = usage.get("completion_tokens")
                if _valid_int(completion):
                    state["completion_tokens"].append(completion)
                with open(acc_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps({
                        "task_id": tid,
                        "text": formatted,
                        "think": think_text,
                        "final_answer": final_answer,
                        "model_response": model_resp,
                        "prompt_sha256": raw_rec["prompt_sha256"],
                        "response_sha256": raw_rec["response_sha256"],
                        "reasoning_tokens": reasoning_tokens,
                        "verdict": "accepted",
                    }) + "\n")
        finally:
            if not settled:
                with lock:
                    state["reserved"] = max(0.0, state["reserved"] - hold_state["amount"])
                    hold_state["amount"] = 0.0

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [pool.submit(handle_task, t) for t in hard_tasks]
        for f, t in zip(futs, hard_tasks):
            try:
                f.result()
            except Exception as exc:
                tid = t.get("id", t.get("task_id", "")) if isinstance(t, dict) else ""
                with lock:
                    state["task_errors"] += 1
                    if not stop["flag"]:
                        stop["flag"] = True
                        stop["reason"] = "task_error"
                reject({"task_id": tid, "error": type(exc).__name__}, "task_error")

    comp = state["completion_tokens"]
    mean_comp = (sum(comp) / len(comp)) if comp else 0.0
    manifest = {
        **manifest_base,
        "mode": "execute",
        "preview": preview,
        "task_count": len(hard_tasks),
        "accepted_count": state["accepted"],
        "rejected_count": state["rejected"],
        "cumulative_spend_usd": state["billed"],
        "provider_reported_cost_usd": state["provider_reported"],
        "estimated_spend_usd": state["estimated_spend"],
        "conservative_spend_usd": state["conservative_spend"],
        "reserved_cost_usd": state["reserved"],
        "task_error_count": state["task_errors"],
        "budget_usd_cap": effective_cap,
        "partial": bool(stop["flag"]),
        "stop_reason": stop["reason"],
        "model_id": config["model_id"],
        "mean_completion_tokens": mean_comp,
        "verifier_pass_rate": (state["accepted"] / (state["accepted"] + state["rejected"]))
        if (state["accepted"] + state["rejected"]) else 0.0,
        "preset_echo_artifacts": state["preset_echo_artifacts"],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if is_pilot_run and not stop["flag"]:
        art = write_pilot_artifact(manifest, config, out_dir / "pilot_artifact.json")
        manifest["pilot_artifact_path"] = str(out_dir / "pilot_artifact.json")
        manifest["pilot_scale_up_ok"] = bool(art["scale_up_ok"])
        manifest["pilot_gate_reasons"] = list(art["gate_reasons"])
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def write_pilot_artifact(manifest, config, out_path):
    """Write a pilot artifact recording trace count and scale-up gate statistics."""
    comp_mean = manifest.get("mean_completion_tokens", 0.0)
    stats = {
        "preset_echo_artifacts": int(manifest.get("preset_echo_artifacts", 0)),
        "verifier_pass_rate": manifest.get("verifier_pass_rate", 0.0),
        "mean_completion_tokens": comp_mean,
        "billed_cost_usd": manifest.get("conservative_spend_usd", manifest.get("cumulative_spend_usd", 0.0)),
        "g19_estimate_usd": manifest.get("preview", {}).get("estimated_usd", 0.0),
    }
    ok, reasons = check_scale_up_gate(stats, config)
    pmax = config.get("pilot_max_tasks")
    tc_m = manifest.get("task_count", 0)
    acc = manifest.get("accepted_count", 0)
    if (not _valid_int(pmax) or not _valid_int(tc_m) or tc_m < pmax
            or not _valid_int(acc) or acc < pmax):
        ok = False
        if "accepted_count" not in reasons:
            reasons = list(reasons) + ["accepted_count"]
    art = {
        "model_id": manifest.get("model_id", config.get("model_id")),
        "endpoint_url": config.get("endpoint_url"),
        "config_sha256": _pilot_config_fingerprint(config),
        "task_count": manifest.get("task_count", 0),
        "accepted_count": manifest.get("accepted_count", 0),
        "stats": stats,
        "scale_up_ok": ok,
        "gate_reasons": reasons,
        "owner_ack_tos_quote": manifest.get("owner_ack_tos_quote"),
        "tos_sft_allowed_verified": manifest.get("tos_sft_allowed_verified"),
        "cli_ack_tos_flag": manifest.get("cli_ack_tos_flag"),
    }
    Path(out_path).write_text(json.dumps(art, indent=2), encoding="utf-8")
    return art


# ---------------------------------------------------------------------------
# CLI and offline selftest
# ---------------------------------------------------------------------------

def _read_tasks(path):
    if not path:
        return []
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def selftest():
    """Offline selftest with mocked transport; zero real network calls. Returns 0 on success."""
    import unittest.mock as mock

    cfg = load_config()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        tasks = [{"id": "t0", "prompt": "solve", "pass_at_8": 0}]
        calls = {"n": 0}

        def fake_transport(url, payload, api_key=None):
            calls["n"] += 1
            return 200, {
                "model": "moonshotai/kimi-k3.2-flash",
                "choices": [{"message": {"reasoning": "short reasoning", "content": "42"}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 10,
                          "completion_tokens_details": {"reasoning_tokens": 5}, "cost": 0.00002},
            }

        # dry-run: no network, prints/writes preview
        dry_dir = tmp / "dry"
        r = run_generation(cfg, tasks, output_dir=dry_dir, transport=fake_transport)
        assert r["network_calls"] == 0 and calls["n"] == 0
        assert r["preview"]["task_count"] == 1 and r["preview"]["estimated_usd"] > 0
        assert (dry_dir / "cost_preview.json").is_file()

        # over-cap dry-run refuses
        bad = dict(cfg, budget_usd_cap=0.0)
        try:
            run_generation(bad, tasks, output_dir=dry_dir / "b", transport=fake_transport)
            raise AssertionError("expected over-cap refusal")
        except RefusalError:
            pass

        # ToS all false refuses before any HTTP
        tos_false = dict(cfg, tos_sft_allowed_verified=False, owner_ack_tos_risk_signoff=False)
        n_before = calls["n"]
        try:
            run_generation(tos_false, tasks, execute=True, verifier=lambda t, a: True,
                           output_dir=tmp / "tos", transport=fake_transport)
            raise AssertionError("expected ToS refusal")
        except RefusalError:
            pass
        assert calls["n"] == n_before

        # live execute: verifier-passing trace accepted; mismatched model rejected
        ver = lambda t, a: a == "42"
        r2 = run_generation(cfg, tasks, execute=True, verifier=ver, ack_tos_risk=True, output_dir=tmp / "live",
                            transport=fake_transport, pilot_artifact_path=None)
        assert r2["accepted_count"] == 1, r2
        assert r2["cli_ack_tos_flag"] is True and r2["tos_authorization_basis"] == "runtime_ack_tos"
        raw = (tmp / "live" / "raw_log.jsonl").read_text().strip()
        assert json.loads(raw)["reasoning_tokens"] == 5

        def bad_model_transport(url, payload, api_key=None):
            return 200, {"model": "openai/gpt-x", "choices": [{"message": {"reasoning": "r", "content": "42"}}], "usage": {}}
        r3 = run_generation(cfg, tasks, execute=True, verifier=ver, ack_tos_risk=True, output_dir=tmp / "mm",
                            transport=bad_model_transport)
        assert r3["accepted_count"] == 0 and r3["rejected_count"] == 1

        # 4-part scale-up gate
        good_stats = {"preset_echo_artifacts": 0, "verifier_pass_rate": 0.5,
                      "mean_completion_tokens": 100, "billed_cost_usd": 1.0, "g19_estimate_usd": 1.0}
        assert check_scale_up_gate(good_stats, cfg)[0] is True
        assert check_scale_up_gate(dict(good_stats, verifier_pass_rate=0.1), cfg)[0] is False
        assert check_scale_up_gate(dict(good_stats, mean_completion_tokens=9000), cfg)[0] is False
        assert check_scale_up_gate(dict(good_stats, billed_cost_usd=2.0), cfg)[0] is False
        assert check_scale_up_gate(dict(good_stats, preset_echo_artifacts=1), cfg)[0] is False

        # tokenizer round-trip
        class Tok:
            def encode(self, s):
                return list(s.encode("utf-8"))
            def decode(self, b):
                return bytes(b).decode("utf-8")
        assert verify_roundtrip("hello think", Tok())

    print("SELFTEST OK")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="Budget-capped Kimi k3.2 flash teacher trace generator")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--tasks", default=None, help="JSONL file of tasks")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--preview-path", default=None)
    parser.add_argument("--execute", action="store_true", help="perform live network calls (default: dry-run)")
    parser.add_argument("--ack-tos-risk", action="store_true", help="explicit per-invocation operator ToS-risk consent for live execute")
    parser.add_argument("--pilot-artifact", default=None)
    parser.add_argument("--verifier", default=None, help="module:function verifier for --execute")
    parser.add_argument("--selftest", action="store_true", help="run offline selftest and exit")
    args = parser.parse_args(argv)
    try:
        if args.selftest:
            return selftest()
        cfg = load_config(args.config)
        tasks = _read_tasks(args.tasks)
        res = run_generation(
            cfg, tasks, execute=args.execute, output_dir=args.output_dir,
            ack_tos_risk=args.ack_tos_risk, pilot_artifact_path=args.pilot_artifact,
            preview_path=args.preview_path, verifier=args.verifier,
        )
    except (RefusalError, ValueError, OSError, KeyError, OverflowError) as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    if args.execute and (res.get("task_error_count") or res.get("stop_reason")
                         or not res.get("accepted_count")
                         or res.get("pilot_scale_up_ok") is False):
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
