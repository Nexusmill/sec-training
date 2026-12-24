"""Chat-template masking verification artifact (HIGH finding 3.2).

Training masks the assistant turn by taking the longest common prefix (LCP)
between apply_chat_template(messages) and
apply_chat_template(messages[:1], add_generation_prompt=True). This gate
verifies, on sampled rows, that:

  * n_prompt (LCP length) > 0 and the prompt is a text prefix of the full
    render,
  * decoding the prefix reproduces the prompt text modulo trailing
    whitespace (BOM / CRLF normalized), and
  * full_ids[n_prompt:] matches the tokenization of the assistant-suffix
    text (the part of the full render after the prompt text) modulo one
    merged boundary token.

    Qwen3.5 note: the prompt render ends in "<think>\n" and the full render
    continues "\n</think>...", so BPE merges the prompt's trailing "\n"
    with the suffix's leading "\n" into a single token. LCP therefore stops
    one token short of len(prompt_ids); this is reported as
    boundary_merge=true and is allowed only when the ids/texts differ in
    exactly that one boundary token (see prefix_boundary_ok /
    suffix_boundary_ok).

It runs under the transformers interpreter (E:\\Unsloth\\studio\\unsloth_studio\\Scripts\\python.exe).
The pure helpers (LCP, suffix check, unwrap, verify_sample) are stdlib-only
and unit-tested with a fake tokenizer under Python 3.13.

Exit codes: 0 = all samples pass, 1 = any failure / load error.

Usage:
  python ops/check_template_masks.py --dataset <jsonl> --model unsloth/Qwen3.5-4B
      [--samples 5] [--out report.json]
"""
import argparse
import json
import sys
from pathlib import Path


def normalize_text(text):
    """Normalize only BOM and line endings for the decoded-prefix check."""
    return text.replace("\ufeff", "").replace("\r\n", "\n").replace("\r", "\n")


def longest_common_prefix(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def suffix_matches(full_ids, n_prompt, suffix_ids):
    return list(full_ids[n_prompt:]) == list(suffix_ids)


def prefix_boundary_ok(decoded_prefix, prompt_text):
    """True when decoded prefix equals prompt text modulo trailing whitespace.

    BPE tokenizers merge the prompt's trailing whitespace (e.g. the final
    "\\n" after "<think>") with the suffix's leading whitespace into one
    token in the full render, so the decoded LCP prefix is the prompt text
    minus that trailing whitespace. Only trailing-whitespace loss is allowed.
    """
    return normalize_text(decoded_prefix).rstrip() == normalize_text(prompt_text).rstrip()


def suffix_boundary_ok(tail_ids, suffix_ids, tail_text, suffix_text):
    """True when the unmasked tail matches the suffix tokenization modulo
    one merged boundary token.

    Accepts an exact id match, or a single first-token difference where the
    remaining ids match exactly and the decoded texts differ only in leading
    whitespace (the BPE boundary merge described in prefix_boundary_ok).
    """
    tail_ids, suffix_ids = list(tail_ids), list(suffix_ids)
    if tail_ids == suffix_ids:
        return normalize_text(tail_text).lstrip() == normalize_text(suffix_text).lstrip()
    return (len(tail_ids) >= 1 and len(suffix_ids) >= 1 and tail_ids[1:] == suffix_ids[1:]
            and normalize_text(tail_text).lstrip() == normalize_text(suffix_text).lstrip())


def unwrap_tokenizer(tokenizer):
    """Unwrap a Processor (e.g. Qwen3VLProcessor) to its inner tokenizer."""
    inner = getattr(tokenizer, "tokenizer", None)
    if inner is not None and hasattr(inner, "apply_chat_template"):
        return inner
    return tokenizer


def _tokenize(tokenizer, text):
    out = tokenizer(text, add_special_tokens=False)
    if isinstance(out, dict):
        return list(out["input_ids"])
    return list(out.input_ids)


def verify_sample(messages, tokenizer):
    """Verify one row's masking with a tokenizer. Returns a result dict."""
    if not isinstance(messages, list) or len(messages) < 2:
        return {"n_prompt": 0, "n_assistant": 0, "prefix_ok": False,
                "suffix_ok": False, "error": "row has fewer than 2 messages"}
    full_text = tokenizer.apply_chat_template(messages, tokenize=False,
                                              add_generation_prompt=False)
    prompt_text = tokenizer.apply_chat_template(messages[:1], tokenize=False,
                                                add_generation_prompt=True)
    full_ids = _tokenize(tokenizer, full_text)
    prompt_ids = _tokenize(tokenizer, prompt_text)
    n_prompt = longest_common_prefix(full_ids, prompt_ids)
    text_prefix_ok = full_text.startswith(prompt_text)
    prefix_ok = (n_prompt > 0 and text_prefix_ok
                 and prefix_boundary_ok(tokenizer.decode(full_ids[:n_prompt]), prompt_text))
    if text_prefix_ok:
        suffix_text = full_text[len(prompt_text):]
        tail_text = tokenizer.decode(full_ids[n_prompt:])
        suffix_ok = suffix_boundary_ok(full_ids[n_prompt:], _tokenize(tokenizer, suffix_text),
                                       tail_text, suffix_text)
    else:
        suffix_ok = False
    return {"n_prompt": n_prompt, "n_assistant": len(full_ids) - n_prompt,
            "prefix_ok": bool(prefix_ok), "suffix_ok": bool(suffix_ok),
            "text_prefix_ok": bool(text_prefix_ok),
            "prompt_token_len": len(prompt_ids),
            "boundary_merge": bool(n_prompt < len(prompt_ids)),
            "prompt_chars": len(prompt_text), "full_chars": len(full_text)}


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
    """Deterministic evenly-spaced sample (all rows when samples >= len)."""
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
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    try:
        rows = load_jsonl(args.dataset)
        if not rows:
            print("error: dataset is empty", file=sys.stderr)
            return 1
        from transformers import AutoTokenizer  # lazy: stdlib-only import for tests
        raw = AutoTokenizer.from_pretrained(args.model)
        tokenizer = unwrap_tokenizer(raw)
    except Exception as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 1
    try:
        sampled = (sample_rows(rows, args.samples) if args.samples > 0
                   else stratified_sample(rows, args.per_stratum))
    except (ValueError, AttributeError, TypeError) as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 1
    results = []
    for index, row in sampled:
        result = {"index": index, "stratum": row.get("stratum"), "source": row.get("source")}
        try:
            result.update(verify_sample(row.get("messages"), tokenizer))
        except Exception as exc:
            result.update({"n_prompt": 0, "n_assistant": 0, "prefix_ok": False,
                           "suffix_ok": False, "error": str(exc)})
        results.append(result)
    all_pass = bool(results) and all(r.get("prefix_ok") and r.get("suffix_ok") for r in results)
    report = {"dataset": args.dataset, "model": args.model,
              "requested_samples": args.samples if args.samples > 0 else None,
              "per_stratum": args.per_stratum,
              "dataset_sha256": file_sha256(args.dataset),
              "chat_template_sha256": chat_template_sha256(tokenizer),
              "n_samples": len(results), "all_pass": all_pass, "results": results}
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
            f.write("\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
