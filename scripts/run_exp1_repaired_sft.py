#!/usr/bin/env python3
"""Helium Exp 1 repaired SFT runner: pre-training row audit, pure-bf16 config guard,
20-step smoke metrics, dev_160 checkpoint selection, hard-kill and export manifests.

All helpers here are CPU-safe and network-free: module import never loads torch,
transformers, unsloth or model weights, and --audit-only never loads a tokenizer or
model from the network (uses a deterministic local token counter by default).
"""
import argparse
import json
import math
import pathlib
import re
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import train_qwen35_v2 as tq  # noqa: E402

DEFAULT_CONFIG_PATH = tq.EXP1_DEFAULT_CONFIG


def load_config(path=None, overrides=None):
    return tq.load_exp1_config(path=path, overrides=overrides)


def local_token_count(row_or_text):
    """Deterministic offline token counter (no HF download)."""
    text = row_or_text if isinstance(row_or_text, str) else tq._row_full_text(row_or_text)
    return len(re.findall(r"\w+|[^\w\s]", text))


def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_json(path, obj):
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    return str(p)


def cost_vram_plan(cfg):
    """Arithmetic bf16 LoRA static VRAM plan (in GiB = 1024**3 bytes, matching the gate).

    Non-overlapping bytes/param: base weights 2 B; AdamW m+v 8 B + fp32 master 4 B +
    bf16 grad 2 B (=14 B/param on LoRA, NO double-counted master). Excludes activation
    and logit tensors (static-only estimate, not a bounded-logit claim for HF main loss).
    """
    gib = float(1024 ** 3)
    base_b = float(cfg.get("base_params_b", 4.0))
    base_bytes = base_b * 1e9 * 2.0
    base_weights_gb = base_bytes / gib
    r = int(cfg.get("lora_r", 16))
    h = int(cfg.get("hidden_size", 2560))
    n_layers = int(cfg.get("num_hidden_layers", 32))
    n_mod = len(cfg.get("lora_target_modules") or tq.EXP1_LORA_MODULES)
    lora_params = 2.0 * r * h * n_mod * n_layers
    optim_gb = lora_params * 8.0 / gib            # AdamW m + v in fp32 (8 B/param)
    lora_grad_master_gb = lora_params * 6.0 / gib  # fp32 master (4 B) + bf16 grad (2 B) (6 B/param)
    est_total_gb = base_weights_gb + (optim_gb + lora_grad_master_gb)
    return {
        "precision": "bf16",
        "gb_unit": "GiB (1024^3 bytes)",
        "base_weights_gb_est": round(base_weights_gb, 4),
        "lora_params_est": int(lora_params),
        "lora_optimizer_states_gb_est": round(optim_gb, 4),
        "lora_master_grads_gb_est": round(lora_grad_master_gb, 4),
        "lora_static_bytes_per_param": 14,
        "est_static_vram_gb_before_activations": round(est_total_gb, 4),
        "excludes_activation_and_logit_bytes": True,
        "max_peak_vram_gb_budget": float(cfg.get("max_peak_vram_gb", 14.5)),
        "maxlen": int(cfg.get("maxlen", 4096)),
        "batch": int(cfg.get("batch", 1)),
        "grad_accum": int(cfg.get("grad_accum", 16)),
        "eff_batch": int(cfg.get("eff_batch", 16)),
        "chunk_tokens": int(cfg.get("chunk_tokens", 512)),
        "gradient_checkpointing": cfg.get("gradient_checkpointing", "unsloth"),
        "whole_row_length_filtering": True,
        "note": ("Static weights/optimizer estimate ONLY in GiB (excludes activations and logits); "
                 "HF trainer main loss uses model forward unless caller uses chunked_cross_entropy/"
                 "training_loss; validate peak memory with target-model CUDA smoke."),
    }


def run_audit(dataset_path, out_dir, cfg, token_counter=None):
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(dataset_path)
    counter = token_counter or local_token_count
    audit_name = cfg.get("audit_report_path") or "audit_report.json"
    audit_path = out / pathlib.Path(audit_name).name
    kept, report = tq.audit_sft_rows(rows, counter, cfg, audit_path=str(audit_path))
    report["kept_ratio"] = (len(kept) / len(rows)) if rows else 0.0
    write_json(audit_path, report)
    write_json(out / "resolved_config.json", cfg)
    plan = cost_vram_plan(cfg)
    write_json(out / "cost_vram_plan.json", plan)
    return {"report": report, "report_path": str(audit_path), "kept_rows": kept,
            "config_echo_path": str(out / "resolved_config.json"),
            "cost_vram_plan": plan, "cost_vram_plan_path": str(out / "cost_vram_plan.json")}


def summarize_smoke_metrics(step_losses, step_token_counts, elapsed_s, peak_vram_bytes, cfg=None,
                            vram_measured=None, target_measured=True):
    """Pure summary of a smoke run and threshold gates (VRAM <= max_peak_vram_gb,
    tok/s >= min_sft_tokens_per_sec, and loss drop last-window vs first-window)."""
    cfg = cfg or load_config()
    losses = [float(x) for x in step_losses]
    n = len(losses)
    k = max(1, n // 2) if n else 1
    mean_first = (sum(losses[:k]) / len(losses[:k])) if losses else 0.0
    mean_last = (sum(losses[-k:]) / len(losses[-k:])) if losses else 0.0
    toks = sum(int(t) for t in step_token_counts)
    el = float(elapsed_s or 0.0)
    tps = (float(toks) / el) if el > 0 else 0.0
    max_vram_gb = float(cfg.get("max_peak_vram_gb", 14.5))
    min_tps = float(cfg.get("min_sft_tokens_per_sec", 400.0))
    limit_bytes = int(max_vram_gb * (1024 ** 3))
    measured = (int(peak_vram_bytes) > 0) if vram_measured is None else bool(vram_measured)
    vram_ok = bool(measured and int(peak_vram_bytes) <= limit_bytes)
    tps_ok = tps >= min_tps
    loss_dropped = bool(losses) and mean_last < mean_first
    return {
        "steps": n,
        "peak_vram_bytes": int(peak_vram_bytes),
        "peak_vram_gb": round(int(peak_vram_bytes) / (1024 ** 3), 4),
        "elapsed_s": el,
        "tokens_processed": toks,
        "tokens_per_sec": tps,
        "tok_per_s": tps,
        "mean_loss_first": mean_first,
        "mean_loss_last": mean_last,
        "loss_dropped": loss_dropped,
        "max_peak_vram_gb": max_vram_gb,
        "min_sft_tokens_per_sec": min_tps,
        "passes_vram_gate": vram_ok,
        "passes_vram": vram_ok,
        "vram_measured": measured,
        "target_model_measured": bool(target_measured),
        "dry_run": not bool(target_measured),
        "smoke_ok": bool(loss_dropped),
        "passes_tps_gate": tps_ok,
        "passes_throughput_gate": tps_ok,
        "passes_all_gates": bool(vram_ok and tps_ok and loss_dropped and target_measured),
    }


def _score_field(d, keys, default):
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def _finite_value(v, name):
    if v is None or isinstance(v, bool):
        raise ValueError("missing/invalid numeric value for %s: %r" % (name, v))
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise ValueError("non-numeric value for %s: %r" % (name, v))
    if not math.isfinite(f):
        raise ValueError("non-finite value for %s: %r" % (name, v))
    return f


def _finite_metric(d, keys, name):
    if not isinstance(d, dict):
        raise ValueError("metrics entry must be a dict for " + name)
    raw = _score_field(d, keys, None)
    return _finite_value(raw, name)


def select_checkpoint_by_dev160(scores):
    """Pick epoch adapter by dev_160 task metrics: pass@1 primary (higher), tie-break
    lower p95 tokens, then lower CE. Accepts a list of dicts or {name: metrics} dict.
    Returns the winning candidate dict (with checkpoint_key set when absent)."""
    if isinstance(scores, dict):
        items = list(scores.items())
    else:
        items = [(v.get("epoch", i) if isinstance(v, dict) else i, v) for i, v in enumerate(scores)]
    if not items:
        raise ValueError("select_checkpoint_by_dev160 requires a non-empty score collection")

    def rank(item):
        _, m = item
        p1 = _finite_metric(m, ("pass@1", "pass_at_1", "pass1"), "pass@1")
        p95 = _finite_metric(m, ("p95_tokens", "p95", "p95_len"), "p95_tokens")
        ce = _finite_metric(m, ("ce", "loss", "eval_loss"), "ce")
        if p1 < 0.0 or p1 > 1.0:
            raise ValueError("dev160 pass@1 must be fraction in [0, 1], got %r" % p1)
        if p95 < 0.0 or ce < 0.0:
            raise ValueError("p95_tokens and ce must be nonnegative (got %r, %r)" % (p95, ce))
        return (-p1, p95, ce)

    key, best = min(items, key=rank)
    out = dict(best)
    out.setdefault("checkpoint_key", key)
    return out


def _lr_entry(lr_results, target_lr):
    for k, v in (lr_results or {}).items():
        try:
            if abs(float(k) - float(target_lr)) < 1e-12:
                return v
        except (TypeError, ValueError):
            continue
    return None


def _entry_tokens(d):
    """Mean-length aggregate so current length is compared like-for-like with mean base_tokens."""
    val = _score_field(d or {}, ("mean_tokens", "avg_tokens", "tokens", "mean_len"), None)
    return None if val is None else float(val)


def should_hard_kill_sft(base_pass1, lr_results, runaway_ratio_threshold=2.0,
                         drop_threshold_pp=3.0, base_tokens=None, pass1_scale=None):
    """HARD KILL True when pass@1 drops >= drop_threshold_pp (default 3.0 pp) vs the
    zero-shot base at BOTH lr=3e-5 and lr=1e-5, OR runaway length doubles (or exceeds
    runaway_ratio_threshold) at either LR. pass1_scale may be 'fraction' ([0,1]) or
    'percent' ([0,100]); without it, values >1 imply percent, values <1 with base<1
    imply fraction, and the ambiguous endpoint base==1.0 requires pass1_scale.
    Supplied LR entries must carry finite pass@1; non-finite metrics raise ValueError."""
    thr_run = _finite_value(runaway_ratio_threshold, "runaway_ratio_threshold")
    thr_drop_pp = _finite_value(drop_threshold_pp, "drop_threshold_pp")
    if thr_run <= 0.0 or thr_drop_pp < 0.0:
        raise ValueError("runaway threshold must be >0 and drop threshold >=0")
    b = _finite_value(base_pass1, "base_pass1")
    l3 = _lr_entry(lr_results, 3e-5)
    l1 = _lr_entry(lr_results, 1e-5)
    if l3 is None or l1 is None:
        raise ValueError("hard-kill evaluation requires both lr=3e-5 and lr=1e-5 result entries "
                         "(refusing fail-open on incomplete evidence)")
    p3 = _finite_metric(l3, ("pass@1", "pass_at_1", "pass1"), "l3.pass@1")
    p1 = _finite_metric(l1, ("pass@1", "pass_at_1", "pass1"), "l1.pass@1")
    vals = [b, p3, p1]
    if pass1_scale is not None:
        if pass1_scale not in ("fraction", "percent"):
            raise ValueError("pass1_scale must be 'fraction' or 'percent', got %r" % (pass1_scale,))
        is_frac = (pass1_scale == "fraction")
    elif b == 1.0:
        raise ValueError("ambiguous pass@1 scale at base 1.0: pass pass1_scale='fraction' or 'percent'")
    elif any(v > 1.0 for v in vals):
        is_frac = False
    else:
        is_frac = True
    hi = 1.0 if is_frac else 100.0
    if any(v < 0.0 or v > hi for v in vals):
        raise ValueError("pass@1 values %r out of range for chosen scale" % (vals,))
    drop_amt = (thr_drop_pp / 100.0) if is_frac else thr_drop_pp
    drops_both = ((b - p3) >= drop_amt - 1e-9) and ((b - p1) >= drop_amt - 1e-9)
    runaway_hit = False
    for entry in (l3, l1):
        rw_flag = entry.get("runaway")
        if rw_flag is not None and not isinstance(rw_flag, bool):
            raise ValueError("runaway flag must be boolean, got %r" % (rw_flag,))
        if rw_flag is True:
            runaway_hit = True
            break
        rr = entry.get("runaway_ratio")
        if rr is not None:
            rr_v = _finite_value(rr, "runaway_ratio")
            if rr_v < 0.0:
                raise ValueError("runaway_ratio must be nonnegative, got %r" % rr_v)
            if rr_v >= thr_run:
                runaway_hit = True
                break
        base_t = base_tokens if base_tokens is not None else entry.get("base_tokens", entry.get("base_mean_tokens"))
        cur_t = _entry_tokens(entry)
        if base_t is not None:
            base_t = _finite_value(base_t, "base_tokens")
            if base_t < 0.0:
                raise ValueError("base token length must be nonnegative, got %r" % base_t)
        if cur_t is not None:
            cur_t = _finite_value(cur_t, "cur_tokens")
            if cur_t < 0.0:
                raise ValueError("current token length must be nonnegative, got %r" % cur_t)
        if (base_t is not None and cur_t is not None
                and base_t > 0.0 and cur_t > 0.0
                and cur_t >= thr_run * base_t):
            runaway_hit = True
            break
    return bool(drops_both or runaway_hit)


def produce_domain_artifacts(output_dir, domain_name, cfg=None, **kwargs):
    """Build (and persist) domain export manifest with standalone model dir, Q8_0 GGUF
    path, unmerged LoRA adapter path, adapter sha256 and init_checkpoint lineage.
    Supplied adapter_dir/gguf_path must contain existing source files (else raise);
    omitted sources clear stale destinations so manifests never show stale bytes."""
    cfg = cfg or load_config()
    return tq.produce_domain_artifacts(
        str(output_dir), domain_name,
        adapter_dir=kwargs.get("adapter_dir"), gguf_path=kwargs.get("gguf_path"),
        base_model=kwargs.get("base_model") or cfg.get("base_model"),
        init_checkpoint=kwargs.get("init_checkpoint", cfg.get("init_checkpoint")),
        cfg=cfg)


def run_smoke_20step_smoke(cfg, out_dir=None, step_fn=None):
    """Run exactly 20 optimizer steps and record VRAM + tok/s + loss metrics JSON.

    With step_fn (unit tests) step_fn(i) must return (loss, n_tokens) or loss float.
    Without step_fn (CLI) runs 20 REAL optimizer steps on a small local torch linear
    head through tq.chunked_cross_entropy (no model download, no network).
    """
    steps = 20  # fixed --smoke-20step contract; config smoke_steps cannot shorten it
    losses, token_counts = [], []
    built_in_proxy = (step_fn is None)
    torch = tq._get_torch()
    opt = None
    if step_fn is None:
        if torch is None:
            # Honest unavailable-runtime summary (never fabricate 20 executed steps or pass gates);
            # caller main() prints JSON with passes_all_gates false and exits 1 cleanly.
            summary = {
                "steps": 0,
                "executed_steps": 0,
                "losses": [],
                "loss_dropped": False,
                "dry_run": True,
                "smoke_ok": False,
                "passes_vram_gate": False,
                "passes_loss_gate": False,
                "passes_tps_gate": False,
                "passes_all_gates": False,
                "vram_measured": False,
                "peak_vram_bytes_source": "none_torch_unavailable",
                "measurement_kind": "proxy_linear_head_dry_run",
                "reason": "torch runtime unavailable for built-in smoke execution",
            }
            if out_dir is not None:
                summary["metrics_path"] = write_json(pathlib.Path(out_dir) / "smoke_20step_metrics.json", summary)
            return summary
        device = "cuda" if torch.cuda.is_available() else "cpu"
        h_dim = int(cfg.get("smoke_hidden_size", 64))
        v_dim = int(cfg.get("smoke_vocab_size", 512))
        n_seq = int(cfg.get("smoke_seq_tokens", 32))
        g = torch.Generator(device="cpu").manual_seed(int(cfg.get("seed", 42)))
        w_param = torch.nn.Parameter(torch.randn(v_dim, h_dim, generator=g).to(device) * 0.1)
        opt = torch.optim.SGD([w_param], lr=0.05)
        x = torch.randn(n_seq, h_dim, generator=g).to(device)
        y = torch.randint(0, v_dim, (n_seq,), generator=g).to(device)

        def step_fn(i):  # noqa: F811 - default smoke optimizer step
            opt.zero_grad()
            loss = tq.chunked_cross_entropy(x, w_param, y, int(cfg.get("chunk_tokens", 512)))
            loss.backward()
            opt.step()
            return float(loss.detach().item()), n_seq

    if torch is not None and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for i in range(steps):
        r = step_fn(i)
        if isinstance(r, tuple):
            losses.append(float(r[0]))
            token_counts.append(int(r[1]))
        else:
            losses.append(float(r))
            token_counts.append(int(cfg.get("smoke_seq_tokens", 32)))
    elapsed = time.time() - t0
    peak = int(torch.cuda.max_memory_allocated()) if (torch is not None and torch.cuda.is_available()) else 0
    cuda_ok = bool(torch is not None and torch.cuda.is_available())
    target_measured = (not built_in_proxy) and cuda_ok
    summary = summarize_smoke_metrics(losses, token_counts, elapsed, peak, cfg=cfg,
                                      vram_measured=cuda_ok, target_measured=target_measured)
    summary["peak_vram_bytes_source"] = "torch.cuda.max_memory_allocated" if cuda_ok else "cpu_zero"
    summary["measurement_kind"] = ("proxy_linear_head_dry_run" if built_in_proxy
                                   else ("caller_step_cuda_measured" if cuda_ok else "caller_step_cpu_unmeasured"))
    if out_dir is not None:
        summary["metrics_path"] = write_json(pathlib.Path(out_dir) / "smoke_20step_metrics.json", summary)
    return summary


def build_run_plan(cfg, kept_count):
    init_ckpt = tq.resolve_init_checkpoint(cfg)
    return {
        "init_checkpoint": init_ckpt,
        "kept_rows_after_audit": int(kept_count),
        "maxlen": int(cfg["maxlen"]),
        "whole_rows_only": True,
        "kg_align_weight": 0.0,
        "curriculum": cfg.get("curriculum", "random"),
        "shuffle": cfg.get("shuffle", True),
        "epochs": int(cfg.get("epochs", 3)),
        "epoch_adapters": ["epoch_%d_adapter" % ep for ep in range(1, int(cfg.get("epochs", 3)) + 1)],
        "prompt_dropout": cfg.get("prompt_dropout"),
        "lr": float(cfg.get("lr", 3e-5)),
        "lr_fallback": float(cfg.get("lr_fallback", 1e-5)),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="Helium Exp 1 repaired SFT orchestrator")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    ap.add_argument("--dataset", default=None, help="JSONL training rows")
    ap.add_argument("--out-dir", default="exp1_out")
    ap.add_argument("--audit-only", action="store_true")
    ap.add_argument("--smoke-20step", action="store_true")
    ap.add_argument("--baseline-audit", action="store_true",
                    help="record untouched Qwen3.5-4B bf16->Q8_0 zero-shot baseline audit hook manifest")
    args = ap.parse_args(argv)

    try:
        cfg = load_config(args.config)
    except ValueError as exc:
        print("CONFIG ERROR: " + str(exc))
        return 2
    out = pathlib.Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if args.smoke_20step and not args.audit_only:
        summary = run_smoke_20step_smoke(cfg, out_dir=out)
        print(json.dumps({"smoke_20step": summary}, indent=2))
        return 0 if summary.get("passes_all_gates") is True else 1

    if not args.dataset:
        ap.error("--dataset is required unless --smoke-20step is used without --audit-only")

    audit_res = run_audit(args.dataset, out, cfg)
    rep = audit_res["report"]
    if args.audit_only:
        print(json.dumps({
            "kept": rep["kept"], "dropped": rep["dropped"],
            "dropped_overlong": rep["dropped_overlong"], "reasons": rep["reasons"],
            "audit_report": audit_res["report_path"],
            "config_echo": audit_res["config_echo_path"],
            "cost_vram_plan": audit_res["cost_vram_plan_path"],
        }, indent=2))
        return 0 if rep["kept"] > 0 else 1

    if args.baseline_audit:
        hook = {
            "mode": "untouched_base_zero_shot_bf16_to_Q8_0_hook",
            "base_model": cfg.get("base_model"),
            "serving_quantization": "Q8_0",
            "training_precision": "bf16",
            "audit_kept": rep["kept"],
            "note": "Hook manifest for zero-shot base dev_160 audit; no weights loaded here.",
        }
        write_json(out / "baseline_audit_hook.json", hook)

    plan = build_run_plan(cfg, rep["kept"])
    write_json(out / "run_plan.json", plan)
    print(json.dumps({"audit": {"kept": rep["kept"], "dropped": rep["dropped"]},
                      "run_plan": str(out / "run_plan.json")}, indent=2))
    return 0 if rep["kept"] > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
