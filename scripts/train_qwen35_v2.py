#!/usr/bin/env python3
"""train_qwen35_v2 - Qwen3.5-4B LoRA training with holdout eval loss, early-stop
(forgetting abort), cosine LR schedule, and the pre-train gate wired IN-PROCESS.

Round-2 hardening (gate_20261224):
  * the pre-train gate runs BEFORE the model loads; DENY exits non-zero;
  * --train / --holdout / --base-model are REQUIRED (no default dataset_v3b);
  * a PENDING registry entry is recorded on ALLOW;
  * the best-eval adapter is what gets saved/merged (restore on early stop);
  * a merge failure returns non-zero (unless --no-merge);
  * examples with no trainable label are rejected;
  * the summary records dataset/holdout/script/mask-report sha256 + tuple_hash.

Run under the Unsloth interpreter:
  E:\\Unsloth\\studio\\unsloth_studio\\Scripts\\python.exe scripts/train_qwen35_v2.py ...
"""
import argparse
import hashlib
import json
import pathlib
import random
import sys
import time
from datetime import date

HERE = pathlib.Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(HERE))

import train_helpers  # noqa: E402
from ops import pre_train_gate, registry  # noqa: E402

# Tests point this at a temp registry; the CLI has NO --registry override.
REGISTRY_PATH = None



def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_examples(tok, rows, maxlen):
    examples = []
    for idx, r in enumerate(rows):
        msgs = r["messages"]
        full = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        prompt = tok.apply_chat_template(msgs[:1], tokenize=False, add_generation_prompt=True)
        full_ids = tok(full, add_special_tokens=False)["input_ids"]
        prompt_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        n_prompt = 0
        for a, b in zip(full_ids, prompt_ids):
            if a == b:
                n_prompt += 1
            else:
                break
        labels = list(full_ids)
        for i in range(min(n_prompt, len(labels))):
            labels[i] = -100
        labels = labels[:maxlen]
        train_helpers.assert_labels_not_all_masked(labels, index=idx)
        examples.append({"input_ids": full_ids[:maxlen], "labels": labels})
    return examples


def collate(batch, pad_id):
    import torch
    L = max(len(x["input_ids"]) for x in batch)
    ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
    lab = torch.full((len(batch), L), -100, dtype=torch.long)
    att = torch.zeros((len(batch), L), dtype=torch.long)
    for i, x in enumerate(batch):
        n = len(x["input_ids"])
        ids[i, :n] = torch.tensor(x["input_ids"])
        lab[i, :n] = torch.tensor(x["labels"])
        att[i, :n] = 1
    return ids.to("cuda"), lab.to("cuda"), att.to("cuda")


def eval_loss(model, examples, pad_id, batch_size):
    import torch
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(examples), batch_size):
            ids, lab, att = collate(examples[i:i + batch_size], pad_id)
            out = model(input_ids=ids, attention_mask=att, labels=lab)
            total += float(out.loss)
            n += 1
    model.train()
    return total / max(1, n)


def _gate_args(args):
    return argparse.Namespace(
        base_model=args.base_model, base_sha=args.base_sha, dataset=args.train,
        holdout=args.holdout, script=args.script, hyperparams=args.hyperparams,
        serving=args.serving, preset=args.preset,
        change_spec=args.change_spec, decontamination_report=args.decontamination_report,
        dev_pool=args.dev_pool, test_pool=args.test_pool,
        contract_config=args.contract_config, battery_config=args.battery_config,
        template_mask_report=args.template_mask_report,
        render_parity_report=args.render_parity_report)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base-model", required=True, help="base model file/dir (hash verified by the gate)")
    ap.add_argument("--base-sha", default=None)
    ap.add_argument("--train", required=True, help="training split jsonl (NO default)")
    ap.add_argument("--holdout", required=True, help="holdout split jsonl (eval loss)")
    ap.add_argument("--hyperparams", required=True, help="JSON string or path of ALL training hyperparameters")
    ap.add_argument("--serving", required=True, help="models.ini (with --preset) or serving JSON")
    ap.add_argument("--preset", required=True)
    ap.add_argument("--change-spec", default=None)
    ap.add_argument("--decontamination-report", required=True)
    ap.add_argument("--dev-pool", required=True)
    ap.add_argument("--test-pool", required=True)
    ap.add_argument("--contract-config", default=None)
    ap.add_argument("--battery-config", default=None)
    # no bypass/secret path overrides: the gate verifies against the pinned owner public key
    ap.add_argument("--template-mask-report", required=True,
                    help="template-mask report bound to --train (checked by the gate)")
    ap.add_argument("--render-parity-report", required=True,
                    help="render-parity report bound to --train (checked by the gate)")
    ap.add_argument("--out-dir", default=r"E:\sec-training\adapter_qwen35_v2")
    ap.add_argument("--merged", default=r"E:\sec-training\merged_qwen35_v2")
    ap.add_argument("--log", default=r"E:\sec-training\train_qwen35_v2.log")
    ap.add_argument("--smoke-20step", action="store_true",
                    help="exp1 smoke: exactly 20 optimizer steps, emit peak VRAM + tok/s metrics JSON")
    ap.add_argument("--smoke-metrics-json", default=None)
    args = ap.parse_args(argv)
    # EVERY training hyperparameter comes from --hyperparams (the JSON the gate hashes into
    # tuple_hash); there are no competing CLI flags to disagree with it (round-3 CRITICAL).
    try:
        hp = pre_train_gate.validate_hyperparams(
            pre_train_gate.load_hyperparams(args.hyperparams))
        args.lr = float(hp["lr"])
        args.epochs = int(hp["epochs"])
        args.batch = int(hp["batch"])
        args.maxlen = int(hp["maxlen"])
        args.seed = int(hp["seed"])
        args.eval_every = int(hp.get("eval_every", 50))
        args.eval_batch = int(hp.get("eval_batch", 8))
        args.patience = int(hp.get("patience", 2))
        args.min_lr_ratio = float(hp.get("min_lr_ratio", 0.1))
        args.max_steps = int(hp.get("max_steps", 0))
        args.grad_accum = int(hp.get("grad_accum", 1))
        if args.grad_accum < 1:
            raise ValueError("hyperparam grad_accum must be >= 1")
        args.curriculum = hp.get("curriculum", "random")
        args.curriculum_buckets = int(hp.get("curriculum_buckets", 4))
        args.kg_hub_count = int(hp.get("kg_hub_count", 50))
        args.kg_align_weight = float(hp.get("kg_align_weight", 0.0))
        args.kg_manifest = hp.get("kg_manifest")
        args.kg_manifest_sha256 = hp.get("kg_manifest_sha256")
        lora_r = int(hp.get("lora_r", 16))
        lora_alpha = int(hp.get("lora_alpha", 32))
        lora_dropout = float(hp.get("lora_dropout", 0.05))
        clip_grad = float(hp.get("clip_grad_norm", 1.0))
    except (ValueError, TypeError, KeyError, OSError) as exc:
        print("TRAINER CONFIG ERROR: " + str(exc), flush=True)
        return 2
    try:
        validate_smoke_hp_binding(hp, args.smoke_20step)
    except ValueError as exc:
        print("TRAINER CONFIG ERROR: " + str(exc), flush=True)
        return 2
    args.smoke_20step = bool(hp.get("smoke_20step", False))
    args.script = str(pathlib.Path(__file__).resolve())

    # ---- pre-train gate (in-process, BEFORE any model load) ----
    allowed, gate_report = pre_train_gate.evaluate(_gate_args(args))
    if not allowed:
        print("PRETRAIN GATE DENY: " + str(gate_report.get("reason")), flush=True)
        return 1
    tuple_hash = gate_report["tuple_hash"]
    change_spec_sha = (gate_report.get("checks") or {}).get("change_spec_sha256") or ""

    out_dir, log_path = smoke_output_paths(args.out_dir, args.log, args.smoke_20step)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(m):
        line = str(m)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        print(line, flush=True)

    log("PRETRAIN GATE ALLOW tuple=%s" % tuple_hash)
    # Resolve and verify ALL KG artifacts BEFORE registry.record and BEFORE model load (fail fast:
    # a bad manifest/source/embedding config must not write a PENDING entry or load the base model).
    train_bytes = open(args.train, "rb").read()
    if hashlib.sha256(train_bytes).hexdigest() != gate_report["checks"]["dataset_sha"]:
        print("TRAIN FILE CHANGED AFTER GATE HASH (refusing before registry/model)", flush=True)
        return 1
    train_rows = [json.loads(l) for l in train_bytes.decode("utf-8").splitlines() if l.strip()]
    use_kg = (args.curriculum == "kg" or args.kg_align_weight > 0)
    kg_man, emb_arr, kg_anchors, kg_scores = None, None, None, None
    if use_kg:
        try:
            import kg_curriculum as kgc
            kg_man, emb_arr = kgc.verify_and_load_embeddings(str(args.kg_manifest), str(args.kg_manifest_sha256))
            kg_anchors, kg_scores = kgc.row_anchors_and_scores(
                train_rows, kg_man["nodes"], emb_arr, kg_man["node_names"],
                hub_count=args.kg_hub_count, node_degrees=kg_man.get("node_degrees"))
        except Exception as exc:
            print("KG ARTIFACT CONFIG ERROR (pre-registry, pre-model-load): %r" % (exc,), flush=True)
            return 2
    # record a PENDING registry entry on start
    try:
        registry.record({
            "date": date.today().isoformat(), "tuple_hash": tuple_hash,
            "base_sha": gate_report["checks"]["base_sha"],
            "dataset_sha": gate_report["checks"]["dataset_sha"],
            "script_sha": gate_report["checks"]["script_sha"],
            "hyperparams": gate_report["checks"]["hyperparams"],
            "hyperparams_hash": gate_report["checks"]["hyperparams_hash"],
            "serving_hash": gate_report["checks"]["serving_hash"],
            "bypass_used": (gate_report.get("checks") or {}).get("bypass_used"),
            "bypass_used_entry_hash": (gate_report.get("checks") or {}).get("bypass_used_entry_hash"),
            "verdict": "PENDING", "verdict_path": "",
            "change_spec": args.change_spec or "", "change_spec_sha256": change_spec_sha,
            "max_steps": args.max_steps, "smoke": bool(args.smoke_20step),
            "note": "training started",
        }, REGISTRY_PATH or str(REPO_ROOT / "experiments" / "registry.jsonl"))
        log("registry PENDING entry recorded")
    except Exception as exc:  # fail closed: no registry record, no training
        log("REGISTRY RECORD ERR %r" % (exc,))
        return 1

    import torch
    from unsloth import FastLanguageModel

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    hold_rows = [json.loads(l) for l in open(args.holdout, encoding="utf-8") if l.strip()]
    if not train_rows or not hold_rows:
        log("train and holdout splits must both be non-empty")
        return 1

    model, tok = FastLanguageModel.from_pretrained(
        model_name=args.base_model, max_seq_length=args.maxlen, dtype=torch.bfloat16,
        load_in_4bit=False, load_in_8bit=False, full_finetuning=False)
    tok = getattr(tok, "tokenizer", tok)
    model = FastLanguageModel.get_peft_model(
        model, r=lora_r, lora_alpha=lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=lora_dropout, bias="none", use_gradient_checkpointing="unsloth",
        random_state=args.seed, use_rslora=False)
    FastLanguageModel.for_training(model)
    model.train()
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    examples = build_examples(tok, train_rows, args.maxlen)
    eval_examples = build_examples(tok, hold_rows, args.maxlen)
    use_kg = (args.curriculum == "kg" or args.kg_align_weight > 0)
    if len(examples) != len(train_rows) or (use_kg and (len(kg_scores) != len(train_rows)
                                                        or len(kg_anchors) != len(train_rows))):
        log("KG INDEX CONTRACT ERROR: examples/train_rows/scores/anchors lengths differ "
            "(%d, %d, %s, %s)" % (len(examples), len(train_rows),
                                  len(kg_scores) if kg_scores is not None else -1,
                                  len(kg_anchors) if kg_anchors is not None else -1))
        return 1
    row_target_vecs = None
    if use_kg and args.kg_align_weight > 0:
        import kg_curriculum as kgc
        row_target_vecs = kgc.target_vectors_for_rows(
            kg_anchors, kg_man["nodes"], kg_man["node_names"],
            lambda s: tok.encode(s, add_special_tokens=False),
            model.get_input_embeddings().weight.detach())
    import math
    micro_per_epoch = math.ceil(len(examples) / args.batch)
    steps_per_epoch = math.ceil(micro_per_epoch / args.grad_accum)
    total_steps, n_epochs = smoke_schedule(steps_per_epoch, args.epochs, args.smoke_20step, args.max_steps)
    eff_batch = args.batch * args.grad_accum
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    log("train_examples=%d holdout_examples=%d total_steps=%d batch=%d grad_accum=%d eff_batch=%d lr=%g cosine min_ratio=%g eval_every=%d patience=%d"
        % (len(examples), len(eval_examples), total_steps, args.batch, args.grad_accum, eff_batch,
           args.lr, args.min_lr_ratio, args.eval_every, args.patience))
    log("trainable %.2fM" % (sum(p.numel() for p in params) / 1e6))

    rng = random.Random(args.seed)
    t0 = time.time()
    step = 0
    losses = []
    group_losses = []
    opt_step_losses = []
    tokens_seen = 0
    eval_history = []
    best_eval = None
    best_saved = False
    best_step = None
    tracker = train_helpers.EarlyStopTracker(args.patience)
    stopped_early = False
    cur_lr = args.lr
    epoch0_order = None
    kg_loss_sum = 0.0
    kg_loss_steps = 0
    for ep in range(n_epochs):
        if args.curriculum == "kg":
            order = kgc.order_from_scores(kg_scores, ep, args.seed, args.curriculum_buckets)
        else:
            order = list(range(len(examples)))
            rng.shuffle(order)
        if ep == 0:
            epoch0_order = list(order)
        micro_total = (len(order) + args.batch - 1) // args.batch
        for m_idx, i in enumerate(range(0, len(order), args.batch)):
            if step >= total_steps:
                break
            cur_lr = train_helpers.lr_for_step(args.lr, step, total_steps, args.min_lr_ratio)
            for g in opt.param_groups:
                g["lr"] = cur_lr
            bidx = order[i:i + args.batch]
            batch = [examples[j] for j in bidx]
            ids, lab, att = collate(batch, tok.pad_token_id)
            tokens_seen += int(att.sum().item())
            if args.kg_align_weight > 0:
                out = model(input_ids=ids, attention_mask=att, labels=lab, output_hidden_states=True)
                if not out.hidden_states:
                    log("KG ALIGN ERROR: hidden_states unavailable with current model settings")
                    return 1
                w_t = torch.ones(len(bidx), dtype=torch.float32)
                l_kg = kgc.kg_alignment_loss(out.hidden_states[-1], lab, row_target_vecs[bidx], w_t)
                ce_val = float(out.loss.detach())
                kg_loss_sum += float(l_kg.detach())
                kg_loss_steps += 1
                total_loss = out.loss + args.kg_align_weight * l_kg
            else:
                out = model(input_ids=ids, attention_mask=att, labels=lab)
                ce_val = float(out.loss)
                total_loss = out.loss
            (total_loss / accum_loss_divisor(m_idx, args.grad_accum, micro_total)).backward()
            losses.append(ce_val)
            group_losses.append(ce_val)
            do_opt_step = is_optimizer_micro_step(m_idx, args.grad_accum, micro_total)
            if not do_opt_step:
                continue
            torch.nn.utils.clip_grad_norm_(params, clip_grad)
            opt.step()
            opt.zero_grad()
            step += 1
            opt_step_losses.append(sum(group_losses) / len(group_losses))
            group_losses = []
            if args.eval_every and step % args.eval_every == 0:
                ev = eval_loss(model, eval_examples, tok.pad_token_id, args.eval_batch)
                improved, stop_now = tracker.update(ev)
                best_eval = tracker.best
                eval_history.append({"step": step, "eval_loss": ev,
                                     "train_loss": mean_last_window(opt_step_losses, args.eval_every),
                                     "lr": cur_lr, "best": improved})
                log("step %d train %.4f eval %.4f lr %.3g elapsed %.0fs%s"
                    % (step, eval_history[-1]["train_loss"], ev, cur_lr, time.time() - t0,
                       " (best)" if improved else ""))
                if improved:
                    model.save_pretrained(str(out_dir))   # isolated smoke subdir or run out_dir
                    best_saved = True
                    best_step = step
                    log("best adapter saved at step %d (eval %.4f)" % (step, ev))
                if smoke_should_stop(stop_now, args.smoke_20step):
                    stopped_early = True
                    log("EARLY STOP (forgetting abort): eval loss rose %d consecutive evals (best %.4f, now %.4f)"
                        % (tracker.worse, best_eval, ev))
                    break
        if stopped_early or step >= total_steps:
            break

    # restore the best adapter weights whenever training advanced past the last
    # saved best eval (not only when the last eval was non-improving): steps
    # after the final eval would otherwise be merged as an unevaluated checkpoint
    if tracker.needs_restore(step <= (best_step or 0), best_saved):
        try:
            from peft import set_peft_model_state_dict
            from safetensors.torch import load_file
            state = load_file(str(out_dir / "adapter_model.safetensors"))
            set_peft_model_state_dict(model, state)
            log("restored best adapter weights from %s before merge" % out_dir)
        except Exception as exc:
            log("BEST ADAPTER RESTORE ERR %r" % (exc,))
            return 1

    if args.smoke_20step:
        if step != 20 or stopped_early:
            log("SMOKE 20-STEP SHORT RUN: completed %d optimizer steps (need exactly 20); "
                "refusing to emit passing smoke metrics" % step)
            return 1
        metrics_path = args.smoke_metrics_json or str(out_dir / "smoke_20step_metrics.json")
        mf, ml = smoke_loss_window_means(losses)
        sm = record_smoke_metrics(metrics_path, tokens_processed=tokens_seen,
                                  elapsed_seconds=(time.time() - t0), steps=step,
                                  mean_loss_first=mf, mean_loss_last=ml)
        log("smoke_20step metrics " + json.dumps(sm))
    summary = {
        "train": args.train, "holdout": args.holdout, "model": args.base_model,
        "train_examples": len(examples), "holdout_examples": len(eval_examples),
        "steps": step, "total_steps": total_steps, "epochs": args.epochs, "batch": args.batch,
        "grad_accum": args.grad_accum, "eff_batch": args.batch * args.grad_accum,
        "maxlen": args.maxlen, "lr": args.lr, "min_lr_ratio": args.min_lr_ratio, "seed": args.seed,
        "train_loss_first": losses[0] if losses else None,
        "train_loss_last": sum(losses[-10:]) / len(losses[-10:]) if losses else None,
        "mean_train_loss": sum(losses) / len(losses) if losses else None,
        "eval_history": eval_history, "best_eval_loss": best_eval,
        "stopped_early": stopped_early, "elapsed_s": round(time.time() - t0, 1),
        "curriculum": args.curriculum,
        "mean_kg_align_loss": (kg_loss_sum / kg_loss_steps) if kg_loss_steps else 0.0,
        "kg_manifest_sha256": args.kg_manifest_sha256 if use_kg else None,
        "curriculum_epoch0_order": epoch0_order,
        "tuple_hash": tuple_hash,
        "dataset_sha256": hashlib.sha256(train_bytes).hexdigest(),
        "holdout_sha256": file_sha256(args.holdout),
        "script_sha256": file_sha256(pathlib.Path(__file__).resolve()),
        "template_mask_report_sha256": (file_sha256(args.template_mask_report)
                                        if args.template_mask_report and pathlib.Path(args.template_mask_report).is_file()
                                        else None),
    }
    log("summary " + json.dumps(summary))
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    if not best_saved:
        model.save_pretrained(str(out_dir))
    log("adapter saved " + str(out_dir))
    merge_enabled = smoke_merge_enabled(hp, args.smoke_20step)
    if merge_enabled:
        try:
            model.save_pretrained_merged(args.merged, tok, save_method="merged_16bit")
            log("merged saved " + args.merged)
        except Exception as e:
            log("MERGE SAVE ERR %r" % (e,))
            log("TRAIN FAILED (merge error)")
            return 1
    log("TRAIN DONE")
    return 0


# ---------------------------------------------------------------------------
# Exp 1 repaired SFT recipe (Helium Exp 1) - additive config path.
# No KG anywhere in this recipe: load_exp1_config refuses kg_align_weight != 0 and
# any KG curriculum flag, and refuses int8/4bit base quantization (pure bf16).
# Pure helpers in this section import with stdlib only; torch is optional.
# ---------------------------------------------------------------------------
import inspect as _inspect
import math as _math
import os as _os
import re as _re
import shutil as _shutil

_torch = None
_F = None
_ChunkedLinearCE = None
_TORCH_IMPORT_FAILED = False

EXP1_DEFAULT_CONFIG = REPO_ROOT / "config" / "exp1_sft.json"
EXP1_LORA_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
EXP1_DEFAULTS = {
    "eff_batch": 16, "batch": 1, "grad_accum": 16, "lr": 3e-5, "lr_fallback": 1e-5,
    "lr_schedule": "cosine", "maxlen": 4096, "min_lr_ratio": 0.1, "warmup_ratio": 0.1,
    "weight_decay": 0.01, "clip_grad_norm": 1.0, "clip_grad": 1.0, "epochs": 3, "stage1a_epochs_smoke": 1,
    "epochs_min": 1, "epochs_max": 3,
    "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.05, "use_rslora": False,
    "lora_target_modules": list(EXP1_LORA_MODULES),
    "gradient_checkpointing": "unsloth", "chunk_tokens": 512, "kg_align_weight": 0.0,
    "curriculum": "random", "shuffle": True,
    "prompt_dropout": {
        "canonical_minimal": 0.5, "empty": 0.3, "paraphrased": 0.2,
    },
    "stage_1a_max_wall_minutes": 60, "wall_limit_minutes": 90,
    "smoke_wall_guard_mode": "refuse", "rows_smoke": 148, "max_repeated_8grams": 3,
    "init_checkpoint": None, "smoke_20step": False, "base_model": "Qwen/Qwen3.5-4B",
    "base_quantization": "bf16", "unsloth_lora_base_int8": 0, "seed": 42,
    "max_peak_vram_gb": 14.5, "min_sft_tokens_per_sec": 400.0,
    "audit_report_path": "audit_report.json",
}

EXP1_AUDIT_REASONS = ("overlong", "unclosed_think", "missing_final_answer", "repetitive_8gram")


def _get_torch():
    """Lazily import torch on first tensor use (never at module import)."""
    global _torch, _F, _ChunkedLinearCE, _TORCH_IMPORT_FAILED
    if _torch is not None:
        return _torch
    if _TORCH_IMPORT_FAILED:
        return None
    try:
        import torch
    except Exception:  # pragma: no cover
        _TORCH_IMPORT_FAILED = True
        return None
    _torch = torch
    _F = torch.nn.functional
    _ChunkedLinearCE = _make_chunked_linear_ce(torch)
    return _torch


def _torch_mod():
    t = _get_torch()
    if t is None:
        raise RuntimeError("torch is required for tensor operations")
    return t


def smoke_schedule(steps_per_epoch, epochs, smoke_20step, max_steps=0):
    """Return (total_steps, n_epochs); smoke mode guarantees 20 optimizer steps."""
    spe = max(int(steps_per_epoch), 1)
    if smoke_20step:
        return 20, max(int(epochs), int(_math.ceil(20.0 / spe)))
    total = spe * int(epochs)
    if max_steps:
        total = min(total, int(max_steps))
    return total, int(epochs)


def smoke_should_stop(stop_now, smoke_20step):
    """Early stopping is disabled during a fixed 20-step smoke run."""
    return bool(stop_now) and not bool(smoke_20step)


def validate_smoke_hp_binding(hp, smoke_20step):
    """Bind smoke mode to gate-hashed HP smoke_20step; CLI flag alone changes nothing."""
    hp_smoke = (hp or {}).get("smoke_20step", False)
    if not isinstance(hp_smoke, bool):
        raise ValueError("hyperparam smoke_20step must be a boolean")
    if bool(smoke_20step) != hp_smoke:
        raise ValueError("--smoke-20step flag (%r) must match gate-hashed hyperparam smoke_20step (%r); "
                         "declare smoke_20step in hyperparams JSON" % (smoke_20step, hp_smoke))
    if hp_smoke and int((hp or {}).get("max_steps", 0)) != 20:
        raise ValueError("smoke_20step hyperparams require max_steps=20 (gate-hashed)")
    return True


def smoke_output_paths(out_dir, log_path, smoke_20step):
    """Isolate smoke adapter/log outputs so smoke never touches production artifact paths."""
    od = pathlib.Path(out_dir)
    if smoke_20step:
        iso = od / "_smoke_20step_isolated"
        return iso, iso / "smoke_train.log"
    return od, pathlib.Path(log_path)


def smoke_merge_enabled(hp, smoke_20step):
    """Smoke runs never merge over production merged-model outputs."""
    return bool((hp or {}).get("merge", True)) and not smoke_20step


def is_optimizer_micro_step(m_idx, grad_accum, micro_total):
    """True on micro-batches that complete an accumulation group (or final epoch micro-batch)."""
    ga = max(int(grad_accum), 1)
    return ((int(m_idx) + 1) % ga == 0) or (int(m_idx) + 1 == int(micro_total))


def accum_loss_divisor(m_idx, grad_accum, micro_total):
    """Actual micro-batch count of the accumulation group containing m_idx.

    A final remainder group of size g < grad_accum divides by g (NOT grad_accum),
    so every optimizer update applies the exact mean gradient of its own group.
    """
    ga = max(int(grad_accum), 1)
    idx = int(m_idx)
    group_start = (idx // ga) * ga
    return max(1, min(ga, int(micro_total) - group_start))


def mean_last_window(values, window):
    vals = list(values)
    if not vals:
        return 0.0
    w = max(int(window), 1)
    tail = vals[-w:]
    return sum(tail) / len(tail)


def smoke_loss_window_means(losses):
    """Symmetric first-half and last-half loss means (matches runner summarizer)."""
    vals = list(losses)
    if not vals:
        return None, None
    k = max(1, len(vals) // 2)
    return sum(vals[:k]) / k, sum(vals[-k:]) / k


def estimate_smoke_steps(rows, batch, epochs):
    return int(_math.ceil(float(rows) / max(int(batch), 1))) * int(epochs)


def validate_smoke_wall_guard(cfg, estimated_steps=None, est_sec_per_step=None, rows_smoke=None, epochs=None):
    """Stage 1a smoke wall-time guard. Refuses (or warns per smoke_wall_guard_mode)
    when estimated wall time exceeds stage_1a_max_wall_minutes, and ALWAYS refuses
    estimates above wall_limit_minutes (default 90 min hard cap)."""
    sps = est_sec_per_step if est_sec_per_step is not None else (
        cfg.get("est_sec_per_step") if cfg.get("est_sec_per_step") is not None else cfg.get("sec_per_step"))
    cap_raw = cfg.get("stage_1a_max_wall_minutes")
    hard_raw = cfg.get("wall_limit_minutes", 90.0)
    cap = float(90.0 if cap_raw is None else cap_raw)
    hard_cap = float(90.0 if hard_raw is None else hard_raw)
    if not (_math.isfinite(cap) and cap > 0.0 and _math.isfinite(hard_cap) and hard_cap > 0.0):
        raise ValueError("wall guard caps must be finite positive minutes")
    mode = str(cfg.get("smoke_wall_guard_mode", "refuse")).lower()
    if mode not in ("refuse", "warn", "off"):
        raise ValueError("smoke_wall_guard_mode must be refuse, warn or off, got %r" % mode)
    if sps is None and estimated_steps is None:
        return {"checked": False, "estimated_minutes": None, "warnings": [],
                "limit_minutes": cap, "hard_limit_minutes": hard_cap, "mode": mode}
    if sps is None or not _math.isfinite(float(sps)) or float(sps) <= 0:
        raise ValueError("wall guard requires positive finite sec_per_step timing for an estimate")
    if estimated_steps is None:
        n_rows = int(rows_smoke if rows_smoke is not None else cfg.get("rows_smoke", 148))
        ep = int(epochs if epochs is not None else cfg.get("stage1a_epochs_smoke", 1) or 1)
        estimated_steps = estimate_smoke_steps(n_rows, cfg.get("batch", 1), ep)
    est_steps = float(estimated_steps)
    if not _math.isfinite(est_steps) or est_steps <= 0:
        raise ValueError("wall guard requires positive estimated_steps")
    est_min = est_steps * float(sps) / 60.0
    res = {
        "checked": True, "estimated_steps": int(estimated_steps),
        "est_sec_per_step": float(sps), "estimated_minutes": est_min,
        "limit_minutes": cap, "hard_limit_minutes": hard_cap,
        "warnings": [], "mode": mode,
    }
    msg = ("exp1 smoke wall guard: estimated %.1f min (%d steps x %.2fs) exceeds "
           "stage_1a_max_wall_minutes=%.1f (hard cap %.1f min)"
           % (est_min, int(estimated_steps), float(sps), cap, hard_cap))
    if est_min > hard_cap:
        raise ValueError(msg)
    if mode == "off":
        return res
    if est_min > cap:
        if mode == "warn":
            res["warnings"].append(msg)
        else:
            raise ValueError(msg)
    return res


def validate_exp1_config(cfg, rows_smoke=None, sec_per_step=None, est_sec_per_step=None):
    """Validate an exp1 recipe dict in place and return it; raise ValueError on refusal."""
    c = dict(cfg)
    if float(c.get("kg_align_weight", 0.0) or 0.0) != 0.0:
        raise ValueError("exp1 refuses nonzero kg_align_weight (no KG in the new recipe)")
    cur = c.get("curriculum", "random")
    if cur is None:
        cur = "random"
    if not isinstance(cur, str) or cur.lower() not in ("random", "none"):
        raise ValueError("exp1 refuses KG curriculum / non-random curriculum: %r" % c.get("curriculum"))
    for flag in ("kg_curriculum", "kg_curriculum_enabled", "kg_buckets", "kg_bucket_enabled",
                 "kg_align", "use_kg", "use_kg_curriculum", "kg_curriculum_buckets",
                 "sequential_kg_buckets"):
        if c.get(flag):
            raise ValueError("exp1 refuses KG curriculum flag: " + flag)
    if c.get("unsloth_lora_base_int8") not in (0, False, None, "0") or c.get("load_in_8bit") or c.get("load_in_4bit"):
        raise ValueError("exp1 requires pure bf16 base: int8/4bit load flags are refused")
    if str(c.get("base_quantization", "bf16")).lower() != "bf16":
        raise ValueError("exp1 requires base_quantization='bf16', got %r" % c.get("base_quantization"))
    if str(c.get("quantization", "bf16")).lower() not in ("bf16", "none"):
        raise ValueError("exp1 refuses base quantization flag: %r" % c.get("quantization"))
    epochs = int(c.get("epochs", 3))
    emin, emax = int(c.get("epochs_min", 1)), int(c.get("epochs_max", 3))
    if epochs < emin or epochs > emax:
        raise ValueError("epochs must be within [%d, %d], got %d" % (emin, emax, epochs))
    lr_val = float(c.get("lr", 3e-5))
    if not _math.isfinite(lr_val) or lr_val <= 0:
        raise ValueError("lr must be finite and positive (3e-5 default or 1e-5 fallback allowed)")
    if c.get("lr_fallback") is not None:
        fb = float(c.get("lr_fallback"))
        if not _math.isfinite(fb) or fb <= 0:
            raise ValueError("lr_fallback must be finite and positive")
    for num_key, default_v in (("max_peak_vram_gb", 14.5), ("min_sft_tokens_per_sec", 400.0)):
        nv = float(c.get(num_key, default_v))
        if not _math.isfinite(nv) or nv <= 0:
            raise ValueError(num_key + " must be finite and positive")
    validate_exp1_shuffle(c.get("shuffle", True))
    c["shuffle"] = True
    validate_audit_controls(c.get("maxlen", 4096), c.get("max_repeated_8grams", 3))
    b_sz = int(c.get("batch", 1))
    g_acc = int(c.get("grad_accum", 16))
    if b_sz < 1 or g_acc < 1:
        raise ValueError("batch and grad_accum must be >= 1")
    if "eff_batch" in c and int(c["eff_batch"]) != b_sz * g_acc:
        raise ValueError("eff_batch must equal batch * grad_accum")
    if int(c.get("chunk_tokens", 512)) < 1:
        raise ValueError("chunk_tokens must be >= 1")
    if "prompt_dropout" in c:
        validate_prompt_dropout_policy(c.get("prompt_dropout"))
    sps = est_sec_per_step if est_sec_per_step is not None else sec_per_step
    if sps is not None or c.get("sec_per_step") is not None or c.get("est_sec_per_step") is not None:
        guard = validate_smoke_wall_guard(
            c, est_sec_per_step=sps, rows_smoke=rows_smoke)
        c["estimated_smoke_minutes"] = guard["estimated_minutes"]
        c["smoke_wall_guard_warnings"] = guard["warnings"]
    cfg.update(c)
    return cfg


def load_exp1_config(path=None, overrides=None, rows_smoke=None, sec_per_step=None, est_sec_per_step=None):
    """Load config/exp1_sft.json (all tunables from JSON), apply overrides, and validate."""
    p = pathlib.Path(path) if path is not None else EXP1_DEFAULT_CONFIG
    cfg = dict(EXP1_DEFAULTS)
    with open(p, encoding="utf-8") as f:
        loaded = json.load(f)
    cfg.update(loaded)
    if overrides:
        cfg.update(overrides)
    assert_pure_bf16_env()
    return validate_exp1_config(cfg, rows_smoke=rows_smoke, sec_per_step=sec_per_step,
                                est_sec_per_step=est_sec_per_step)


def assert_pure_bf16_env(env=None):
    e = _os.environ if env is None else env
    if e.get("UNSLOTH_LORA_BASE_INT8") not in (None, "0", 0):
        raise ValueError("UNSLOTH_LORA_BASE_INT8 must be 0 for pure bf16 training")
    if e.get("UNSLOTH_LORA_BASE_4BIT") not in (None, "0", 0):
        raise ValueError("4-bit base load is refused for pure bf16 training")
    return True


# --------------------------- row audit ---------------------------
def _row_full_text(row):
    msgs = row.get("messages")
    if msgs:
        return "\n".join(str(m.get("content", "")) for m in msgs)
    return str(row.get("text", row.get("content", "")))


def _row_assistant_text(row):
    msgs = row.get("messages") or []
    parts = [str(m.get("content", "")) for m in msgs if m.get("role") == "assistant"]
    if parts:
        return "\n".join(parts)
    return str(row.get("final_answer", row.get("text", row.get("content", ""))))


def _think_tags_balanced(text):
    """Strict sequential balance: no stray close, no nested open, no unclosed open."""
    depth = 0
    for m in _re.finditer(r"</?think>", text):
        if m.group(0) == "<think>":
            if depth != 0:
                return False
            depth = 1
        else:
            if depth != 1:
                return False
            depth = 0
    return depth == 0


def _final_answer_body(text):
    if not _think_tags_balanced(text):
        return ""
    return _re.sub(r"<think>.*?</think>", "", text, flags=_re.S).strip()


def validate_audit_controls(maxlen, max_8gram=3):
    if isinstance(maxlen, bool) or isinstance(max_8gram, bool):
        raise ValueError("audit maxlen and max_repeated_8grams must be integers")
    ml, mg = int(maxlen), int(max_8gram)
    if ml != maxlen or mg != max_8gram or ml <= 0 or mg < 1:
        raise ValueError("audit maxlen must be positive integer and max_8gram >= 1, got %r, %r"
                         % (maxlen, max_8gram))
    return ml, mg


def _repetitive_8grams(text, limit=3):
    if int(limit) < 1:
        raise ValueError("max_repeated_8grams limit must be >= 1, got %r" % (limit,))
    toks = text.split()
    if len(toks) < 8:
        return False
    seen = {}
    for i in range(len(toks) - 7):
        g = tuple(toks[i:i + 8])
        seen[g] = seen.get(g, 0) + 1
        if seen[g] > int(limit):
            return True
    return False


def audit_row_reason(row, token_count, maxlen, max_8gram=3):
    """Return None to keep the row, or a reason string from EXP1_AUDIT_REASONS to drop it."""
    ml, mg = validate_audit_controls(maxlen, max_8gram)
    tc = int(token_count)
    if tc < 0:
        raise ValueError("token_count must be nonnegative, got %r" % (token_count,))
    if tc > ml:
        return "overlong"
    text = _row_assistant_text(row)
    if not _think_tags_balanced(text):
        return "unclosed_think"
    if not _final_answer_body(text):
        return "missing_final_answer"
    if _repetitive_8grams(text, limit=mg):
        return "repetitive_8gram"
    return None


_TEXT_COUNTER_PARAM_NAMES = ("text", "string", "s", "txt", "full_text", "text_str")


def _call_token_counter(token_counter, row):
    """Dispatch by counter signature, never by retrying after a callback exception.

    A first positional parameter annotated `str` or named like a text argument
    receives the row text; otherwise the counter receives the row dict. Any
    internal TypeError/AttributeError from the callback propagates untouched.
    """
    try:
        sig = _inspect.signature(token_counter)
        params = [p for p in sig.parameters.values()
                  if p.kind in (_inspect.Parameter.POSITIONAL_ONLY,
                                _inspect.Parameter.POSITIONAL_OR_KEYWORD)]
        p0 = params[0] if params else None
    except (TypeError, ValueError):
        p0 = None
    if p0 is not None and (p0.annotation is str or p0.annotation == "str"
                          or p0.name.lower() in _TEXT_COUNTER_PARAM_NAMES):
        res = token_counter(_row_full_text(row))
    else:
        res = token_counter(row)
    if isinstance(res, dict) and "input_ids" in res:
        return len(res["input_ids"])
    if isinstance(res, (list, tuple)):
        return len(res)
    return int(res)


def _audit_impl(rows, token_counter, maxlen, max_8gram=3, audit_path=None):
    validate_audit_controls(maxlen, max_8gram)
    kept, dropped_rows, reasons = [], [], {r: 0 for r in EXP1_AUDIT_REASONS}
    rows = list(rows)
    for idx, row in enumerate(rows):
        cnt = _call_token_counter(token_counter, row)
        reason = audit_row_reason(row, cnt, maxlen, max_8gram=max_8gram)
        if reason is None:
            kept.append(row)
        else:
            reasons[reason] += 1
            dropped_rows.append({"index": idx, "reason": reason, "tokens": cnt})
    report = {
        "kept": len(kept), "dropped": len(rows) - len(kept),
        "dropped_overlong": reasons["overlong"], "total": len(rows),
        "reasons": reasons, "dropped_rows": dropped_rows, "maxlen": int(maxlen),
        "max_repeated_8grams": int(max_8gram),
    }
    if audit_path is not None:
        write_audit_report(report, audit_path)
    return kept, report


def audit_sft_rows(rows, tokenizer_encode_fn_or_token_counter, cfg, audit_path=None):
    """Audit rows BEFORE the trainer sees them; drop whole rows, NEVER slice mid-trace.

    token counter may return an int token count, an input_ids list, or {'input_ids': [...]},
    and may accept either the row dict or its text. Returns (kept_rows, report_dict).
    """
    cfg = cfg or {}
    return _audit_impl(
        rows, tokenizer_encode_fn_or_token_counter, int(cfg.get("maxlen", 4096)),
        max_8gram=int(cfg.get("max_repeated_8grams", 3)), audit_path=audit_path)


def audit_rows(rows, token_count_fn, maxlen, audit_path=None):
    return _audit_impl(rows, token_count_fn, int(maxlen), max_8gram=3, audit_path=audit_path)


def write_audit_report(report, path):
    p = pathlib.Path(path)
    if str(p.parent):
        p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def make_token_counter(tok):
    def count(row):
        full = tok.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=False) \
            if tok and hasattr(tok, "apply_chat_template") and row.get("messages") else _row_full_text(row)
        return len(tok(full, add_special_tokens=False)["input_ids"])
    return count


# ---------------------- assistant-only labels ----------------------
def build_assistant_labels(input_ids, assistant_mask=None, prompt_ids=None, roles=None,
                           response_length=None):
    """Labels for SFT: token id on assistant positions, -100 everywhere else.

    prompt_ids proves ONLY the initial prompt prefix; without roles/assistant_mask it
    never supervises a bare suffix because later user/tool turns would be labeled.
    Supply response_length (supervise exactly that response span, mask all after it),
    roles, or assistant_mask to establish assistant ownership explicitly.
    """
    ids = list(input_ids)
    n_prompt = 0
    if prompt_ids is not None:
        p_ids = list(prompt_ids)
        if not p_ids or len(p_ids) >= len(ids):
            raise ValueError("prompt_ids must be non-empty and shorter than input_ids")
        if ids[:len(p_ids)] != p_ids:
            raise ValueError("prompt_ids must be an exact prefix of input_ids")
        n_prompt = len(p_ids)
    if roles is not None:
        if len(roles) != len(ids):
            raise ValueError("roles length must match input_ids length")
        labels = [t if str(r).lower() == "assistant" else -100 for t, r in zip(ids, roles)]
        for i in range(n_prompt):
            labels[i] = -100
        return labels
    if assistant_mask is not None:
        if len(assistant_mask) != len(ids):
            raise ValueError("assistant_mask length must match input_ids length")
        labels = [t if m else -100 for t, m in zip(ids, assistant_mask)]
        for i in range(n_prompt):
            labels[i] = -100
        return labels
    if prompt_ids is not None:
        if response_length is None or isinstance(response_length, bool) or not isinstance(response_length, int):
            raise ValueError("prompt_ids alone cannot establish assistant span ownership; "
                             "pass response_length (int), roles or assistant_mask")
        if response_length < 1 or n_prompt + response_length > len(ids):
            raise ValueError("response_length must be >=1 and fit inside the suffix after prompt_ids")
        labels = [-100] * len(ids)
        for i in range(n_prompt, n_prompt + response_length):
            labels[i] = ids[i]
        return labels
    raise ValueError("build_assistant_labels needs assistant_mask, roles or prompt_ids(+response_length)")


def build_labels_from_segments(segments):
    """Build (input_ids, labels) from [(role, token_ids), ...] assistant-only supervision."""
    input_ids, roles = [], []
    for role, toks in segments:
        input_ids.extend(toks)
        roles.extend([role] * len(toks))
    return input_ids, build_assistant_labels(input_ids, roles=roles)


# ------------------- chunked linear cross entropy -------------------
def math_exp(x):
    return _math.exp(x)


def _to_plain(x):
    return x.tolist() if hasattr(x, "tolist") else x


def _logsumexp_py(row):
    mx = max(row)
    return mx + _math.log(sum(math_exp(x - mx) for x in row))


def chunked_log_softmax_loss(hidden, lm_head_weight, labels, chunk_tokens=512, return_grad=False):
    """Pure-Python float-list reference chunked cross-entropy (never [N, V] at once).

    Returns mean loss over non-(-100) tokens; with return_grad=True returns (loss, gh, gw).
    """
    h_in = _to_plain(hidden)
    y_in = _to_plain(labels)
    flat_h = [list(r) for b in h_in for r in b] if (h_in and isinstance(h_in[0][0], list)) else [list(r) for r in h_in]
    flat_y = [int(t) for b in y_in for t in b] if (y_in and isinstance(y_in[0], list)) else [int(t) for t in y_in]
    if len(flat_h) != len(flat_y):
        raise ValueError("hidden and labels flattened lengths must match (%d != %d)" % (len(flat_h), len(flat_y)))
    w = [[float(x) for x in r] for r in _to_plain(lm_head_weight)]
    V, H = len(w), len(w[0])
    for t_val in flat_y:
        if t_val != -100 and (t_val < 0 or t_val >= V):
            raise ValueError("label target %d outside [0, %d) (only -100 ignored)" % (t_val, V))
    chunk = max(int(chunk_tokens), 1)
    loss_sum, n_tok = 0.0, 0
    for s in range(0, len(flat_y), chunk):
        for i in range(s, min(s + chunk, len(flat_y))):
            t = flat_y[i]
            if t == -100:
                continue
            logits = [sum(a * b for a, b in zip(flat_h[i], w[v])) for v in range(V)]
            loss_sum += _logsumexp_py(logits) - logits[t]
            n_tok += 1
    denom = max(n_tok, 1)
    loss = loss_sum / denom
    if not return_grad:
        return loss
    gh = [[0.0] * H for _ in range(len(flat_h))]
    gw = [[0.0] * H for _ in range(V)]
    for s in range(0, len(flat_y), chunk):
        for i in range(s, min(s + chunk, len(flat_y))):
            t = flat_y[i]
            if t == -100:
                continue
            logits = [sum(a * b for a, b in zip(flat_h[i], w[v])) for v in range(V)]
            mx = max(logits)
            ex = [math_exp(x - mx) for x in logits]
            z = sum(ex)
            probs = [e / z for e in ex]
            for v in range(V):
                dlogit = (probs[v] - (1.0 if v == t else 0.0)) / denom
                for k in range(H):
                    gh[i][k] += dlogit * w[v][k]
                    gw[v][k] += dlogit * flat_h[i][k]
    return loss, gh, gw


def _make_chunked_linear_ce(torch):
    F = torch.nn.functional

    class _ChunkedLinearCEImpl(torch.autograd.Function):
        """Chunked linear CE whose ctx stores ONLY hidden + weight + labels (never
        chunk logits); backward RECOMPUTES logits/log_softmax chunk by chunk."""

        @staticmethod
        def forward(ctx, hidden, lm_head_weight, labels, chunk_tokens):
            orig_shape = tuple(hidden.shape)
            h2 = hidden.reshape(-1, hidden.shape[-1])
            y2 = labels.reshape(-1)
            if h2.shape[0] != y2.shape[0]:
                raise ValueError("hidden and labels flattened lengths must match (%d != %d)" % (h2.shape[0], y2.shape[0]))
            bad_t = (y2 != -100) & ((y2 < 0) | (y2 >= lm_head_weight.shape[0]))
            if bool(bad_t.any()):
                raise ValueError("labels contain target outside [0, vocab_size) (only -100 ignored)")
            chunk = max(int(chunk_tokens), 1)
            total = torch.zeros((), dtype=torch.float32, device=h2.device)
            n_tok = 0
            with torch.no_grad():
                wf = lm_head_weight.float()
                for s in range(0, h2.shape[0], chunk):
                    yc = y2[s:s + chunk]
                    m = yc != -100
                    if not bool(m.any()):
                        continue
                    logits = h2[s:s + chunk][m].float() @ wf.t()
                    total = total + F.cross_entropy(logits, yc[m], reduction="sum")
                    n_tok += int(m.sum().item())
            ctx.save_for_backward(h2, lm_head_weight, y2)
            ctx.hidden_shape = orig_shape
            ctx.chunk_tokens = chunk
            ctx.n_tok = n_tok
            return total / max(n_tok, 1)

        @staticmethod
        def backward(ctx, grad_output):
            h2, w, y2 = ctx.saved_tensors
            chunk = ctx.chunk_tokens
            scale = float(grad_output) / float(max(ctx.n_tok, 1))
            gh = torch.zeros(h2.shape, dtype=torch.float32, device=h2.device)
            if not w.requires_grad:
                # Frozen lm_head (LoRA on frozen base): compute fp32 logits IDENTICALLY to forward
                # (hc.float() @ w.float().t()), allocating ONE detached fp32 weight tensor per backward
                # (never per chunk, never fp32 gw), and backprop ONLY wrt hidden rows hc (grad None for w).
                with torch.no_grad():
                    wf = w.float()
                for s in range(0, h2.shape[0], chunk):
                    yc = y2[s:s + chunk]
                    m = yc != -100
                    if not bool(m.any()):
                        continue
                    idx = torch.nonzero(m, as_tuple=False).squeeze(-1) + s
                    hc = h2[idx].detach().float().requires_grad_(True)
                    with torch.enable_grad():
                        logits = hc @ wf.t()
                        loss = F.cross_entropy(logits, yc[m], reduction="sum") * scale
                        dhc = torch.autograd.grad(loss, [hc])[0]
                    gh[idx] += dhc.detach().float()
                    del logits, loss, dhc, hc
                return gh.reshape(ctx.hidden_shape).to(h2.dtype), None, None, None
            gw = torch.zeros(w.shape, dtype=torch.float32, device=w.device)
            for s in range(0, h2.shape[0], chunk):
                yc = y2[s:s + chunk]
                m = yc != -100
                if not bool(m.any()):
                    continue
                idx = torch.nonzero(m, as_tuple=False).squeeze(-1) + s
                hc = h2[idx].detach().float().requires_grad_(True)
                wc = w.detach().float().requires_grad_(True)
                with torch.enable_grad():
                    logits = hc @ wc.t()
                    loss = F.cross_entropy(logits, yc[m], reduction="sum") * scale
                    dhc, dwc = torch.autograd.grad(loss, [hc, wc])
                gh[idx] += dhc.detach()
                gw += dwc.detach()
                del logits, loss, dhc, dwc
            return gh.reshape(ctx.hidden_shape).to(h2.dtype), gw.to(w.dtype), None, None

    return _ChunkedLinearCEImpl


def chunked_cross_entropy(hidden, lm_head_weight, labels, chunk_tokens=512):
    """Chunked linear cross-entropy: never materializes full [N, V] logits and never
    retains chunk logits in ctx. Works with torch tensors or pure-python lists."""
    t_mod = _get_torch()
    if t_mod is not None and t_mod.is_tensor(hidden):
        return _ChunkedLinearCE.apply(hidden, lm_head_weight, labels, chunk_tokens)
    return chunked_log_softmax_loss(hidden, lm_head_weight, labels, chunk_tokens=chunk_tokens)


def training_loss(hidden, lm_head_weight, labels, chunk_tokens=512, maxlen=4096):
    """Non-retaining chunked linear CE helper (chunk_tokens from caller/config).

    Used by custom training/smoke loss callers; never retains chunk logits in ctx."""
    return chunked_cross_entropy(hidden, lm_head_weight, labels, chunk_tokens)


# ---------------- chunked logp for preference sequences ----------------
def _sum_python_logps_chunk(logits, tgt_list, ignore_index):
    """Compute one Python logits chunk logp sum in its own frame so rows/r/t die on return."""
    rows = logits[0] if logits and isinstance(logits[0][0], list) else logits
    if len(rows) != len(tgt_list):
        raise ValueError("logits rows and targets length mismatch (%d != %d)" % (len(rows), len(tgt_list)))
    subtotal = 0.0
    for r, t in zip(rows, tgt_list):
        t = int(t)
        if t == ignore_index:
            continue
        if t < 0 or t >= len(r):
            raise ValueError("target class %d outside [0, %d)" % (t, len(r)))
        subtotal += (r[t] - _logsumexp_py(r))
    return subtotal


def compute_sequence_logps(model_forward_callable, chunks, ignore_index=-100):
    """Compute summed logp of target tokens one micro-chunk at a time.

    Chunks are processed sequentially and their logits released before the next
    chunk; never materializes chosen+rejected vocab tensors simultaneously.
    Returns a float sum of token log-probabilities. Targets outside [0, V) other
    than ignore_index raise ValueError.
    """
    total = 0.0
    t_mod = _get_torch()
    for ch in chunks:
        if isinstance(ch, dict):
            ids = ch["input_ids"]
            tgt = ch.get("labels")
        elif isinstance(ch, (tuple, list)) and len(ch) == 2 and isinstance(ch[0], (list, tuple)):
            ids, tgt = ch[0], ch[1]
        else:
            ids = ch
            tgt = ch
        if tgt is None:
            tgt = ids
        out = model_forward_callable(ids)
        logits = out.logits if hasattr(out, "logits") else (out[0] if isinstance(out, tuple) else out)
        del out
        if t_mod is not None and t_mod.is_tensor(logits):
            lg = logits.float()
            if lg.dim() == 3:
                lg = lg[0]
            tg = t_mod.tensor(list(tgt), dtype=t_mod.long, device=lg.device)
            if int(tg.numel()) != int(lg.shape[0]):
                raise ValueError("logits rows and targets length mismatch (%d != %d)" % (lg.shape[0], tg.numel()))
            keep = tg != ignore_index
            if bool(((tg[keep] < 0) | (tg[keep] >= lg.shape[-1])).any()):
                raise ValueError("target class outside [0, %d)" % (lg.shape[-1],))
            logp = t_mod.log_softmax(lg, dim=-1)
            if bool(keep.any()):
                pos = t_mod.nonzero(keep, as_tuple=False).squeeze(-1)
                tok_lp = logp[pos].gather(-1, tg[keep].unsqueeze(-1)).squeeze(-1)
                total += float(tok_lp.sum().item())
            del logp, lg, logits
        else:
            total += _sum_python_logps_chunk(logits, list(tgt), ignore_index)
            del logits
    return total


def compute_preference_logps(model_forward_callable, chosen_chunks, rejected_chunks):
    """chosen and rejected run SEQUENTIALLY (chosen first, released, then rejected)."""
    chosen_lp = compute_sequence_logps(model_forward_callable, chosen_chunks)
    rejected_lp = compute_sequence_logps(model_forward_callable, rejected_chunks)
    return chosen_lp, rejected_lp


# ------------------- per-epoch random shuffle -------------------
SHUFFLE_TRUE_STRINGS = ("true", "random")


def validate_exp1_shuffle(shuffle):
    """Single source of truth for Exp1 shuffle setting: True or 'true'/'random'."""
    if shuffle is True:
        return True
    if isinstance(shuffle, str) and shuffle.strip().lower() in SHUFFLE_TRUE_STRINGS:
        return True
    raise ValueError("exp1 requires random shuffle every epoch (True or 'random'/'true'), "
                     "got %r" % (shuffle,))


def epoch_order(n_rows, epoch, seed=42, shuffle=True):
    validate_exp1_shuffle(shuffle)
    order = list(range(int(n_rows)))
    _random = _make_rng(seed, epoch)
    _random.shuffle(order)
    return order


def _make_rng(seed, epoch):
    digest = hashlib.sha256(("%d:%d" % (int(seed), int(epoch))).encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:16], "big"))


def iter_epoch_orders(n_rows, epochs, seed=42, shuffle=True):
    return [epoch_order(n_rows, ep, seed=seed, shuffle=shuffle) for ep in range(int(epochs))]


# ------------------- prompt dropout 50/30/20 -------------------
def prompt_dropout_weights(policy):
    p = policy or {}
    keep = p.get("canonical_minimal", p.get("keep", 0.5))
    empty = p.get("empty", p.get("drop", 0.3))
    para = p.get("paraphrased", p.get("replace", 0.2))
    weights = (float(keep), float(empty), float(para))
    if any((not _math.isfinite(w)) or w < 0.0 for w in weights):
        raise ValueError("prompt_dropout weights must be finite and nonnegative: %r" % (weights,))
    if abs(sum(weights) - 1.0) > 1e-6:
        raise ValueError("prompt_dropout weights must sum to 1.0, got %r" % (weights,))
    return weights


def validate_prompt_dropout_policy(policy):
    """Validate weights AND that positive-weight non-empty variants have prompt strings.

    `empty` intentionally blanks system content so it needs no string; canonical_minimal
    and paraphrased with weight > 0 must each map in policy['prompts'] to a non-empty string.
    Never silently falls back to original prompt or blanks a non-empty variant.
    """
    keep_p, _drop_p, para_p = prompt_dropout_weights(policy)
    prompts = (policy or {}).get("prompts")
    prompts = prompts if isinstance(prompts, dict) else {}
    for key, weight in (("canonical_minimal", keep_p), ("paraphrased", para_p)):
        if weight > 0.0:
            val = prompts.get(key)
            if val is None or not isinstance(val, str) or not val.strip():
                raise ValueError("prompt_dropout prompts.%s must be a non-empty string when its "
                                 "weight is positive (%.3f)" % (key, weight))
    return True


def select_system_prompt_variant(rng, policy):
    keep_p, drop_p, _ = prompt_dropout_weights(policy)
    u = rng.random()
    if u < keep_p:
        return "canonical_minimal"
    if u < keep_p + drop_p:
        return "empty"
    return "paraphrased"


def apply_prompt_dropout(messages, rng, policy, replace_text=""):
    """50/30/20 system prompt policy: canonical minimal / empty / paraphrased tool-format.
    Prompt strings come from policy['prompts'] (JSON config), never code constants.
    Returns a NEW message list; input is not mutated."""
    validate_prompt_dropout_policy(policy)
    msgs = [dict(m) for m in messages]
    sys_idx = next((i for i, m in enumerate(msgs) if m.get("role") == "system"), None)
    variant = select_system_prompt_variant(rng, policy)
    prompts = (policy or {}).get("prompts") or {}
    if variant == "empty":
        if sys_idx is not None:
            msgs[sys_idx]["content"] = ""
        return msgs
    if variant == "canonical_minimal":
        text = prompts.get("canonical_minimal")
    else:
        text = replace_text or prompts.get("paraphrased")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("resolved prompt text for %s must be a non-empty string" % variant)
    if sys_idx is None:
        msgs.insert(0, {"role": "system", "content": text})
    else:
        msgs[sys_idx]["content"] = text
    return msgs


# ------------------- smoke-20step metrics -------------------
def record_smoke_metrics(out_path, peak_vram_bytes=None, tokens_processed=0, elapsed_seconds=None, steps=0,
                          mean_loss_first=None, mean_loss_last=None):
    """Write smoke metrics JSON (peak VRAM + tok/s). CPU-safe: works without CUDA."""
    t = _get_torch()
    if peak_vram_bytes is None:
        peak_vram_bytes = int(t.cuda.max_memory_allocated()) if (t is not None and t.cuda.is_available()) else 0
    elapsed = float(elapsed_seconds or 0.0)
    tok_per_s = (float(tokens_processed) / elapsed) if elapsed > 0 else 0.0
    data = {
        "peak_vram_bytes": int(peak_vram_bytes), "peak_vram": int(peak_vram_bytes),
        "tokens_processed": int(tokens_processed), "elapsed_seconds": elapsed, "elapsed_s": elapsed,
        "tok_per_s": tok_per_s, "tokens_per_sec": tok_per_s, "steps": int(steps),
        "optimizer_steps": int(steps),
        "mean_loss_first": mean_loss_first, "mean_loss_last": mean_loss_last,
    }
    if out_path is not None:
        p = pathlib.Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    return data


def run_smoke_20step(step_fn, metrics_path=None, tokens_per_step=0, steps=20, clock=time.time):
    """Run EXACTLY `steps` (default 20) optimizer steps via step_fn(i), then write metrics."""
    t0 = clock()
    done = 0
    for i in range(int(steps)):
        step_fn(i)
        done += 1
    elapsed = clock() - t0
    t_mod = _get_torch()
    peak = None
    if t_mod is not None and t_mod.cuda.is_available():
        peak = int(t_mod.cuda.max_memory_allocated())
    return record_smoke_metrics(metrics_path, peak_vram_bytes=peak,
                                tokens_processed=done * int(tokens_per_step),
                                elapsed_seconds=elapsed, steps=done)


# ---------------- init_checkpoint & export helpers -------------------
def resolve_init_checkpoint(cfg, base_model=None):
    """init_checkpoint (default null) selects an optional shared foundation checkpoint;
    when null, fall back to the untouched base model."""
    ckpt = (cfg or {}).get("init_checkpoint")
    return ckpt if ckpt else (base_model or (cfg or {}).get("base_model"))


def _sha256_path(p):
    return file_sha256(str(p))


def _sha256_or_none(p):
    if p and pathlib.Path(str(p)).is_file():
        return file_sha256(str(p))
    return None


def _atomic_write_json(path, obj):
    """Write JSON via a same-dir temp file and atomic os.replace (never partial JSON)."""
    p = pathlib.Path(path)
    tmp = p.with_name("%s.tmp-%d" % (p.name, _os.getpid()))
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2)
            f.flush()
        _os.replace(str(tmp), str(p))
    finally:
        if tmp.exists():
            tmp.unlink()


def _atomic_copy_file(src, dst):
    """Copy src to a same-dir temp file then atomically replace dst."""
    s, d = pathlib.Path(src), pathlib.Path(dst)
    tmp = d.with_name("%s.tmp-%d" % (d.name, _os.getpid()))
    try:
        _shutil.copy2(s, tmp)
        _os.replace(str(tmp), str(d))
    finally:
        if tmp.exists():
            tmp.unlink()


def produce_domain_artifacts(output_dir, domain_name, adapter_dir=None, gguf_path=None,
                             base_model=None, init_checkpoint=None, model_config=None, cfg=None):
    """Write traceable domain export manifest and artifact directory manifest.

    Records (a) the unmerged bf16 LoRA adapter (path + sha256 when present) and (b) the
    Q8_0 GGUF path, plus standalone model dir manifest and lineage. Preflights ALL
    supplied sources before touching any destination; copies/hashes all files BEFORE
    atomically replacing summary_manifest.json. On ANY failure, removes summary_manifest.json
    so an old manifest can never point at deleted or replaced bytes. When a source arg is
    omitted, stale prior destination file for that artifact is removed on success.
    """
    cfg = cfg or {}
    if init_checkpoint is None:
        init_checkpoint = cfg.get("init_checkpoint")
    base_model = base_model or cfg.get("base_model") or "Qwen/Qwen3.5-4B"
    root = pathlib.Path(output_dir)
    dom_dir = root / domain_name
    sum_path = dom_dir / "summary_manifest.json"
    try:
        model_dir = dom_dir / "standalone_model"
        adapter_out = dom_dir / "lora_adapter"
        for d in (model_dir, adapter_out):
            d.mkdir(parents=True, exist_ok=True)
        adapter_file = adapter_out / "adapter_model.safetensors"
        gguf_out = dom_dir / ("%s-Q8_0.gguf" % domain_name)
        src_gguf = pathlib.Path(gguf_path) if gguf_path else None

        # 1) Preflight EVERY supplied source before any destination copy/unlink.
        cand = None
        if adapter_dir:
            cand = pathlib.Path(adapter_dir) / "adapter_model.safetensors"
            if not cand.is_file():
                raise FileNotFoundError("adapter source missing, refusing stale reuse: %s" % cand)
        if src_gguf is not None and not src_gguf.is_file():
            raise FileNotFoundError("GGUF source missing, refusing stale reuse: %s" % src_gguf)

        # 2) Materialize destination artifacts via atomic replaces only after preflight passes.
        if cand is not None:
            if cand.resolve() != adapter_file.resolve():
                _atomic_copy_file(cand, adapter_file)
        elif adapter_file.exists():
            adapter_file.unlink()

        if src_gguf is not None:
            if src_gguf.resolve() != gguf_out.resolve():
                _atomic_copy_file(src_gguf, gguf_out)
        elif gguf_out.exists():
            gguf_out.unlink()

        cfg_doc = dict(model_config) if isinstance(model_config, dict) else {}
        cfg_doc.setdefault("architectures", ["Exp1DomainModel"])
        cfg_doc["torch_dtype"] = "bfloat16"
        cfg_doc["domain_name"] = domain_name
        cfg_doc["init_checkpoint"] = init_checkpoint
        model_cfg_path = model_dir / "config.json"
        _atomic_write_json(model_cfg_path, cfg_doc)
        weights_manifest = {
            "files": {p.name: _sha256_path(p) for p in sorted(model_dir.glob("*"))
                      if p.is_file() and p.name != "weights_manifest.json"},
            "quantization": "bf16-merged",
        }
        wm_path = model_dir / "weights_manifest.json"
        _atomic_write_json(wm_path, weights_manifest)

        # 3) Hash AFTER all copies completed, and commit manifest LAST (atomic).
        base_sha = _sha256_or_none(base_model)
        init_sha = _sha256_or_none(init_checkpoint) if init_checkpoint else None
        manifest = {
            "domain_name": domain_name,
            "domain_dir": str(dom_dir),
            "standalone_model_dir": str(model_dir),
            "model_config_path": str(model_cfg_path),
            "weights_manifest_path": str(wm_path),
            "gguf_q8_0_path": str(gguf_out),
            "gguf_path": str(gguf_out),
            "lora_adapter_dir": str(adapter_out),
            "unmerged_adapter_dir": str(adapter_out),
            "unmerged_lora_adapter_dir": str(adapter_out),
            "adapter_model_safetensors": str(adapter_file),
            "adapter_model_safetensors_sha256": _sha256_or_none(adapter_file),
            "adapter_preserved": adapter_file.is_file(),
            "base_model": str(base_model) if base_model else None,
            "base_sha256": base_sha,
            "init_checkpoint": str(init_checkpoint) if init_checkpoint else None,
            "init_checkpoint_sha256": init_sha,
            "lineage": {"base_sha256": base_sha, "init_checkpoint_sha256": init_sha,
                        "base_model": str(base_model) if base_model else None,
                        "init_checkpoint": str(init_checkpoint) if init_checkpoint else None},
            "paths": {"standalone_model_dir": str(model_dir), "gguf_q8_0": str(gguf_out),
                      "unmerged_lora_adapter_dir": str(adapter_out),
                      "adapter_model_safetensors": str(adapter_file)},
            "summary_manifest_path": str(sum_path),
        }
        _atomic_write_json(sum_path, manifest)
        return manifest
    except Exception:
        # Never leave an old summary manifest pointing at deleted/replaced/partial bytes.
        if sum_path.exists():
            sum_path.unlink()
        raise


if __name__ == "__main__":
    raise SystemExit(main())
