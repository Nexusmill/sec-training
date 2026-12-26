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
    args.script = str(pathlib.Path(__file__).resolve())

    # ---- pre-train gate (in-process, BEFORE any model load) ----
    allowed, gate_report = pre_train_gate.evaluate(_gate_args(args))
    if not allowed:
        print("PRETRAIN GATE DENY: " + str(gate_report.get("reason")), flush=True)
        return 1
    tuple_hash = gate_report["tuple_hash"]
    change_spec_sha = (gate_report.get("checks") or {}).get("change_spec_sha256") or ""

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = pathlib.Path(args.log)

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
            "max_steps": args.max_steps, "smoke": bool(args.max_steps),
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
    steps_per_epoch = math.ceil(len(examples) / args.batch)
    total_steps = steps_per_epoch * args.epochs
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    log("train_examples=%d holdout_examples=%d total_steps=%d lr=%g cosine min_ratio=%g eval_every=%d patience=%d"
        % (len(examples), len(eval_examples), total_steps, args.lr, args.min_lr_ratio, args.eval_every, args.patience))
    log("trainable %.2fM" % (sum(p.numel() for p in params) / 1e6))

    rng = random.Random(args.seed)
    t0 = time.time()
    step = 0
    losses = []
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
    for ep in range(args.epochs):
        if args.curriculum == "kg":
            order = kgc.order_from_scores(kg_scores, ep, args.seed, args.curriculum_buckets)
        else:
            order = list(range(len(examples)))
            rng.shuffle(order)
        if ep == 0:
            epoch0_order = list(order)
        for i in range(0, len(order), args.batch):
            if step >= total_steps:
                break
            cur_lr = train_helpers.lr_for_step(args.lr, step, total_steps, args.min_lr_ratio)
            for g in opt.param_groups:
                g["lr"] = cur_lr
            bidx = order[i:i + args.batch]
            batch = [examples[j] for j in bidx]
            ids, lab, att = collate(batch, tok.pad_token_id)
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
                total_loss.backward()
            else:
                out = model(input_ids=ids, attention_mask=att, labels=lab)
                out.loss.backward()
                ce_val = float(out.loss)
            losses.append(ce_val)
            torch.nn.utils.clip_grad_norm_(params, clip_grad)
            opt.step()
            opt.zero_grad()
            step += 1
            if args.eval_every and step % args.eval_every == 0:
                ev = eval_loss(model, eval_examples, tok.pad_token_id, args.eval_batch)
                improved, stop_now = tracker.update(ev)
                best_eval = tracker.best
                eval_history.append({"step": step, "eval_loss": ev,
                                     "train_loss": sum(losses[-args.eval_every:]) / len(losses[-args.eval_every:]),
                                     "lr": cur_lr, "best": improved})
                log("step %d train %.4f eval %.4f lr %.3g elapsed %.0fs%s"
                    % (step, eval_history[-1]["train_loss"], ev, cur_lr, time.time() - t0,
                       " (best)" if improved else ""))
                if improved:
                    model.save_pretrained(str(out_dir))   # out_dir always holds the best adapter
                    best_saved = True
                    best_step = step
                    log("best adapter saved at step %d (eval %.4f)" % (step, ev))
                if stop_now:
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

    summary = {
        "train": args.train, "holdout": args.holdout, "model": args.base_model,
        "train_examples": len(examples), "holdout_examples": len(eval_examples),
        "steps": step, "total_steps": total_steps, "epochs": args.epochs, "batch": args.batch,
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
    merge_enabled = bool(hp.get("merge", True))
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


if __name__ == "__main__":
    raise SystemExit(main())
