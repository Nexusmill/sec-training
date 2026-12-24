#!/usr/bin/env python3
"""train_qwen35_v2 - Qwen3.5-4B LoRA training with holdout eval loss, early-stop
(forgetting abort) and a cosine LR schedule.

Differences from train_qwen35_v1.py (the rejected run):
  * trains on the TRAIN split only and evaluates on the disjoint HOLDOUT split
    (split_holdout.py output) every --eval-every steps;
  * eval loss is the forgetting detector: if eval loss rises for --patience
    consecutive evaluations the run stops early and reports stopped_early=true;
  * cosine LR schedule (--lr -> --lr * --min-lr-ratio) instead of a constant LR;
  * writes a JSON summary (losses, eval history, steps, stopped_early) next to
    the log, so the run leaves a checkable artifact.

Run under the Unsloth interpreter:
  E:\\Unsloth\\studio\\unsloth_studio\\Scripts\\python.exe scripts/train_qwen35_v2.py ...
"""
import argparse
import json
import math
import pathlib
import random
import time

import torch
from unsloth import FastLanguageModel

DEFAULT_TRAIN = r"E:\sec-training\dataset_v3b\train_split.jsonl"
DEFAULT_HOLDOUT = r"E:\sec-training\dataset_v3b\holdout.jsonl"
MODEL = "unsloth/Qwen3.5-4B"


def build_examples(tok, rows, maxlen):
    examples = []
    for r in rows:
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
        examples.append({"input_ids": full_ids[:maxlen], "labels": labels[:maxlen]})
    return examples


def collate(batch, pad_id):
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


def lr_for_step(base_lr, step, total_steps, min_ratio):
    if total_steps <= 1:
        return base_lr
    frac = min(1.0, step / (total_steps - 1))
    cos = 0.5 * (1.0 + math.cos(math.pi * frac))
    return base_lr * (min_ratio + (1.0 - min_ratio) * cos)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--train", default=DEFAULT_TRAIN)
    ap.add_argument("--holdout", default=DEFAULT_HOLDOUT)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--out-dir", default=r"E:\sec-training\adapter_qwen35_v2")
    ap.add_argument("--merged", default=r"E:\sec-training\merged_qwen35_v2")
    ap.add_argument("--log", default=r"E:\sec-training\train_qwen35_v2.log")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--maxlen", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=51)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--eval-batch", type=int, default=8)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--max-steps", type=int, default=0, help="smoke: stop after N steps (0 = full)")
    ap.add_argument("--no-merge", action="store_true")
    args = ap.parse_args(argv)

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = pathlib.Path(args.log)

    def log(m):
        line = str(m)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        print(line, flush=True)

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    train_rows = [json.loads(l) for l in open(args.train, encoding="utf-8") if l.strip()]
    hold_rows = [json.loads(l) for l in open(args.holdout, encoding="utf-8") if l.strip()]
    if not train_rows or not hold_rows:
        raise SystemExit("train and holdout splits must both be non-empty")

    model, tok = FastLanguageModel.from_pretrained(
        model_name=args.model, max_seq_length=args.maxlen, dtype=torch.bfloat16,
        load_in_4bit=False, load_in_8bit=False, full_finetuning=False)
    tok = getattr(tok, "tokenizer", tok)
    model = FastLanguageModel.get_peft_model(
        model, r=16, lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05, bias="none", use_gradient_checkpointing="unsloth",
        random_state=args.seed, use_rslora=False)
    FastLanguageModel.for_training(model)
    model.train()
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    examples = build_examples(tok, train_rows, args.maxlen)
    eval_examples = build_examples(tok, hold_rows, args.maxlen)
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
    worse = 0
    stopped_early = False
    cur_lr = args.lr
    for ep in range(args.epochs):
        order = list(range(len(examples)))
        rng.shuffle(order)
        for i in range(0, len(order), args.batch):
            if step >= total_steps:
                break
            cur_lr = lr_for_step(args.lr, step, total_steps, args.min_lr_ratio)
            for g in opt.param_groups:
                g["lr"] = cur_lr
            batch = [examples[j] for j in order[i:i + args.batch]]
            ids, lab, att = collate(batch, tok.pad_token_id)
            out = model(input_ids=ids, attention_mask=att, labels=lab)
            out.loss.backward()
            losses.append(float(out.loss))
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad()
            step += 1
            if args.eval_every and step % args.eval_every == 0:
                ev = eval_loss(model, eval_examples, tok.pad_token_id, args.eval_batch)
                eval_history.append({"step": step, "eval_loss": ev, "train_loss": sum(losses[-args.eval_every:]) / len(losses[-args.eval_every:]), "lr": cur_lr})
                log("step %d train %.4f eval %.4f lr %.3g elapsed %.0fs" % (step, eval_history[-1]["train_loss"], ev, cur_lr, time.time() - t0))
                if best_eval is not None and ev > best_eval:
                    worse += 1
                    if worse >= args.patience:
                        stopped_early = True
                        log("EARLY STOP (forgetting abort): eval loss rose %d consecutive evals (best %.4f, now %.4f)" % (worse, best_eval, ev))
                        break
                else:
                    best_eval = ev if best_eval is None else min(best_eval, ev)
                    worse = 0
        if stopped_early or step >= total_steps:
            break

    summary = {
        "train": args.train, "holdout": args.holdout, "model": args.model,
        "train_examples": len(examples), "holdout_examples": len(eval_examples),
        "steps": step, "total_steps": total_steps, "epochs": args.epochs, "batch": args.batch,
        "maxlen": args.maxlen, "lr": args.lr, "min_lr_ratio": args.min_lr_ratio, "seed": args.seed,
        "train_loss_first": losses[0] if losses else None,
        "train_loss_last": sum(losses[-10:]) / len(losses[-10:]) if losses else None,
        "mean_train_loss": sum(losses) / len(losses) if losses else None,
        "eval_history": eval_history, "best_eval_loss": best_eval,
        "stopped_early": stopped_early, "elapsed_s": round(time.time() - t0, 1),
    }
    log("summary " + json.dumps(summary))
    model.save_pretrained(str(out_dir))
    log("adapter saved " + str(out_dir))
    if not args.no_merge:
        try:
            model.save_pretrained_merged(args.merged, tok, save_method="merged_16bit")
            log("merged saved " + args.merged)
        except Exception as e:
            log("MERGE SAVE ERR %r" % (e,))
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    log("TRAIN DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
