
import json, math, time, random, pathlib, torch
from unsloth import FastLanguageModel
MODEL = "unsloth/Qwen3.5-4B"
DATA = r"E:\sec-training\dataset_v3b\train.jsonl"
OUT = pathlib.Path(r"E:\sec-training\adapter_qwen35_v1"); OUT.mkdir(parents=True, exist_ok=True)
MERGED = r"E:\sec-training\merged_qwen35_v1"
LOG = pathlib.Path(r"E:\sec-training\train_qwen35_v1.log")
MAXLEN = 2048; LR = 1e-4; EPOCHS = 2; BATCH = 4; SEED = 51
def log(m):
    with open(LOG, "a", encoding="utf-8") as f: f.write(str(m) + "\n")
    print(m, flush=True)
torch.manual_seed(SEED); random.seed(SEED)
model, tok = FastLanguageModel.from_pretrained(model_name=MODEL, max_seq_length=MAXLEN, dtype=torch.bfloat16, load_in_4bit=False, load_in_8bit=False, full_finetuning=False)
tok = getattr(tok, "tokenizer", tok)
model = FastLanguageModel.get_peft_model(model, r=16, lora_alpha=32, target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"], lora_dropout=0.05, bias="none", use_gradient_checkpointing="unsloth", random_state=SEED, use_rslora=False)
FastLanguageModel.for_training(model); model.train()
if tok.pad_token is None: tok.pad_token = tok.eos_token
rows = [json.loads(l) for l in open(DATA, encoding="utf-8") if l.strip()]
examples = []
for r in rows:
    msgs = r["messages"]
    full = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    prompt = tok.apply_chat_template(msgs[:1], tokenize=False, add_generation_prompt=True)
    full_ids = tok(full, add_special_tokens=False)["input_ids"]; prompt_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    n_prompt = 0
    for a, b in zip(full_ids, prompt_ids):
        if a == b: n_prompt += 1
        else: break
    labels = list(full_ids)
    for i in range(min(n_prompt, len(labels))): labels[i] = -100
    examples.append({"input_ids": full_ids[:MAXLEN], "labels": labels[:MAXLEN]})
log("examples=%d avg_tokens=%d lr=%g epochs=%d batch=%d steps=%d" % (len(examples), sum(len(e["input_ids"]) for e in examples)//max(1,len(examples)), LR, EPOCHS, BATCH, math.ceil(len(examples)/BATCH)*EPOCHS))
params = [p for p in model.parameters() if p.requires_grad]
log("trainable %.2fM" % (sum(p.numel() for p in params)/1e6))
opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.01)
def collate(batch):
    L = max(len(x["input_ids"]) for x in batch)
    ids = torch.full((len(batch), L), tok.pad_token_id, dtype=torch.long); lab = torch.full((len(batch), L), -100, dtype=torch.long); att = torch.zeros((len(batch), L), dtype=torch.long)
    for i, x in enumerate(batch):
        n = len(x["input_ids"]); ids[i, :n] = torch.tensor(x["input_ids"]); lab[i, :n] = torch.tensor(x["labels"]); att[i, :n] = 1
    return ids.to("cuda"), lab.to("cuda"), att.to("cuda")
rng = random.Random(SEED)
t0 = time.time(); step = 0; losses = []
for ep in range(EPOCHS):
    order = list(range(len(examples))); rng.shuffle(order)
    for i in range(0, len(order), BATCH):
        batch = [examples[j] for j in order[i:i+BATCH]]
        ids, lab, att = collate(batch)
        out = model(input_ids=ids, attention_mask=att, labels=lab)
        out.loss.backward(); losses.append(float(out.loss))
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(); step += 1
        if step % 50 == 0:
            log("ep %d step %d loss %.4f elapsed %.0fs" % (ep, step, sum(losses[-50:])/50, time.time()-t0))
log("mean_loss %.4f steps %d elapsed %.0fs" % (sum(losses)/max(1,len(losses)), step, time.time()-t0))
model.save_pretrained(str(OUT)); log("adapter saved " + str(OUT))
try:
    model.save_pretrained_merged(MERGED, tok, save_method="merged_16bit")
    log("merged saved " + MERGED)
except Exception as e:
    log("MERGE SAVE ERR %r" % (e,))
    try:
        m2 = model.merge_and_unload()
        m2.save_pretrained(MERGED); tok.save_pretrained(MERGED)
        log("merged via merge_and_unload " + MERGED)
    except Exception as e2:
        log("MERGE FALLBACK ERR %r" % (e2,))
log("TRAIN DONE")
