import argparse, json, math, os, random, time
import numpy as np, torch
from datasets import load_dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                          get_cosine_schedule_with_warmup)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

MODEL = "Qwen/Qwen2.5-0.5B"
DEFAULT_LR = {"full": 1e-5, "lora": 2e-4, "qlora": 2e-4}

p = argparse.ArgumentParser()
p.add_argument("--method", required=True, choices=["full", "lora", "qlora"])
p.add_argument("--seed", type=int, default=0)
p.add_argument("--lr", type=float, default=None)
p.add_argument("--epochs", type=int, default=2)
p.add_argument("--bs", type=int, default=4)
p.add_argument("--accum", type=int, default=8)
p.add_argument("--max_len", type=int, default=512)
p.add_argument("--max_train", type=int, default=None)  # smoke tests only
p.add_argument("--tag", default="")
p.add_argument("--root", default="/content/drive/MyDrive/genai_final_project")
a = p.parse_args()
lr = a.lr or DEFAULT_LR[a.method]

run = f"{a.method}_lr{lr:g}_seed{a.seed}{a.tag}"
out = f"{a.root}/runs/{run}"
if os.path.exists(f"{out}/metrics.json"):
    print("already done:", run); raise SystemExit
os.makedirs(out, exist_ok=True)

random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)

# ---- data: fixed split shared by every method (split seed 0, saved once) ----
ds = load_dataset("openai/gsm8k", "main")
split_path = f"{a.root}/splits.json"
if not os.path.exists(split_path):
    idx = np.random.RandomState(0).permutation(len(ds["train"])).tolist()
    json.dump({"val": idx[:500], "train": idx[500:]}, open(split_path, "w"))
sp = json.load(open(split_path))
train_ds = ds["train"].select(sp["train"])
val_ds = ds["train"].select(sp["val"])
if a.max_train:
    train_ds = train_ds.select(range(a.max_train)); val_ds = val_ds.select(range(min(32, a.max_train)))

tok = AutoTokenizer.from_pretrained(MODEL)

def encode(ex):
    pr = tok(f"Question: {ex['question']}\nAnswer: ", add_special_tokens=False)["input_ids"]
    an = tok(ex["answer"], add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    return {"input_ids": (pr + an)[:a.max_len], "labels": ([-100] * len(pr) + an)[:a.max_len]}

train_ds = train_ds.map(encode, remove_columns=train_ds.column_names)
val_ds = val_ds.map(encode, remove_columns=val_ds.column_names)

def collate(b):
    m = max(len(x["input_ids"]) for x in b)
    ids = torch.full((len(b), m), tok.pad_token_id); lab = torch.full((len(b), m), -100)
    att = torch.zeros((len(b), m), dtype=torch.long)
    for i, x in enumerate(b):
        n = len(x["input_ids"])
        ids[i, :n] = torch.tensor(x["input_ids"]); lab[i, :n] = torch.tensor(x["labels"]); att[i, :n] = 1
    return {"input_ids": ids.cuda(), "labels": lab.cuda(), "attention_mask": att.cuda()}

g = torch.Generator().manual_seed(a.seed)
train_dl = torch.utils.data.DataLoader(train_ds, batch_size=a.bs, shuffle=True, generator=g, collate_fn=collate)
val_dl = torch.utils.data.DataLoader(val_ds, batch_size=2, collate_fn=collate)

# ---- model ----
if a.method == "qlora":
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb, device_map={"": 0})
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
else:
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32).cuda()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
if a.method in ("lora", "qlora"):
    cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, cfg)
model.config.use_cache = False

params = [q for q in model.parameters() if q.requires_grad]
n_train = sum(q.numel() for q in params)
n_total = sum(q.numel() for q in model.parameters())
print(f"{run}: trainable {n_train:,} / {n_total:,}")

opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
steps = math.ceil(len(train_dl) / a.accum) * a.epochs
sched = get_cosine_schedule_with_warmup(opt, int(0.03 * steps), steps)
scaler = torch.amp.GradScaler("cuda")

@torch.no_grad()
def val_loss():
    model.eval(); tot = n = 0
    for b in val_dl:
        with torch.autocast("cuda", dtype=torch.float16):
            l = model(**b).loss
        k = (b["labels"][:, 1:] != -100).sum().item(); tot += l.item() * k; n += k
    model.train(); return tot / n

torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
t0 = time.time(); log = []; model.train(); step = 0
for ep in range(a.epochs):
    for i, b in enumerate(train_dl):
        with torch.autocast("cuda", dtype=torch.float16):
            loss = model(**b).loss / a.accum
        scaler.scale(loss).backward()
        if (i + 1) % a.accum == 0 or i + 1 == len(train_dl):
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step(); step += 1
            if step % 20 == 0:
                print(f"ep{ep} step {step}/{steps} loss {loss.item() * a.accum:.4f}", flush=True)
                log.append({"step": step, "train_loss": loss.item() * a.accum})
    vl = val_loss(); log.append({"epoch": ep + 1, "val_loss": vl}); print(f"epoch {ep + 1} val_loss {vl:.4f}")
torch.cuda.synchronize()
metrics = {"run": run, "method": a.method, "seed": a.seed, "lr": lr, "epochs": a.epochs,
           "eff_batch": a.bs * a.accum, "trainable_params": n_train, "total_params": n_total,
           "train_seconds": time.time() - t0, "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9,
           "final_val_loss": vl, "log": log}

# ---- save (adapter only for lora/qlora; fp16 weights for full) ----
if a.method == "full":
    model.half()
model.save_pretrained(out); tok.save_pretrained(out)
json.dump(metrics, open(f"{out}/metrics.json", "w"), indent=1)
print("saved", out)
