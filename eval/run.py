import argparse
import fcntl
import json
import os
import random
import re
import time
from pathlib import Path
from gsm8k_parser import PARSER_VERSION, normalize_number, parse_first_answer

BASE = "Qwen/Qwen2.5-0.5B"
LETTERS = "ABCD"


def extract(answer):
    match = re.search(r"#### (\-?[0-9\.\,]+)", answer)
    return match.group(1).replace(",", "") if match else None


def chunks(ids, size):
    for start in range(0, len(ids), size):
        yield ids[start:start + size]


def suffixes(sequences, width, eos, cap):
    for sequence in sequences:
        tokens = sequence[width:]
        stop = next((i for i, token in enumerate(tokens) if token in eos), len(tokens))
        yield tokens[:stop], stop == cap


def recover(file):
    file.seek(0)
    seen = set()
    while True:
        start = file.tell()
        line = file.readline()
        if not line:
            return seen
        if not line.endswith(b"\n"):
            file.truncate(start)
            file.seek(start)
            return seen
        key = json.loads(line)["id"]
        if key in seen:
            raise ValueError(f"Duplicate ID {key}")
        seen.add(key)


def freeze(path, value):
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f"Incompatible run metadata: {path}")
    else:
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(value, indent=2))
        temp.replace(path)


def choices(model, tok, question):
    import torch
    prompt = question["question"] + "\n" + "\n".join(
        f"{letter}. {option}" for letter, option in zip(LETTERS, question["choices"])) + "\nAnswer:"
    prefix = tok.encode(prompt, add_special_tokens=False)
    candidates = []
    for letter in LETTERS:
        ids = tok.encode(prompt + " " + letter, add_special_tokens=False)
        if ids[:len(prefix)] != prefix or len(ids) <= len(prefix):
            raise ValueError("Candidate boundary is unstable")
        candidates.append(ids[len(prefix):])
    lengths = list(map(len, candidates))
    if max(lengths) == 1:
        tensor = torch.tensor([prefix], device=model.device)
        logits = model(input_ids=tensor, attention_mask=torch.ones_like(tensor)).logits
        scores = logits[0, -1].float().log_softmax(-1)[[ids[0] for ids in candidates]].tolist()
    else:
        scores = []
        for candidate in candidates:
            tensor = torch.tensor([prefix + candidate], device=model.device)
            logits = model(input_ids=tensor, attention_mask=torch.ones_like(tensor)).logits
            positions = logits[0, len(prefix)-1:-1].float().log_softmax(-1)
            scores.append(positions.gather(1, tensor[0, len(prefix):, None]).sum().item())

    pred = LETTERS[max(range(4), key=scores.__getitem__)]
    gold = LETTERS[question["answer"]]
    return dict(gold=gold, parsed=pred, correct=pred == gold, scores=scores, candidate_lengths=lengths)


def run(a):
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import PeftModel
    root, out = a.root.resolve(), a.out.resolve()
    if out == root or root in out.parents:
        raise ValueError("Choose an output directory outside the shared project")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    out.mkdir(parents=True, exist_ok=True)
    if a.method == "nf4base" and a.task != "mmlu":
        raise ValueError("nf4base is an MMLU-only control")
    unseeded = a.method in ("base", "nf4base")
    if unseeded and a.seed != 0:
        raise ValueError(f"{a.method} is unseeded; use --seed 0")
    stem = f"{a.task}-{a.method}-{a.method if unseeded else a.seed}"
    source = BASE
    if not unseeded:
        lr = "1e-05" if a.method == "full" else "0.0002"
        source = str(root / "runs" / f"{a.method}_lr{lr}_seed{a.seed}")
        if not Path(source).is_dir():
            raise FileNotFoundError(source)
    repo = "cais/mmlu" if a.task == "mmlu" else "openai/gsm8k"
    with (out / (stem + ".jsonl")).open("a+b") as file:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = out / (stem + ".json")
        rev = ("c30699e8356da336a370243923dbaf21066bb9fe" if a.task == "mmlu"
               else "740312add88f781978c0658806c59bc2815b9866")
        model_rev = "060db6499f32faf8b98477b0a26969ef7d8b9987"
        split = "train" if a.task == "smoke" else "test"
        ds = load_dataset(repo, "all" if a.task == "mmlu" else "main", split=split, revision=rev)
        ids = list(range(len(ds)))
        if a.task == "smoke":
            ids = json.loads((root / "splits.json").read_text())["val"][:12]
            assert len(set(ids)) == 12
        elif a.task == "gsm":
            assert len(ids) == 1319
        else:
            groups = {}
            for i, subject in enumerate(ds["subject"]):
                groups.setdefault(subject, []).append(i)
            rng = random.Random(5690)
            assert len(groups) == 57
            ids = [i for subject in sorted(groups) for i in sorted(rng.sample(groups[subject], 5))]
        freeze(manifest, dict(data_revision=rev, base_revision=model_rev, dataset=repo, split=split,
                              ids=ids, sampling_seed=5690, checkpoint=source, cap=a.cap,
                              gsm8k_parser=PARSER_VERSION if a.task != "mmlu" else None))
        seen = recover(file)
        missing = [i for i in ids if i not in seen]
        if not missing:
            return
        kwargs = dict(torch_dtype=torch.float16, device_map={"":0})
        if a.method in ("qlora", "nf4base"):
            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
        tok = AutoTokenizer.from_pretrained(BASE, revision=model_rev, padding_side="left")
        tok.pad_token = tok.eos_token
        model = (AutoModelForCausalLM.from_pretrained(source, **kwargs) if a.method == "full"
                 else AutoModelForCausalLM.from_pretrained(BASE, revision=model_rev, **kwargs))
        rp = getattr(model.config, "rope_parameters", None) or {}
        theta = getattr(model.config, "rope_theta", None) or rp.get("rope_theta")
        if theta != 1_000_000.0:
            raise RuntimeError(f"{a.method}: RoPE theta={theta}, expected 1e6 (transformers version mismatch?)")
        if a.method in ("lora", "qlora"):
            model = PeftModel.from_pretrained(model, source)
        model.eval()
        with torch.inference_mode():
            for batch in chunks(missing, a.batch):
                started = time.monotonic()
                rows = [ds[i] for i in batch]
                if a.task == "mmlu":
                    records = [dict(choices(model, tok, r), subject=r["subject"]) for r in rows]
                else:
                    prompts = [f"Question: {r['question']}\nAnswer: " for r in rows]
                    enc = tok(prompts, padding=True, return_tensors="pt", add_special_tokens=False).to(model.device)
                    seq = model.generate(**enc, max_new_tokens=a.cap, do_sample=False, num_beams=1, use_cache=True,
                                         eos_token_id=tok.eos_token_id, pad_token_id=tok.eos_token_id)
                    records = []
                    for r, (tokens, hit) in zip(rows, suffixes(seq.tolist(), enc.input_ids.shape[1], {tok.eos_token_id}, a.cap)):
                        raw = tok.decode(tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                        pred, parse_source, _ = parse_first_answer(raw)
                        gold = normalize_number(extract(r["answer"]))
                        assert gold is not None
                        records.append(dict(question=r["question"], gold=gold, raw=raw, parsed=pred,
                                            parse_source=parse_source, correct=pred == gold, hit_cap=hit))
                for i, rec in zip(batch, records):
                    rec.update(id=i, method=a.method, seed=None if unseeded else a.seed,
                               batch_seconds=time.monotonic()-started)
                    file.write((json.dumps(rec)+"\n").encode())
                file.flush()
                os.fsync(file.fileno())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("root", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--method", choices=["base","nf4base","full","lora","qlora"], required=True)
    p.add_argument("--seed", type=int, choices=[0,1], default=0)
    p.add_argument("--task", choices=["smoke","gsm","mmlu"], required=True)
    p.add_argument("--cap", type=int, required=True)
    p.add_argument("--batch", type=int, default=16)
    a = p.parse_args()
    if min(a.cap,a.batch) < 1:
        p.error("batch and cap must be positive")
    run(a)
