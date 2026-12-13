import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from report import report

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=["smoke","test"])
    parser.add_argument("--root",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--batch",default=16,type=int)
    args=parser.parse_args()
    root,out=args.root.resolve(),args.out.resolve()
    if out==root or root in out.parents:
        parser.error("Choose a private output folder outside the shared root")
    out.mkdir(parents=True,exist_ok=True)
    methods=["base","full","lora","qlora"]
    def execute(task,method,seed,cap,dest):
        cmd=[sys.executable,str(Path(__file__).with_name("run.py")),"--task",task,"--method",method,
             "--seed",str(seed),"--root",str(root),"--out",str(dest),"--batch",str(args.batch),"--cap",str(cap)]
        start=time.monotonic()
        result=subprocess.run(cmd,stderr=subprocess.PIPE,text=True)
        with (out/"attempts.jsonl").open("a") as f:
            f.write(json.dumps(dict(command=cmd,seconds=time.monotonic()-start,exit=result.returncode,
                                    error=result.stderr[-4000:] if result.returncode else None))+"\n")
        if result.returncode:
            print(result.stderr[-4000:],file=sys.stderr)
        return result.returncode==0
    if args.stage=="smoke":
        cap=512  # validation gold answer+EOS: max 349 tokens, 8/500 >256, 0 >512
        # Recalculate all 500 gold lengths with the actual pinned HF tokenizer in Colab.
        from datasets import load_dataset
        from transformers import AutoTokenizer
        val_ids=json.loads((root/"splits.json").read_text())["val"]
        assert len(val_ids)==len(set(val_ids))==500
        ds=load_dataset("openai/gsm8k","main",split="train",revision="740312add88f781978c0658806c59bc2815b9866")
        tok=AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B",revision="060db6499f32faf8b98477b0a26969ef7d8b9987")
        assert tok.eos_token_id is not None
        gold_lengths=[len(tok.encode(ds[i]["answer"],add_special_tokens=False))+1 for i in val_ids]
        assert max(gold_lengths)<=cap, f"Validation gold max {max(gold_lengths)} exceeds cap {cap}"
        dest=out/f"val-{cap}"
        ok=[execute("smoke",m,0,cap,dest) for m in methods]
        if not all(ok):
            raise SystemExit("Review attempts.jsonl and resume.")
        rows=[json.loads(line) for p in dest.glob("smoke-*.jsonl") for line in p.read_text().splitlines()]
        assert len(rows)==48
        (out/"length.json").write_text(json.dumps(dict(cap=cap,
            rule=f"validation gold max {max(gold_lengths)} -> {cap}",
            validation_gold=dict(count=len(gold_lengths),max_tokens_with_eos=max(gold_lengths),
                over_256=sum(n>256 for n in gold_lengths),over_512=sum(n>512 for n in gold_lengths),
                tokens_with_eos_by_id={str(i):n for i,n in zip(val_ids,gold_lengths)},
                tokenizer="Qwen/Qwen2.5-0.5B",tokenizer_revision="060db6499f32faf8b98477b0a26969ef7d8b9987"),
            validation_rows=48,hit_cap={m:sum(r["hit_cap"] for r in rows if r["method"]==m) for m in methods})))
    else:
        cap=json.loads((out/"length.json").read_text())["cap"]
        for task in ["mmlu","gsm"]:
            task_methods=methods+(["nf4base"] if task=="mmlu" else [])
            for m in task_methods:
                for seed in ([0] if m in ("base","nf4base") else [0,1]):
                    if not execute(task,m,seed,cap,out):
                        report(out)
                        raise SystemExit("Review attempts.jsonl and resume.")
                    report(out)
if __name__=="__main__":
    main()
