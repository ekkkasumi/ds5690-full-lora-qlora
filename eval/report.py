import argparse
import csv
import json
from pathlib import Path
from xml.sax.saxutils import escape

def report(out):
    out.mkdir(parents=True, exist_ok=True)
    peak = {"base":None,"nf4base":None,"full":10.6,"lora":4.4,"qlora":3.1}
    table, examples, plot, mmlu_complete = [], {}, {}, {}
    for task,target in [("gsm",1319),("mmlu",285)]:
        for method in (peak.keys() if task=="mmlu" else ("base","full","lora","qlora")):
            values = []
            unseeded = method in ("base", "nf4base")
            for seed in ([method] if unseeded else [0,1]):
                path = out/f"{task}-{method}-{seed}.jsonl"
                lines = path.read_bytes().splitlines(keepends=True) if path.exists() else []
                rows = [json.loads(x) for x in lines if x.endswith(b"\n")]
                n = len(rows)
                acc = sum(r["correct"] for r in rows)/n if n else None
                if task=="gsm" and (seed=="base" or seed==0):
                    examples[method] = {r["id"]:r for r in rows}
                table.append([task,method,seed,n,target,acc,sum(r["parsed"] is None for r in rows),peak[method]])
                if n==target:
                    values.append(acc)
            if not unseeded:
                mean = sum(values)/2 if len(values)==2 else None
                table.append([task,method,"mean (complete seeds)",sum(r[3] for r in table[-2:]),2*target,mean,None,peak[method]])
                if task=="gsm":
                    plot[method]=mean
                elif mean is not None:
                    mmlu_complete[method]=mean
            elif task=="mmlu" and len(values)==1:
                mmlu_complete[method]=values[0]
    with (out/"scores.csv").open("w") as f:
        w=csv.writer(f)
        w.writerow(["task","method","seed","evaluated","target","accuracy","parse_failures","training_peak_GB"])
        w.writerows(table)
    contrasts=[]
    for method in ("full", "lora"):
        if method in mmlu_complete and "base" in mmlu_complete:
            contrasts.append([f"{method}_minus_fp16base",mmlu_complete[method]-mmlu_complete["base"]])
    if "qlora" in mmlu_complete and "nf4base" in mmlu_complete:
        contrasts.append(["qlora_minus_nf4base",mmlu_complete["qlora"]-mmlu_complete["nf4base"]])
    if "nf4base" in mmlu_complete and "base" in mmlu_complete:
        contrasts.append(["nf4base_minus_fp16base",mmlu_complete["nf4base"]-mmlu_complete["base"]])
    if contrasts:
        with (out/"mmlu_differences.csv").open("w") as f:
            w=csv.writer(f)
            w.writerow(["contrast","accuracy_difference"])
            w.writerows(contrasts)
    shared = set.intersection(*(set(v) for v in examples.values())) if len(examples)==4 else set()
    sample = {m:rs[min(shared)] for m,rs in examples.items()} if shared else {}
    for r in sample.values():
        r["reason"] = ("Missing #### numeric answer" if r["parsed"] is None else
                       f"Parsed {r['parsed']!r}, gold {r['gold']!r}: " + ("match" if r["correct"] else "mismatch"))
    (out/"example.json").write_text(json.dumps(sample,indent=2))
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="740" height="230"><rect width="100%" height="100%" fill="white"/><g font-family="Arial" font-size="16"><text x="18" y="30">GSM8K test accuracy (2-seed mean) and training peak memory</text>']
    for j,(m,a) in enumerate(plot.items()):
        y=78+j*54
        svg.append(f'<text x="18" y="{y}">{m.upper()}</text><text x="120" y="{y}">{escape(format(a,".1%") if a is not None else "Pending")}</text>')
        if a is not None:
            svg.append(f'<rect x="205" y="{y-14}" width="{160*a}" height="15" fill="#36715a"/>')
        svg.append(f'<rect x="400" y="{y-14}" width="{20*peak[m]}" height="15" fill="#557aab"/><text x="630" y="{y}">{peak[m]} GB</text>')
    (out/"accuracy-memory.svg").write_text("".join(svg)+"</g></svg>")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    report(p.parse_args().output)
