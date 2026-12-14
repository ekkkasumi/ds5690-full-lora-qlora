"""Supplementary analyses from the saved per-question outputs (CPU only, no inference).

Usage:  python extra_analysis.py results/evaluation

Reads  gsm-<method>-<seed>.jsonl and mmlu-<method>-<seed>.jsonl
Writes gsm8k_terminated_accuracy.csv, gsm8k_seed_agreement.csv, mmlu_letter_bias.csv
into the same directory.

Analyses
1. GSM8K accuracy overall vs. among problems whose generation ended before the
   512-token cap (runaway generations are never correct under either scoring rule).
2. Per-question agreement between the two seeds of each method (how much the set
   of solved problems changes from seed to seed).
3. MMLU answer-letter distribution, and a post-hoc letter-prior correction: subtract
   each model's mean per-letter log-probability (over the 285 items, no labels used)
   before taking the argmax. Exploratory; not part of the pre-planned analysis.
"""

import csv
import json
import statistics as st
import sys
from collections import Counter
from pathlib import Path

LETTERS = "ABCD"
METHODS = ("full", "lora", "qlora")
SEEDS = (0, 1)


def load(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def pct(x):
    return round(100 * x, 2)


def gsm_analyses(d):
    runs = {(m, s): sorted(load(d / f"gsm-{m}-{s}.jsonl"), key=lambda r: r["id"])
            for m in METHODS for s in SEEDS}
    ref = runs[("full", 0)]
    for key, rows in runs.items():
        assert [r["id"] for r in rows] == [r["id"] for r in ref], key
        assert [r["gold"] for r in rows] == [r["gold"] for r in ref], key

    term_rows, agree_rows = [], []
    for m in METHODS:
        overall, term = [], []
        for s in SEEDS:
            rows = runs[(m, s)]
            kept = [r for r in rows if not r["hit_cap"]]
            a = sum(r["correct"] for r in rows) / len(rows)
            t = sum(r["correct"] for r in kept) / len(kept)
            overall.append(a)
            term.append(t)
            term_rows.append(dict(method=m, seed=s, n=len(rows), hit_cap=len(rows) - len(kept),
                                  acc_all=pct(a), acc_terminated=pct(t),
                                  correct_among_capped=sum(r["correct"] for r in rows if r["hit_cap"])))
        term_rows.append(dict(method=m, seed="mean", n=len(ref), hit_cap="",
                              acc_all=pct(st.mean(overall)), acc_terminated=pct(st.mean(term)),
                              correct_among_capped=""))
        a, b = [r["correct"] for r in runs[(m, 0)]], [r["correct"] for r in runs[(m, 1)]]
        agree_rows.append(dict(method=m, n=len(a),
                               correct_both_seeds=sum(x and y for x, y in zip(a, b)),
                               correct_either_seed=sum(x or y for x, y in zip(a, b)),
                               seeds_disagree=sum(x != y for x, y in zip(a, b)),
                               correct_seed0=sum(a), correct_seed1=sum(b)))
    return term_rows, agree_rows


def mmlu_analysis(d):
    names = [("base", "base"), ("nf4base", "nf4base")] + [(m, s) for m in METHODS for s in SEEDS]
    out, acc = [], {}
    for m, s in names:
        rows = sorted(load(d / f"mmlu-{m}-{s}.jsonl"), key=lambda r: r["id"])
        n = len(rows)
        prior = [st.mean(r["scores"][i] for r in rows) for i in range(4)]

        def pick(r, adj):
            sc = [r["scores"][i] - adj[i] for i in range(4)]
            return LETTERS[max(range(4), key=lambda i: sc[i])]

        raw = [pick(r, [0, 0, 0, 0]) for r in rows]
        cor = [pick(r, prior) for r in rows]
        gold = [r["gold"] for r in rows]
        dist = Counter(raw)
        a = sum(p == g for p, g in zip(raw, gold)) / n
        c = sum(p == g for p, g in zip(cor, gold)) / n
        acc[(m, s)] = (a, c)
        out.append(dict(model=m, seed=s, n=n,
                        pred_A_pct=pct(dist["A"] / n), pred_B_pct=pct(dist["B"] / n),
                        pred_C_pct=pct(dist["C"] / n), pred_D_pct=pct(dist["D"] / n),
                        gold_A_pct=pct(sum(g == "A" for g in gold) / n),
                        acc_raw=pct(a), acc_letter_corrected=pct(c)))
    # contrasts (two-seed means for tuned models)
    def mean(m, j):
        return st.mean(acc[(m, s)][j] for s in SEEDS)
    contrasts = []
    for j, label in ((0, "raw"), (1, "letter_corrected")):
        base, nf4 = acc[("base", "base")][j], acc[("nf4base", "nf4base")][j]
        contrasts.append(dict(model="CONTRAST " + label, seed="",
                              n="", pred_A_pct="", pred_B_pct="", pred_C_pct="", pred_D_pct="",
                              gold_A_pct="",
                              acc_raw=(f"full-base {pct(mean('full', j) - base):+.2f}; "
                                       f"lora-base {pct(mean('lora', j) - base):+.2f}; "
                                       f"qlora-nf4 {pct(mean('qlora', j) - nf4):+.2f}; "
                                       f"nf4-base {pct(nf4 - base):+.2f}") if j == 0 else "",
                              acc_letter_corrected=(f"full-base {pct(mean('full', j) - base):+.2f}; "
                                                    f"lora-base {pct(mean('lora', j) - base):+.2f}; "
                                                    f"qlora-nf4 {pct(mean('qlora', j) - nf4):+.2f}; "
                                                    f"nf4-base {pct(nf4 - base):+.2f}") if j == 1 else ""))
    return out + contrasts


def write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("wrote", path)


if __name__ == "__main__":
    d = Path(sys.argv[1])
    term, agree = gsm_analyses(d)
    write(d / "gsm8k_terminated_accuracy.csv", term)
    write(d / "gsm8k_seed_agreement.csv", agree)
    write(d / "mmlu_letter_bias.csv", mmlu_analysis(d))
