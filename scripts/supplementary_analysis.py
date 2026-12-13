"""Supplementary analysis of the frozen evaluation outputs (CPU only, no inference).

Reads the per-question JSONL files written by eval/run.py and produces:
  results/evaluation/gsm8k_scoring_sensitivity.csv
      GSM8K accuracy under (a) the frozen first-answer parser used by eval/run.py and
      (b) the official GSM8K rule from openai/grade-school-math (first "#### " number,
      commas removed, exact string match with the gold answer extracted the same way).
  results/evaluation/paired_bootstrap_ci.csv
      Paired question-level bootstrap 95% intervals for the main contrasts.
      Tuned methods are averaged over their two training seeds per question;
      seed-to-seed variance is NOT included in these intervals.

Usage: python scripts/supplementary_analysis.py results/evaluation
"""

import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

RUNS = Path(sys.argv[1] if len(sys.argv) > 1 else "results/evaluation")
OFFICIAL = re.compile(r"#### (\-?[0-9\.\,]+)")  # openai/grade-school-math dataset.py
B, SEED = 10_000, 0


def rows(name):
    return {r["id"]: r for r in map(json.loads, (RUNS / f"{name}.jsonl").read_text().splitlines())}


def official_correct(r):
    m = OFFICIAL.search(r["raw"])
    return m is not None and m.group(1).strip().replace(",", "") == r["gold"]


gsm_runs = [("base", "base"), ("full", "0"), ("full", "1"), ("lora", "0"), ("lora", "1"), ("qlora", "0"), ("qlora", "1")]
gsm, gsm_off = {}, {}
with (RUNS / "gsm8k_scoring_sensitivity.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["method", "seed", "n", "correct_frozen_parser", "acc_frozen_parser", "correct_official_rule",
                "acc_official_rule", "no_answer_frozen_parser", "no_official_answer", "hit_512_token_cap",
                "answers_from_explicit_phrase_fallback"])
    for method, seed in gsm_runs:
        rs = rows(f"gsm-{method}-{seed}")
        ids = sorted(rs)
        assert ids == list(range(1319))
        v2 = np.array([rs[i]["correct"] for i in ids], float)
        off = np.array([official_correct(rs[i]) for i in ids], float)
        gsm.setdefault(method, []).append(v2)
        gsm_off.setdefault(method, []).append(off)
        w.writerow([method, seed, len(ids), int(v2.sum()), f"{v2.mean():.4f}", int(off.sum()), f"{off.mean():.4f}",
                    sum(rs[i]["parsed"] is None for i in ids),
                    sum(OFFICIAL.search(rs[i]["raw"]) is None for i in ids),
                    sum(rs[i]["hit_cap"] for i in ids),
                    sum(rs[i]["parse_source"] == "explicit_final_answer" for i in ids)])

mmlu = {}
order = None
for method, seeds in [("base", ["base"]), ("nf4base", ["nf4base"]), ("full", ["0", "1"]), ("lora", ["0", "1"]), ("qlora", ["0", "1"])]:
    for seed in seeds:
        rs = rows(f"mmlu-{method}-{seed}")
        order = order or sorted(rs)
        assert sorted(rs) == order
        mmlu.setdefault(method, []).append(np.array([rs[i]["correct"] for i in order], float))

per_q = lambda d: {m: np.mean(v, axis=0) for m, v in d.items()}
G, GO, M = per_q(gsm), per_q(gsm_off), per_q(mmlu)
rng = np.random.default_rng(SEED)
idx = {n: rng.integers(0, n, size=(B, n)) for n in (1319, len(order))}


def ci(a, b):
    d = a - b
    boots = d[idx[len(d)]].mean(axis=1)
    return 100 * d.mean(), 100 * np.percentile(boots, 2.5), 100 * np.percentile(boots, 97.5)


contrasts = [
    ("GSM8K", "official rule", "full - lora", GO["full"], GO["lora"]),
    ("GSM8K", "official rule", "full - qlora", GO["full"], GO["qlora"]),
    ("GSM8K", "official rule", "lora - qlora", GO["lora"], GO["qlora"]),
    ("GSM8K", "official rule", "full - fp16 base", GO["full"], GO["base"]),
    ("GSM8K", "frozen parser", "full - fp16 base", G["full"], G["base"]),
    ("GSM8K", "frozen parser", "lora - fp16 base", G["lora"], G["base"]),
    ("GSM8K", "frozen parser", "qlora - fp16 base", G["qlora"], G["base"]),
    ("MMLU-285", "letter likelihood", "full - fp16 base", M["full"], M["base"]),
    ("MMLU-285", "letter likelihood", "lora - fp16 base", M["lora"], M["base"]),
    ("MMLU-285", "letter likelihood", "qlora - nf4 base", M["qlora"], M["nf4base"]),
    ("MMLU-285", "letter likelihood", "nf4 base - fp16 base", M["nf4base"], M["base"]),
    ("MMLU-285", "letter likelihood", "lora - full", M["lora"], M["full"]),
]
with (RUNS / "paired_bootstrap_ci.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["benchmark", "scoring", "contrast", "difference_pp", "ci95_low_pp", "ci95_high_pp", "n_items", "bootstrap_resamples", "rng_seed"])
    for bench, scoring, name, a, b in contrasts:
        d, lo, hi = ci(a, b)
        w.writerow([bench, scoring, name, f"{d:+.2f}", f"{lo:+.2f}", f"{hi:+.2f}", len(a), B, SEED])
print((RUNS / "gsm8k_scoring_sensitivity.csv").read_text())
print((RUNS / "paired_bootstrap_ci.csv").read_text())
