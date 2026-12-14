# Full fine-tuning vs. LoRA vs. QLoRA on GSM8K (Qwen2.5-0.5B)

Final project for DS 5690 *Generative AI Models in Theory and Practice* (Vanderbilt, Fall 2026).
**Team:** Josh Giobbi, Qinxia Wang
**Video:** TODO (add link)

## Key findings

- **We cannot separate the three methods on task accuracy.** On all 1,319 GSM8K test problems, the two-seed means are Full **36.20%**, LoRA **35.22%**, and QLoRA **34.38%**. Every pairwise difference is under 2 points and every 95% interval includes zero (Table 4). The nominal ordering (Full > LoRA > QLoRA) is the same in both seeds, but the two seeds of a single method disagree on 195–263 individual problems, far more than the 11–24-problem gaps between methods (Table 5). We therefore treat the ordering as suggestive, not established.
- **Memory differs a lot.** Training peak GPU memory was 10.6 GB for Full, 4.4 GB for LoRA, and 3.1 GB for QLoRA. LoRA matched Full's accuracy (within noise) using about 40% of Full's peak memory and 1.8% of its trainable parameters.
- **On a 285-question MMLU sample, every tuned model scored below its matching base.** Only Full's drop (−5.4 points) has an interval that excludes zero. Most of QLoRA's raw gap to the FP16 base (−9.3 points) is already present in the untuned NF4 base (−5.6 points), so it reflects 4-bit quantization more than fine-tuning. A post-hoc correction for answer-letter bias shrinks every drop but keeps the same ordering (Table 6).
- **Validation loss did not predict test accuracy differences.** LoRA's validation loss was equal to or slightly below Full's, yet Full's accuracy was nominally higher. Both differences are tiny.
- **Fine-tuning did not clearly beat good prompting.** The Qwen2.5 report gives about 41.6% for the untuned 0.5B model on GSM8K with 4-shot prompting. Our tuned models score 34–36% under a different protocol (zero-shot, our prompt, greedy decoding), so the numbers are not directly comparable, but we make no claim that fine-tuning improved on the base model's ability.

---

## 1. Problem and purpose

**Question.** For a small language model adapted to grade-school math word problems, how do full fine-tuning, LoRA, and QLoRA compare on three dimensions?
- Task accuracy (GSM8K).
- Retention of general knowledge (an MMLU proxy).
- Training cost: memory, trainable parameters, and time.

**Why it matters.** Parameter-efficient methods are widely used because they cut memory and storage. Whether they cost task accuracy, or protect general capabilities, depends on the model and task. We measure all three outcomes under identical data, prompts, training budget, and seeds.

**Background.**
- Full fine-tuning updates every weight.
- **LoRA** (Hu et al., 2021) freezes the pretrained weights and learns low-rank update matrices.
- **QLoRA** (Dettmers et al., 2023) trains the same adapters on a frozen 4-bit NF4-quantized base, with double quantization, to reduce memory further.
- **GSM8K** (Cobbe et al., 2021) contains multi-step arithmetic word problems with a final `#### <number>` answer.
- **MMLU** (Hendrycks et al., 2021) is a 57-subject multiple-choice knowledge benchmark. We use it as a proxy for capabilities that math fine-tuning might erode.
- Biderman et al. (2024) report that LoRA tends to "learn less and forget less" than full fine-tuning. We test whether a similar pattern appears at 0.5B scale.

**Course connection.** This project applies the Module 2 material: training and supervised fine-tuning (weeks 7–8) and parameter-efficient fine-tuning (week 9). It also exercises the course goal of evaluating what evidence does and does not show.

## 2. Methods

### Model and data

| | |
|---|---|
| Base model | `Qwen/Qwen2.5-0.5B` (base, not instruct), 494M parameters, revision `060db6499f32faf8b98477b0a26969ef7d8b9987` |
| Task data | GSM8K (`openai/gsm8k`, config `main`) |
| Splits | 6,973 train / 500 validation (both from the official train set, fixed seed, saved in `splits.json`) / 1,319 official test |
| Test set | Not used for training, model selection, or choosing any evaluation setting |

### Three training conditions (identical data, prompt, schedule, and seeds)

| Condition | What is trained | Trainable params |
|---|---|---|
| **Full** | All weights | 494.0M (100%) |
| **LoRA** | Rank-16 adapters (alpha 32, dropout 0.05) on q, k, v, o, gate, up, down | 8.8M (≈1.8%) |
| **QLoRA** | The same adapters on a 4-bit NF4 base (double quantization, fp16 compute) | 8.8M (≈1.8%) |

**Shared training setup**
- **Prompt:** `Question: {question}\nAnswer: ` followed by the worked solution and an end-of-text token. Loss is computed on answer tokens only.
- **Schedule:** 2 epochs, effective batch 32 (2 × 16 accumulation steps), 436 optimizer steps.
- **Optimizer:** AdamW (weight decay 0), cosine schedule with 3% warmup, gradient clipping at 1.0.
- **Precision:** fp16 mixed precision with fp32 master weights (T4 GPUs lack bf16), gradient checkpointing, max length 512.
- **Learning rates:** 1e-5 (Full) and 2e-4 (LoRA, QLoRA). These are common defaults and were **not tuned**.
- **Seeds:** 0 and 1 per condition. The seed controls data order and adapter initialization; the data splits are fixed and shared.
- **Hardware:** one Colab T4.
- **Checkpoints:** the final epoch is evaluated (not the best epoch). LoRA and QLoRA save adapters only; Full saves fp16 weights.
- **One interruption:** the first QLoRA seed-0 run was cut off by a Colab disconnect. It was rerun from scratch with identical settings, and the reported numbers come from the clean rerun.
- **Code:** `train.py` handles all three methods (`--method full|lora|qlora`), logs parameter counts, peak GPU memory, wall time and per-epoch validation loss to `metrics.json`, and skips runs that already have a `metrics.json`.

## 3. Evaluation

Evaluation was designed and run by Qinxia. The test set was used only here.

| Model evaluated | How it is loaded |
|---|---|
| FP16 base (reference) | `Qwen2.5-0.5B` in fp16, no adapter |
| NF4 base (MMLU control only) | Same NF4 + double-quant config as QLoRA training, no adapter |
| Full | Saved fp16 checkpoint |
| LoRA | FP16 base + adapter (unmerged) |
| QLoRA | NF4 base (config identical to `train.py`) + adapter |

**GSM8K (task accuracy).**
- All 1,319 test problems, using the training prompt, greedy decoding, and stopping at end-of-text.
- Batch 16 with left padding and an attention mask; the KV cache is enabled and only newly generated tokens are decoded.
- **Length cap = 512 new tokens, fixed before testing.** It was set from the 500 validation answers: the longest gold solution plus end-of-text is 349 tokens, 8 exceed 256, and none exceeds 512. The same cap applies to every model.
- **Scoring rule 1 (pre-planned primary): the official GSM8K rule** from `openai/grade-school-math`. Take the number after the first `#### `, remove commas, and require an exact string match with the gold answer.
- **Scoring rule 2 (frozen harness parser).** Defined after a 12-question validation smoke run and before any test predictions were read (`eval/gsm8k_parser.py`). It ignores any self-generated "Question:" that follows the answer, takes the last line-initial `####` before that point, and otherwise accepts an explicit "The answer is N" / "Final answer: N".
- Under both rules, a missing answer counts as wrong and is reported separately.
- The two rules give **identical scores for all six fine-tuned runs.** They differ only for the untuned base model, which almost never writes `####` (Section 4.1).

**MMLU-285 (retention proxy).**
- A fixed sample of 5 test questions from each of the 57 subjects (285 total), drawn from `cais/mmlu` (`all`, revision `c30699e8356da336a370243923dbaf21066bb9fe`) with `random.Random(5690)`.
- The sampled IDs are saved in every run manifest.
- Zero-shot prompt: question, then options `A.`–`D.`, then `Answer:`. Prediction is the highest next-token log-probability among ` A`, ` B`, ` C`, ` D`. Each candidate was verified to be a single token for every item.
- This is **not** a full-dataset or five-shot MMLU score.

**Comparisons and why.**
- Full and LoRA are compared with the FP16 base.
- QLoRA is compared with the **NF4 base**, because QLoRA's frozen base is itself 4-bit. Comparing QLoRA to FP16 would mix quantization loss with fine-tuning effects.
- NF4 base − FP16 base isolates the quantization-only shift.
- Training-time costs come from `train.py`'s logs:
  - Peak memory is `torch.cuda.max_memory_allocated`, in GB = 10⁹ bytes.
  - Wall time is from shared Colab sessions and is descriptive only.

**Pre-planned vs. exploratory analyses.** The official scoring rule, the parser, and the 512-token cap were fixed before test predictions were read. The bootstrap intervals (Table 4) and three further analyses were produced afterward from the saved per-question outputs, so treat them as supplementary: accuracy among problems that terminated (Table 5a), seed-to-seed agreement (Table 5b), and the answer-letter correction for MMLU (Table 6). The last three are exploratory (`scripts/extra_analysis.py`, CPU only).

**Fairness and integrity controls.**
- Same prompts, decoding, cap, batch size, and question IDs for every model.
- The test set was never used to choose settings.
- Every run writes a manifest with the base, dataset, and checkpoint revisions, the IDs, and the cap.
- All 15 test runs completed (attempt log, exit code 0).
- The question text and gold answer of every GSM8K test item match the official `test.jsonl`.
- Independent recheck: all GSM8K scores were recomputed from the saved raw outputs with both scoring rules and match Table 1 exactly.

**Environment.** Pinned to the training-time library versions: `transformers==5.27.0`, `peft==0.22.0`, `bitsandbytes==0.51.0`, `datasets==5.2.0`, `accelerate==1.16.0`. The pin matters for correctness:
- Transformers 4.57 misreads the Full checkpoint's `rope_parameters` and silently uses a RoPE base of 10,000 instead of 1,000,000, which affects only Full.
- The evaluator therefore asserts RoPE θ = 1e6 after loading every model.

The notebook's preflight cell (output saved in `notebooks/DS5690_Evaluation_v2.ipynb`) recorded PyTorch 2.14.1+cu130 (CUDA 13.0) on a Tesla T4 with those package versions, and passed a GPU NF4 `Linear4bit` forward pass before any evaluation ran.

## 4. Results

### 4.1 GSM8K test accuracy (1,319 problems)

**Table 1.** Accuracy per seed and two-seed mean. The official rule and the frozen parser give identical numbers for every fine-tuned run.

| Model | Seed 0 | Seed 1 | Mean | No `####` answer (s0 / s1) | Hit 512-token cap (s0 / s1) |
|---|---:|---:|---:|---:|---:|
| Full | 35.71% (471) | 36.69% (484) | **36.20%** | 15 / 19 | 15 / 19 |
| LoRA | 34.80% (459) | 35.63% (470) | **35.22%** | 27 / 37 | 27 / 36 |
| QLoRA | 34.12% (450) | 34.65% (457) | **34.38%** | 39 / 26 | 40 / 26 |

**The untuned FP16 base gets 0.00% under the official rule and 22.37% under the frozen parser.**
- Official rule: 0/1,319. Only 1 of its 1,319 outputs contains `#### `.
- Frozen parser: 295/1,319, all via its "The answer is N" phrasing.
- It also ran to the 512-token cap on 1,079 problems, because it keeps generating new questions instead of stopping.

The base's number therefore mostly measures answer *format*, not math ability, and we do not use it to quantify fine-tuning gains. Details are in `results/evaluation/gsm8k_scoring_sensitivity.csv`.

### 4.2 MMLU-285 retention proxy

**Table 2.** Accuracy on the fixed 285-question sample.

| Model | Seed 0 | Seed 1 | Mean |
|---|---:|---:|---:|
| FP16 base | — | — | 51.23% (146) |
| NF4 base | — | — | 45.61% (130) |
| Full | 45.61% (130) | 45.96% (131) | 45.79% |
| LoRA | 48.42% (138) | 49.47% (141) | 48.95% |
| QLoRA | 42.11% (120) | 41.75% (119) | 41.93% |

### 4.3 Training cost (from training logs)

**Table 3.** Means over seeds 0 and 1. Per-run values are in `results/training_summary.csv`.

| Method | Trainable params | Peak GPU memory (GB) | Train time (min) | Val loss ep1 | Val loss ep2 |
|---|---:|---:|---:|---:|---:|
| Full | 494.0M | 10.6 | 30.6 | 0.4248 | 0.4323 |
| LoRA | 8.8M | 4.4 | 53.2 | 0.4220 | 0.4241 |
| QLoRA | 8.8M | 3.1 | 71.3 | 0.4451 | 0.4430 |

Validation loss rises from epoch 1 to epoch 2 for Full in both seeds (+0.009, +0.006), barely moves for LoRA (+0.003, +0.002), and does not rise for QLoRA.

### 4.4 How large are the differences? (paired bootstrap)

**Table 4.** Question-level paired bootstrap: 10,000 resamples, tuned models averaged over seeds. These intervals capture test-sample uncertainty only. They treat each trained model as fixed, so they understate training-run variance (see Table 5).

| Benchmark | Contrast | Difference | 95% interval |
|---|---|---:|---|
| GSM8K | Full − LoRA | +0.99 | [−0.83, +2.81] |
| GSM8K | Full − QLoRA | +1.82 | [−0.19, +3.83] |
| GSM8K | LoRA − QLoRA | +0.83 | [−1.18, +2.81] |
| MMLU-285 | Full − FP16 base | −5.44 | [−10.18, −0.88] |
| MMLU-285 | LoRA − FP16 base | −2.28 | [−5.61, +0.88] |
| MMLU-285 | QLoRA − NF4 base | −3.68 | [−8.25, +0.88] |
| MMLU-285 | NF4 base − FP16 base | −5.61 | [−10.88, −0.35] |
| MMLU-285 | LoRA − Full | +3.16 | [−0.53, +6.84] |

All numbers are in percentage points. The full table is in `results/evaluation/paired_bootstrap_ci.csv`, produced by `scripts/supplementary_analysis.py` from the committed outputs (CPU only, no inference).

### 4.5 Additional analyses (exploratory, from saved outputs)

**Table 5a. GSM8K accuracy overall vs. among problems that finished before the 512-token cap.** None of the runaway generations was correct (0 of 163 across the six runs), so excluding them only changes the denominator.

| Method | Overall (mean) | Among terminated (mean) | Capped problems (s0 / s1) |
|---|---:|---:|---:|
| Full | 36.20% | 36.68% | 15 / 19 |
| LoRA | 35.22% | 36.08% | 27 / 36 |
| QLoRA | 34.38% | 35.26% | 40 / 26 |

Part of the gap between methods comes from runaway generation (LoRA and QLoRA fail to stop more often), not from the reasoning itself. The ordering is unchanged.

**Table 5b. Per-question agreement between the two seeds of each method.**

| Method | Correct in both seeds | Correct in either seed | Seeds disagree | Correct, seed 0 / seed 1 |
|---|---:|---:|---:|---:|
| Full | 346 | 609 | 263 | 471 / 484 |
| LoRA | 362 | 567 | 205 | 459 / 470 |
| QLoRA | 356 | 551 | 195 | 450 / 457 |

Two training seeds of the same method disagree on 15–20% of the problems, even though their totals differ by only 7–13 problems. The accuracy gaps between methods (11–24 problems, using two-seed means) are much smaller than this seed-to-seed churn, which is why we do not claim a ranking.

**Table 6. MMLU answer-letter bias and a post-hoc correction.** Gold answers are "A" on 22.5% of the sample. "Corrected" subtracts each model's mean per-letter log-probability (over the 285 items, no labels used) before choosing the letter.

| Model | Picks "A" (s0 / s1) | Raw accuracy (mean) | Letter-corrected accuracy (mean) |
|---|---:|---:|---:|
| FP16 base | 19.6% | 51.23% | 51.23% |
| NF4 base | 14.4% | 45.61% | 46.32% |
| Full | 33.7% / 35.1% | 45.79% | 47.37% |
| LoRA | 27.4% / 21.4% | 48.95% | 50.35% |
| QLoRA | 31.9% / 26.3% | 41.93% | 44.56% |

Change versus the matching base (raw → corrected): Full −5.44 → −3.86; LoRA −2.28 → −0.88; QLoRA vs. NF4 −3.68 → −1.75; NF4 vs. FP16 −5.61 → −4.91. All tuned models over-pick "A" relative to the base, so part of every drop reflects letter preference and not lost knowledge. The ordering (Full worst, LoRA best, QLoRA between) is unchanged. This correction is post hoc, on 285 items, and no interval is attached to it. Per-run values are in `results/evaluation/mmlu_letter_bias.csv`.

### 4.6 Figures

![Accuracy, training memory and training time](results/figures/figure_task_cost.png)
*GSM8K two-seed mean accuracy beside training peak memory and training wall time. Memory and time come from training logs, not inference.*

![MMLU with matching controls](results/figures/figure_mmlu_controls.png)
*MMLU-285: each tuned model next to its matching base. FP16 base is the control for Full and LoRA; NF4 base is the control for QLoRA.*

![Validation loss](results/figures/figure_validation_loss.png)
*Validation loss by epoch (two-seed mean, band = seed range). The y-axis is truncated to 0.42–0.45, so the gaps look larger than they are. Validation loss is not test accuracy.*

### 4.7 One real test problem, four models

GSM8K test item 0, seed-0 checkpoints, raw outputs as generated:

> Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends every day with four. She sells the remainder at the farmers' market daily for \$2 per fresh duck egg. How much in dollars does she make every day at the farmers' market? **Gold: 18**

| Model | Output (abridged where marked) | Verdict |
|---|---|---|
| FP16 base | `16 eggs / day / person * 2 eggs / muffin * 4 muffins / day = 128 muffins / day. … Janet makes $256 / day at the farmers' market. The answer is 256.` *[then writes a new "Question: …" and continues to the 512-token cap]* | ✗ No `####`, so wrong under the official rule. The frozen parser reads 256 ≠ 18, also wrong. |
| Full | `She makes $3 + $4 = $<<3+4=7>>7 per day from her breakfast and baking. … She makes $3 + $7 + $32 = $<<3+7+32=42>>42 every day at the farmers' market. #### 42` | ✗ Treats egg counts as dollars. 42 ≠ 18 |
| LoRA | `3 eggs + 4 eggs = <<3+4=7>>7 eggs … 16 eggs - 7 eggs = <<16-7=9>>9 eggs … 9 eggs * $2/egg = $<<9*2=18>>18 #### 18` | ✓ 18 = 18 |
| QLoRA | `… 16 eggs - 7 eggs = <<16-7=9>>9 eggs left. She sells 9 eggs / 2 eggs per duck = <<9/2=4.5>>4.5 ducks. … #### 9` | ✗ Correct first two steps, then divides by an invented quantity. 9 ≠ 18 |

The example shows the two behaviors that drive the base-model result: no `####` format, and runaway generation. One item is an illustration, not evidence of a method difference. Full raw outputs for every item are in `results/evaluation/gsm-*-*.jsonl`.

## 5. Discussion

**Does LoRA's matching validation loss translate into matching test accuracy?** Yes, within our resolution.
- LoRA and Full differ by 0.99 points on GSM8K, with interval [−0.83, +2.81].
- QLoRA's slightly higher validation loss (+0.02) goes with a nominally lower accuracy, but that gap is not distinguishable from zero either.
- At this scale and training budget, the choice of method mattered much less for task accuracy than for memory.

**How much weight can the accuracy ordering bear?** Little. Full ≥ LoRA ≥ QLoRA holds in both seeds, and excluding runaway generations shrinks the gaps slightly (Full − LoRA from 0.99 to 0.60 points). But each method's two seeds disagree on 195–263 individual problems (Table 5b), and our bootstrap intervals do not include that training variance. With two seeds we cannot tell a small real effect from run-to-run noise.

**Why did accuracy not improve more?** The untuned model's 4-shot GSM8K score in the Qwen2.5 report (about 41.6%) is higher than our fine-tuned scores. The protocols differ, so this is not a clean comparison, but it suggests that supervised fine-tuning on 7k terse GSM8K solutions mainly taught the answer *format* (`####`, stopping at end-of-text) and did not add much math ability. Qwen models were also likely exposed to math data during pretraining. We did not test this directly (see Next steps).

**Cost trade-off.**
- Memory fell from 10.6 GB to 4.4 GB to 3.1 GB.
- Wall time did not improve: PEFT runs were slower (53 and 71 minutes vs 31). Plausible causes are adapter overhead, NF4 dequantization, and Colab GPU variability. We did not profile, so these remain hypotheses.
- Evaluation showed the same ordering: about 15, 32, and 43 minutes per GSM8K pass. This is also descriptive only.

**Retention.**
- Every tuned model lost MMLU accuracy relative to its matching base. Full lost the most (−5.44; the only interval that excludes zero), and LoRA the least (−2.28).
- This ordering is consistent with "LoRA learns less and forgets less," but the LoRA-vs-Full gap (+3.16, [−0.53, +6.84]) is not conclusive on 285 questions.
- The NF4 control changes the QLoRA story: the untuned 4-bit base already loses 5.61 points. QLoRA's additional loss from fine-tuning (−3.68) is of the same order as LoRA's (−2.28) and not distinguishable from zero.
- **Letter-preference caveat.** All tuned models pick "A" more often than the base (Full 34–35% of questions, vs. 22.5% correct and 19.6% for the FP16 base; QLoRA and LoRA seed 0 also over-pick it). After a post-hoc correction for per-letter preference, the drops shrink (Full −3.86, LoRA −0.88, QLoRA −1.75 vs. NF4) and the ordering is unchanged (Table 6). Part of the raw drop is therefore answer-letter bias, not lost knowledge, but we cannot say how much.

**Full fine-tuning's epoch-2 validation-loss rise** is consistent with mild overfitting. However, we evaluated only final-epoch checkpoints, so we cannot tell whether it cost test accuracy or retention.

## 6. Conclusions, limitations and future work

**Conclusions.**
- Under identical data, prompts, budget and seeds, Full fine-tuning, LoRA and QLoRA reached similar GSM8K accuracy (34–36%) on a 0.5B model. We could not establish a ranking.
- The methods differ clearly in cost: LoRA used about 40% of Full's training memory and QLoRA about 30%, with 1.8% of the trainable parameters. They did not save wall-clock time on our hardware.
- Math fine-tuning was associated with a small loss on a general-knowledge proxy. It was largest for Full and smallest for LoRA, and for QLoRA much of the gap came from 4-bit quantization itself. These retention differences are suggestive, not conclusive.
- For the course: the project shows why evaluation design matters. The untuned base scored 0% or 22% depending on scoring rule, validation loss did not track test accuracy, and a letter-preference artifact affected a multiple-choice proxy.

**Limitations (claim boundaries).**
- One 0.5B base model, one task, two seeds per method, and untuned learning rates. A different learning rate could change the ranking, and results may not transfer to larger models.
- GSM8K differences between methods are within sampling and seed noise. We do not claim a ranking.
- The FP16-base GSM8K reference depends almost entirely on answer format and on the scoring rule (0% vs 22%). It is not an estimate of the base model's math ability.
- MMLU-285 is a small, zero-shot, letter-likelihood proxy (±≈5-point intervals), not full MMLU. The letter-bias correction is post hoc and has no interval.
- Memory and time are training-time measurements. Time comes from shared Colab sessions (the same method varied by up to about 15% between seeds), and inference memory was not measured.
- Qwen base models were likely exposed to math data in pretraining. That could compress the differences between methods.

**Next steps.**
1. **Enlarge the MMLU sample**, e.g. 20 per subject (1,140 items, a new versioned run), to resolve whether LoRA and QLoRA lose any retention. At the observed throughput (about 0.6 min per 285 questions on a T4), this costs roughly 20 GPU-minutes.
2. **Make the base reference meaningful** with a few-shot prompt that demonstrates the `#### answer` format, scored by the official rule, so it can be compared with the Qwen report's 4-shot number.
3. **Add seeds and a small learning-rate sweep per method** to separate method effects from tuning effects and to estimate training variance directly.
4. **Evaluate epoch-1 checkpoints** (requires saving them) to test the overfitting hypothesis directly.
5. **Measure inference memory and latency, and profile training,** on a dedicated GPU.
6. **Repeat at 1.5B–3B** to see whether the accuracy parity holds as capacity grows.

## 7. Repository layout

```
README.md
train.py, splits.json                 training script and fixed data split
notebooks/
  model_training.ipynb                Colab training runs (with outputs)
  DS5690_Evaluation_v2.ipynb          Colab entry point for evaluation (with preflight output)
eval/                                 frozen evaluator that produced every test result
  run.py          load a model, generate/score, append per-question JSONL (resumable)
  suite.py        run all 15 test configurations (MMLU first, then GSM8K)
  gsm8k_parser.py frozen first-answer parser (+ validation-only audit when run as a script)
  report.py       scores.csv, mmlu_differences.csv, example.json
  test_core.py    unit tests (parsing, batching, resume)
eval-smoke/                           validation-gate code used only for the 12-question smoke run
scripts/
  supplementary_analysis.py           official-rule rescoring and bootstrap intervals (CPU)
  extra_analysis.py                   terminated-only accuracy, seed agreement, MMLU letter bias (CPU)
  make_final_figures.py               the three figures in results/figures
results/
  training_summary.csv                per-run training cost and validation loss
  evaluation/
    scores.csv, mmlu_differences.csv              per-run and mean accuracies; MMLU contrasts
    gsm8k_scoring_sensitivity.csv                 official rule vs frozen parser, per run
    paired_bootstrap_ci.csv                       Table 4
    gsm8k_terminated_accuracy.csv                 Table 5a
    gsm8k_seed_agreement.csv                      Table 5b
    mmlu_letter_bias.csv                          Table 6
    gsm-<method>-<seed>.jsonl / .json             per-question GSM8K outputs and run manifests
    mmlu-<method>-<seed>.jsonl / .json            per-question MMLU scores and run manifests
    attempts.jsonl                                command, exit code and duration of each test run
    length.json                                   validation answer lengths behind the 512-token cap
    example.json                                  the worked example in Section 4.7
    smoke/                                        validation smoke rows, manifests and attempts
  figures/                            figure_task_cost, figure_mmlu_controls, figure_validation_loss (.png/.svg)
```

Checkpoints (about 1 GB each for Full) are not stored here because of their size.

## 8. Setup and reproduction

**Training** (Colab T4; set `--root` to your Drive folder):
```bash
pip install -U transformers datasets peft bitsandbytes accelerate   # training used transformers 5.27.0, peft 0.22.0
python train.py --method full  --seed 0 --bs 2 --accum 16 --root <DRIVE_ROOT>
python train.py --method lora  --seed 0 --bs 2 --accum 16 --root <DRIVE_ROOT>
python train.py --method qlora --seed 0 --bs 2 --accum 16 --root <DRIVE_ROOT>
# repeat with --seed 1; outputs go to <DRIVE_ROOT>/runs/<method>_lr<lr>_seed<n>/
```

**Evaluation** (CUDA GPU). The simplest path is `notebooks/DS5690_Evaluation_v2.ipynb` in Colab. Point `ROOT` at the folder that contains `runs/` and `splits.json`, and point `OUT` at a separate private folder. The command-line equivalent:
```bash
pip install transformers==5.27.0 peft==0.22.0 bitsandbytes==0.51.0 datasets==5.2.0 accelerate==1.16.0
python -m unittest discover -s eval -v
python eval-smoke/suite.py smoke --root "$PROJECT_ROOT" --out "$OUT" --batch 16   # 12 validation questions x 4 models; writes length.json
python eval/suite.py test  --root "$PROJECT_ROOT" --out "$OUT" --batch 16         # resumable; MMLU first, then GSM8K
python eval/report.py "$OUT/test-v2"
```
On one T4, the full test stage took about 3.5 hours of compute. Interrupted runs resume from the per-question JSONL.

**Analysis only** (no GPU, from the committed outputs):
```bash
pip install numpy matplotlib
python scripts/supplementary_analysis.py results/evaluation   # bootstrap intervals, official-rule rescoring
python scripts/extra_analysis.py results/evaluation           # Tables 5a, 5b, 6
mkdir -p scripts/figure_data && cp results/evaluation/scores.csv results/training_summary.csv scripts/figure_data/
python scripts/make_final_figures.py      # writes scripts/figures/*.png and *.svg
```

## 9. Team contributions

| Person | Contributions |
|---|---|
| Josh Giobbi | Training pipeline (`train.py`), six training runs, parameter/memory/time/validation-loss logging, training sections of this README |
| Qinxia Wang | Evaluation harness and validation gate, GSM8K and MMLU inference for all models including the NF4 control, scoring audit, result tables, figures, evaluation and results sections |
| Both | Project design and discussion; repository and recorded presentation |

**Use of generative AI.** AI assistants (OpenAI Codex and Anthropic Claude) helped write and review evaluation code, analysis scripts and documentation. The reported numbers are derived from the saved outputs and analysis code in this repository, and the team reviewed them.

## 10. Sources and licenses

- Qwen Team. [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) model card; license **Apache-2.0**. Qwen2.5 Technical Report, arXiv:2412.15115 (source of the 4-shot GSM8K figure cited above).
- Cobbe et al. (2021). *Training Verifiers to Solve Math Word Problems*. arXiv:2110.14168. [GSM8K dataset](https://huggingface.co/datasets/openai/gsm8k), license **MIT**. Official scoring rule from [openai/grade-school-math](https://github.com/openai/grade-school-math).
- Hendrycks et al. (2021). *Measuring Massive Multitask Language Understanding*. ICLR 2021. [cais/mmlu](https://huggingface.co/datasets/cais/mmlu), license **MIT**.
- Hu et al. (2021). *LoRA: Low-Rank Adaptation of Large Language Models*. arXiv:2106.09685.
- Dettmers et al. (2023). *QLoRA: Efficient Finetuning of Quantized LLMs*. NeurIPS 2023.
- Biderman et al. (2024). *LoRA Learns Less and Forgets Less*. TMLR. arXiv:2405.09673.
- Libraries: PyTorch, Hugging Face `transformers`, `datasets`, `peft`, `accelerate`, `bitsandbytes`, NumPy, Matplotlib.
