"""Create presentation-ready figures from the copied verified CSVs.

No model loading or training. Keep figure_data/scores.csv and
figure_data/training_summary.csv alongside this script.
"""

import csv
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


OUT = Path(__file__).parent / "figures"
OUT.mkdir(exist_ok=True)
DATA = Path(__file__).parent / "figure_data"
if not DATA.is_dir():  # Also support the flat layout of the Drive handoff folder.
    DATA = Path(__file__).parent
METHODS = ["Full", "LoRA", "QLoRA"]
COLORS = ["#284f70", "#2d806f", "#bb6c35"]

with (DATA / "scores.csv").open(newline="") as file:
    SCORES = list(csv.DictReader(file))
with (DATA / "training_summary.csv").open(newline="") as file:
    TRAINING = list(csv.DictReader(file))


def accuracy(task, method):
    seed = method if method in ("base", "nf4base") else "mean (complete seeds)"
    rows = [r for r in SCORES if r["task"] == task and r["method"] == method and r["seed"] == seed]
    assert len(rows) == 1 and int(rows[0]["evaluated"]) == int(rows[0]["target"])
    return 100 * float(rows[0]["accuracy"])


def training_mean(method, field):
    rows = [r for r in TRAINING if r["method"] == method]
    assert len(rows) == 2
    return sum(float(r[field]) for r in rows) / 2


def one_decimal(value):
    return str(Decimal(str(value)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })


def bars():
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.8), constrained_layout=True)
    values = [
        ([accuracy("gsm", m.lower()) for m in METHODS],
         "GSM8K test exact match", "%", (0, 42)),
        ([training_mean(m.lower(), "peak_GB") for m in METHODS],
         "Training peak GPU memory", "GB", (0, 12.5)),
        ([training_mean(m.lower(), "minutes") for m in METHODS],
         "Training wall time", "minutes", (0, 80)),
    ]
    for ax, (vals, title, unit, ylim) in zip(axes, values):
        xs = np.arange(3)
        ax.bar(xs, vals, width=0.62, color=COLORS)
        ax.set_xticks(xs, METHODS)
        ax.set_ylim(*ylim)
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_ylabel(unit)
        ax.grid(axis="y", color="#e6e9ed", linewidth=0.8)
        ax.set_axisbelow(True)
        for x, v in zip(xs, vals):
            ax.text(x, v + (ylim[1] - ylim[0]) * 0.018, one_decimal(v),
                    ha="center", va="bottom", fontsize=9)
    fig.suptitle("Fine-tuning trade-off on Qwen2.5-0.5B", fontsize=14, fontweight="bold")
    fig.text(0.5, -0.035,
             "Accuracy: mean of two training seeds on 1,319 GSM8K test items. "
             "Memory and time: previous training logs; not inference costs.",
             ha="center", fontsize=8.5, color="#49515a")
    fig.savefig(OUT / "figure_task_cost.svg", bbox_inches="tight", pad_inches=0.18)
    fig.savefig(OUT / "figure_task_cost.png", bbox_inches="tight", pad_inches=0.18, dpi=170)
    plt.close(fig)


def mmlu():
    fig, axes = plt.subplots(1, 2, figsize=(10.7, 4.2), sharey=True, constrained_layout=True)
    groups = [
        (axes[0], ["FP16 base", "Full", "LoRA"],
         [accuracy("mmlu", m) for m in ("base", "full", "lora")],
         ["#737c86", COLORS[0], COLORS[1]],
         "FP16 base is the control for Full and LoRA"),
        (axes[1], ["NF4 base", "QLoRA"],
         [accuracy("mmlu", m) for m in ("nf4base", "qlora")],
         ["#737c86", COLORS[2]],
         "NF4 base is the control for QLoRA"),
    ]
    for ax, labels, vals, colors, title in groups:
        xs = np.arange(len(labels))
        ax.bar(xs, vals, width=0.65, color=colors)
        ax.set_xticks(xs, labels)
        ax.set_ylim(0, 60)
        ax.set_title(title, fontsize=10.5, loc="left")
        ax.grid(axis="y", color="#e6e9ed", linewidth=0.8)
        ax.set_axisbelow(True)
        for x, v in zip(xs, vals):
            ax.text(x, v + 1.0, f"{v:.2f}%", ha="center", fontsize=9)
    axes[0].set_ylabel("Accuracy (%)")
    fig.suptitle("MMLU: compare each tuned model to its matching base",
                 fontsize=14, fontweight="bold")
    quant_delta = accuracy("mmlu", "nf4base") - accuracy("mmlu", "base")
    fig.text(0.5, -0.035,
             "Balanced 285-question zero-shot sample; tuned bars are two-seed means. "
             f"NF4 base - FP16 base = {quant_delta:.2f} points (quantization-only contrast).",
             ha="center", fontsize=8.5, color="#49515a")
    fig.savefig(OUT / "figure_mmlu_controls.svg", bbox_inches="tight", pad_inches=0.18)
    fig.savefig(OUT / "figure_mmlu_controls.png", bbox_inches="tight", pad_inches=0.18, dpi=170)
    plt.close(fig)


def validation_loss():
    epochs = [1, 2]
    seed_values = {m: [[float(r["val_ep1"]), float(r["val_ep2"])]
                       for r in TRAINING if r["method"] == m.lower()] for m in METHODS}
    assert all(len(v) == 2 for v in seed_values.values())
    fig, ax = plt.subplots(figsize=(7.4, 4.3), constrained_layout=True)
    for method, color in zip(METHODS, COLORS):
        values = np.array(seed_values[method])
        mean = values.mean(axis=0)
        ax.plot(epochs, mean, marker="o", linewidth=2.2, color=color,
                label=method)
        ax.fill_between(epochs, values.min(axis=0), values.max(axis=0),
                        color=color, alpha=0.13)
        ax.text(2.025, mean[-1], f"{mean[-1]:.4f}", color=color,
                va="center", fontsize=9)
    ax.set_xlim(0.9, 2.23)
    ax.set_ylim(0.417, 0.450)
    ax.set_xticks(epochs)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation loss (lower is better)")
    ax.set_title("GSM8K validation loss by training epoch", loc="left", fontsize=13)
    ax.grid(color="#e6e9ed", linewidth=0.8)
    ax.legend(frameon=False, loc="upper left")
    fig.text(0.5, -0.025,
             "Lines show the two-seed mean; shaded bands show the seed range. "
             "Validation loss is not test exact-match accuracy.",
             ha="center", fontsize=8.5, color="#49515a")
    fig.savefig(OUT / "figure_validation_loss.svg", bbox_inches="tight", pad_inches=0.18)
    fig.savefig(OUT / "figure_validation_loss.png", bbox_inches="tight", pad_inches=0.18, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    style()
    bars()
    mmlu()
    validation_loss()
    for path in sorted(OUT.glob("*.svg")):
        print(path)
