import csv
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_CSV = REPO_ROOT / "results.csv"
LOGS_DIR = REPO_ROOT / "logs"
FIGURES_DIR = REPO_ROOT / "figures"

TRAIN_RE = re.compile(
    r"Epoch: \[(\d+)\]\[\d+/\d+\].*?Xent ([\d.]+) .*?Htri ([\d.]+) .*?Acc ([\d.]+)"
)


def load_results():
    with RESULTS_CSV.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["plot_order"] = int(row["plot_order"])
        row["mAP"] = float(row["mAP"])
        row["rank1"] = float(row["rank1"])
        row["rank5"] = float(row["rank5"])
        row["rank10"] = float(row["rank10"])
        row["learning_rate"] = float(row["learning_rate"])
        row["batch_size"] = int(row["batch_size"])
        row["epochs"] = int(row["epochs"])
        row["height"] = int(row["height"])
        row["width"] = int(row["width"])
    return rows


def select_rows(rows, track, stage):
    return sorted(
        [row for row in rows if row["track"] == track and row["stage"] == stage],
        key=lambda row: row["plot_order"],
    )


def save_bar_chart(rows, output_name, title):
    labels = [row["short_label"] for row in rows]
    maps = [row["mAP"] for row in rows]
    rank1 = [row["rank1"] for row in rows]
    x_vals = list(range(len(rows)))

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar([x - 0.18 for x in x_vals], maps, width=0.36, label="mAP")
    ax.bar([x + 0.18 for x in x_vals], rank1, width=0.36, label="Rank-1")
    ax.set_xticks(x_vals)
    ax.set_xticklabels(labels, rotation=18, ha="right")
    ax.set_ylabel("Score (%)")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / output_name, dpi=180)
    plt.close(fig)


def save_line_chart(rows, x_key, output_name, title, x_label):
    rows = sorted(rows, key=lambda row: row[x_key])
    x_vals = [row[x_key] for row in rows]
    maps = [row["mAP"] for row in rows]
    rank1 = [row["rank1"] for row in rows]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(x_vals, maps, marker="o", label="mAP")
    ax.plot(x_vals, rank1, marker="s", label="Rank-1")
    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel("Score (%)")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / output_name, dpi=180)
    plt.close(fig)


def save_training_curve(log_path, output_name, title):
    epoch_to_acc = defaultdict(list)
    text = log_path.read_text(encoding="utf-8", errors="ignore")
    for line in text.splitlines():
        match = TRAIN_RE.search(line)
        if match:
            epoch_to_acc[int(match.group(1))].append(float(match.group(4)))

    epochs = sorted(epoch_to_acc)
    mean_acc = [sum(epoch_to_acc[epoch]) / len(epoch_to_acc[epoch]) for epoch in epochs]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(epochs, mean_acc, marker="o", color="#1f77b4")
    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean batch accuracy (%)")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / output_name, dpi=180)
    plt.close(fig)


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    rows = load_results()

    save_bar_chart(
        select_rows(rows, "core", "architecture"),
        "core_architecture_comparison.png",
        "Core track: architecture comparison",
    )
    save_bar_chart(
        select_rows(rows, "core", "augmentation"),
        "core_augmentation_comparison.png",
        "Core track: augmentation comparison",
    )
    save_line_chart(
        select_rows(rows, "core", "learning_rate"),
        "learning_rate",
        "core_learning_rate_sweep.png",
        "Core track: learning-rate sweep",
        "Learning rate",
    )
    save_line_chart(
        select_rows(rows, "core", "batch_size"),
        "batch_size",
        "core_batch_size_sweep.png",
        "Core track: batch-size sweep",
        "Batch size",
    )
    save_bar_chart(
        select_rows(rows, "core", "optimizer"),
        "core_optimizer_comparison.png",
        "Core track: optimizer comparison",
    )
    save_bar_chart(
        select_rows(rows, "extended", "architecture"),
        "extended_architecture_comparison.png",
        "Extended track: 30-epoch architecture comparison",
    )
    save_bar_chart(
        select_rows(rows, "extended", "follow_up"),
        "extended_follow_up_comparison.png",
        "Extended track: follow-up comparison",
    )
    save_training_curve(
        LOGS_DIR / "extended/best_resnet50_re_amsgrad_lr1e4_ep30.log",
        "extended_best_run_training_accuracy.png",
        "Extended track: best run training accuracy by epoch",
    )

    print(f"Wrote figures to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
