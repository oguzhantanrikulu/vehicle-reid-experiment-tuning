import ast
import csv
import re
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
LOGS_DIR = REPO_ROOT / "logs"
OUTPUT_CSV = REPO_ROOT / "results.csv"

MANIFEST = [
    {
        "relative_path": "core/architecture_mobilenet_v3_small_ep10.log",
        "track": "core",
        "stage": "architecture",
        "display_name": "MobileNetV3-Small baseline",
        "short_label": "MobileNetV3-Small",
        "plot_order": 1,
    },
    {
        "relative_path": "core/architecture_vgg16_ep10.log",
        "track": "core",
        "stage": "architecture",
        "display_name": "VGG16 baseline",
        "short_label": "VGG16",
        "plot_order": 2,
    },
    {
        "relative_path": "core/architecture_resnet50_ep10.log",
        "track": "core",
        "stage": "architecture",
        "display_name": "ResNet-50 baseline",
        "short_label": "ResNet-50",
        "plot_order": 3,
    },
    {
        "relative_path": "core/augmentation_baseline_ep10.log",
        "track": "core",
        "stage": "augmentation",
        "display_name": "Default augmentation baseline",
        "short_label": "Baseline",
        "plot_order": 1,
    },
    {
        "relative_path": "core/augmentation_random_erase_ep10.log",
        "track": "core",
        "stage": "augmentation",
        "display_name": "Default + random erasing",
        "short_label": "Default + RE",
        "plot_order": 2,
    },
    {
        "relative_path": "core/augmentation_color_jitter_ep10.log",
        "track": "core",
        "stage": "augmentation",
        "display_name": "Default + color jitter",
        "short_label": "Default + CJ",
        "plot_order": 3,
    },
    {
        "relative_path": "core/augmentation_re_plus_cj_ep10.log",
        "track": "core",
        "stage": "augmentation",
        "display_name": "Default + random erasing + color jitter",
        "short_label": "Default + RE + CJ",
        "plot_order": 4,
    },
    {
        "relative_path": "core/learning_rate_default_3e-4_ep10.log",
        "track": "core",
        "stage": "learning_rate",
        "display_name": "Learning rate 3e-4 (default)",
        "short_label": "3e-4",
        "plot_order": 1,
    },
    {
        "relative_path": "core/learning_rate_1e-2_ep10.log",
        "track": "core",
        "stage": "learning_rate",
        "display_name": "Learning rate 1e-2",
        "short_label": "1e-2",
        "plot_order": 2,
    },
    {
        "relative_path": "core/learning_rate_1e-3_ep10.log",
        "track": "core",
        "stage": "learning_rate",
        "display_name": "Learning rate 1e-3",
        "short_label": "1e-3",
        "plot_order": 3,
    },
    {
        "relative_path": "core/learning_rate_1e-4_ep10.log",
        "track": "core",
        "stage": "learning_rate",
        "display_name": "Learning rate 1e-4",
        "short_label": "1e-4",
        "plot_order": 4,
    },
    {
        "relative_path": "core/learning_rate_3e-5_ep10.log",
        "track": "core",
        "stage": "learning_rate",
        "display_name": "Learning rate 3e-5",
        "short_label": "3e-5",
        "plot_order": 5,
    },
    {
        "relative_path": "core/batch_size_16_ep10.log",
        "track": "core",
        "stage": "batch_size",
        "display_name": "Batch size 16",
        "short_label": "16",
        "plot_order": 1,
    },
    {
        "relative_path": "core/batch_size_32_ep10.log",
        "track": "core",
        "stage": "batch_size",
        "display_name": "Batch size 32",
        "short_label": "32",
        "plot_order": 2,
    },
    {
        "relative_path": "core/batch_size_64_ep10.log",
        "track": "core",
        "stage": "batch_size",
        "display_name": "Batch size 64 (default)",
        "short_label": "64",
        "plot_order": 3,
    },
    {
        "relative_path": "core/batch_size_128_ep10.log",
        "track": "core",
        "stage": "batch_size",
        "display_name": "Batch size 128",
        "short_label": "128",
        "plot_order": 4,
    },
    {
        "relative_path": "core/optimizer_amsgrad_ep10.log",
        "track": "core",
        "stage": "optimizer",
        "display_name": "AMSGrad optimizer",
        "short_label": "AMSGrad",
        "plot_order": 1,
    },
    {
        "relative_path": "core/optimizer_sgd_ep10.log",
        "track": "core",
        "stage": "optimizer",
        "display_name": "SGD optimizer",
        "short_label": "SGD",
        "plot_order": 2,
    },
    {
        "relative_path": "core/optimizer_adam_ep10.log",
        "track": "core",
        "stage": "optimizer",
        "display_name": "Adam optimizer",
        "short_label": "Adam",
        "plot_order": 3,
    },
    {
        "relative_path": "extended/architecture_mobilenet_v3_small_ep30.log",
        "track": "extended",
        "stage": "architecture",
        "display_name": "MobileNetV3-Small baseline (30 epochs)",
        "short_label": "MobileNetV3-Small",
        "plot_order": 1,
    },
    {
        "relative_path": "extended/architecture_resnet34_ep30.log",
        "track": "extended",
        "stage": "architecture",
        "display_name": "ResNet-34 baseline (30 epochs)",
        "short_label": "ResNet-34",
        "plot_order": 2,
    },
    {
        "relative_path": "extended/architecture_resnet50_ep30.log",
        "track": "extended",
        "stage": "architecture",
        "display_name": "ResNet-50 baseline (30 epochs)",
        "short_label": "ResNet-50",
        "plot_order": 3,
    },
    {
        "relative_path": "extended/optimizer_adam_resnet50_re_ep30.log",
        "track": "extended",
        "stage": "follow_up",
        "display_name": "ResNet-50 + random erasing + Adam (30 epochs)",
        "short_label": "ResNet-50 RE Adam",
        "plot_order": 1,
    },
    {
        "relative_path": "extended/best_resnet50_re_amsgrad_lr1e4_ep30.log",
        "track": "extended",
        "stage": "follow_up",
        "display_name": "ResNet-50 + random erasing + AMSGrad (30 epochs)",
        "short_label": "ResNet-50 RE AMSGrad",
        "plot_order": 2,
    },
]

ARGS_RE = re.compile(r"Args:Namespace\((.*?)\)", re.S)
METRICS_RE = re.compile(
    r"mAP:\s*([0-9.]+)%.*?Rank-1\s*:\s*([0-9.]+)%.*?Rank-5\s*:\s*([0-9.]+)%.*?Rank-10\s*:\s*([0-9.]+)%",
    re.S,
)
ELAPSED_RE = re.compile(r"Elapsed\s+([0-9:]+)")


def parse_args_blob(blob):
    blob = re.sub(r"(\w+)=", r"'\1':", blob)
    return ast.literal_eval("{" + blob + "}")


def parse_log(entry):
    path = LOGS_DIR / entry["relative_path"]
    text = path.read_text(encoding="utf-8", errors="ignore")
    args_match = ARGS_RE.search(text)
    metrics_match = METRICS_RE.search(text)
    elapsed_match = ELAPSED_RE.search(text)
    if not args_match or not metrics_match:
        raise ValueError(f"Could not parse required fields from {path}")

    args = parse_args_blob(args_match.group(1))
    row = {
        "track": entry["track"],
        "stage": entry["stage"],
        "plot_order": entry["plot_order"],
        "log_file": entry["relative_path"],
        "display_name": entry["display_name"],
        "short_label": entry["short_label"],
        "backbone": args["arch"],
        "optimizer": args["optim"],
        "learning_rate": args["lr"],
        "batch_size": args["train_batch_size"],
        "epochs": args["max_epoch"],
        "height": args["height"],
        "width": args["width"],
        "random_erase": args["random_erase"],
        "color_jitter": args["color_jitter"],
        "mAP": float(metrics_match.group(1)),
        "rank1": float(metrics_match.group(2)),
        "rank5": float(metrics_match.group(3)),
        "rank10": float(metrics_match.group(4)),
        "elapsed": elapsed_match.group(1) if elapsed_match else "",
    }
    return row


def main():
    rows = [parse_log(entry) for entry in MANIFEST]
    fieldnames = [
        "track",
        "stage",
        "plot_order",
        "log_file",
        "display_name",
        "short_label",
        "backbone",
        "optimizer",
        "learning_rate",
        "batch_size",
        "epochs",
        "height",
        "width",
        "random_erase",
        "color_jitter",
        "mAP",
        "rank1",
        "rank5",
        "rank10",
        "elapsed",
    ]

    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
