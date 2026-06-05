import csv
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_CSV = REPO_ROOT / "results.csv"
FIGURES_DIR = REPO_ROOT / "figures"
OUTPUT_PDF = REPO_ROOT / "report.pdf"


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


def paragraph(text, style):
    return Paragraph(text.replace("\n", "<br/>"), style)


def figure(path, width_cm, caption, styles):
    return [
        Image(path.as_posix(), width=width_cm * cm, height=width_cm * cm * 0.56),
        Spacer(1, 0.08 * cm),
        paragraph(caption, styles["Caption"]),
        Spacer(1, 0.18 * cm),
    ]


def filter_rows(rows, track, stage):
    return sorted(
        [row for row in rows if row["track"] == track and row["stage"] == stage],
        key=lambda row: row["plot_order"],
    )


def make_table(data, col_widths):
    table = Table(data, colWidths=col_widths, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f3c88")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#c9d4e5")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f4f7fb")]),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
            ]
        )
    )
    return table


def architecture_table(rows):
    data = [["Architecture", "mAP (%)", "Rank-1 (%)", "Rank-5 (%)", "Rank-10 (%)", "Epochs", "Input"]]
    for row in rows:
        data.append(
            [
                row["short_label"],
                f"{row['mAP']:.1f}",
                f"{row['rank1']:.1f}",
                f"{row['rank5']:.1f}",
                f"{row['rank10']:.1f}",
                str(row["epochs"]),
                f"{row['height']}x{row['width']}",
            ]
        )
    return make_table(data, [4.6 * cm, 1.8 * cm, 2.0 * cm, 2.0 * cm, 2.0 * cm, 1.5 * cm, 2.0 * cm])


def augmentation_table(rows):
    data = [["Augmentation strategy", "mAP (%)", "Rank-1 (%)", "Rank-5 (%)", "Rank-10 (%)"]]
    for row in rows:
        data.append(
            [
                row["short_label"],
                f"{row['mAP']:.1f}",
                f"{row['rank1']:.1f}",
                f"{row['rank5']:.1f}",
                f"{row['rank10']:.1f}",
            ]
        )
    return make_table(data, [5.8 * cm, 2.0 * cm, 2.0 * cm, 2.0 * cm, 2.0 * cm])


def lr_table(rows):
    data = [["Learning rate", "mAP (%)", "Rank-1 (%)", "Rank-5 (%)", "Rank-10 (%)"]]
    for row in rows:
        data.append(
            [
                row["short_label"],
                f"{row['mAP']:.1f}",
                f"{row['rank1']:.1f}",
                f"{row['rank5']:.1f}",
                f"{row['rank10']:.1f}",
            ]
        )
    return make_table(data, [3.2 * cm, 2.0 * cm, 2.0 * cm, 2.0 * cm, 2.0 * cm])


def batch_table(rows):
    data = [["Batch size", "mAP (%)", "Rank-1 (%)", "Rank-5 (%)", "Rank-10 (%)"]]
    for row in rows:
        data.append(
            [
                row["short_label"],
                f"{row['mAP']:.1f}",
                f"{row['rank1']:.1f}",
                f"{row['rank5']:.1f}",
                f"{row['rank10']:.1f}",
            ]
        )
    return make_table(data, [3.2 * cm, 2.0 * cm, 2.0 * cm, 2.0 * cm, 2.0 * cm])


def optimizer_table(rows):
    data = [["Optimizer", "mAP (%)", "Rank-1 (%)", "Rank-5 (%)", "Rank-10 (%)"]]
    for row in rows:
        data.append(
            [
                row["short_label"],
                f"{row['mAP']:.1f}",
                f"{row['rank1']:.1f}",
                f"{row['rank5']:.1f}",
                f"{row['rank10']:.1f}",
            ]
        )
    return make_table(data, [3.2 * cm, 2.0 * cm, 2.0 * cm, 2.0 * cm, 2.0 * cm])


def summary_table(core_arch, core_aug, core_lr, core_bs, core_opt):
    winners = [
        ("Architecture", max(core_arch, key=lambda row: row["mAP"]), "backbone"),
        ("Data augmentation", max(core_aug, key=lambda row: row["mAP"]), "display_name"),
        ("Learning rate", max(core_lr, key=lambda row: row["mAP"]), "short_label"),
        ("Batch size", max(core_bs, key=lambda row: row["mAP"]), "short_label"),
        ("Optimizer", max(core_opt, key=lambda row: row["mAP"]), "short_label"),
    ]
    data = [["Section", "Best configuration", "mAP", "Rank-1"]]
    for label, row, key in winners:
        value = row[key]
        data.append([label, value, f"{row['mAP']:.1f}%", f"{row['rank1']:.1f}%"])
    return make_table(data, [4.0 * cm, 7.2 * cm, 2.0 * cm, 2.0 * cm])


def extended_table(rows):
    data = [["Run", "Epochs", "Input", "mAP (%)", "Rank-1 (%)"]]
    for row in rows:
        data.append(
            [
                row["display_name"],
                str(row["epochs"]),
                f"{row['height']}x{row['width']}",
                f"{row['mAP']:.1f}",
                f"{row['rank1']:.1f}",
            ]
        )
    return make_table(data, [7.5 * cm, 1.8 * cm, 2.2 * cm, 1.8 * cm, 2.0 * cm])


def build_story(rows):
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="Body", parent=styles["BodyText"], fontName="Helvetica", fontSize=10, leading=14, spaceAfter=8))
    styles.add(ParagraphStyle(name="Section", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=16, textColor=colors.HexColor("#1f3c88"), spaceAfter=8))
    styles.add(ParagraphStyle(name="Subsection", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=12, textColor=colors.HexColor("#1f3c88"), spaceAfter=6))
    styles.add(ParagraphStyle(name="Caption", parent=styles["BodyText"], fontName="Helvetica-Oblique", fontSize=8.5, leading=10, textColor=colors.HexColor("#555555"), spaceAfter=4))
    styles.add(ParagraphStyle(name="Ref", parent=styles["BodyText"], fontName="Helvetica", fontSize=9, leading=12, spaceAfter=4))

    core_arch = filter_rows(rows, "core", "architecture")
    core_aug = filter_rows(rows, "core", "augmentation")
    core_lr = filter_rows(rows, "core", "learning_rate")
    core_bs = filter_rows(rows, "core", "batch_size")
    core_opt = filter_rows(rows, "core", "optimizer")
    extended_arch = filter_rows(rows, "extended", "architecture")
    extended_follow = filter_rows(rows, "extended", "follow_up")

    story = []
    story.append(Paragraph("Vehicle Re-Identification Experiment Tuning", styles["Title"]))
    story.append(
        paragraph(
            "This report consolidates the vehicle re-identification experiments into a structured project document. "
            "The main body follows the controlled 10-epoch experiment track, while a later extended section "
            "summarizes stronger 30-epoch follow-up runs that make the repository more comprehensive.",
            styles["Body"],
        )
    )
    story.append(
        paragraph(
            "The VeRi benchmark contains 576 training identities with 37,778 training images, plus 1,678 query images and 11,579 gallery images. "
            "Evaluation uses mean Average Precision (mAP) together with CMC Rank-1, Rank-5, and Rank-10.",
            styles["Body"],
        )
    )

    story.append(Paragraph("Section 1: Backbone Comparison", styles["Section"]))
    story.append(
        paragraph(
            "The baseline training pipeline combines cross-entropy loss for identity classification with hard-mining triplet loss for metric learning. "
            "The training loop loads VeRi, initializes an ImageNet-pretrained backbone, applies mini-batch optimization, and evaluates on the query-gallery split with mAP and CMC metrics. "
            "The retained architecture runs preserve their executed settings, so the MobileNetV3-Small and VGG16 baselines use 128x256 inputs while the ResNet-50 baseline uses 224x224.",
            styles["Body"],
        )
    )
    story.append(Paragraph("MobileNetV3-Small Baseline", styles["Subsection"]))
    story.append(
        paragraph(
            "MobileNetV3-Small establishes the initial reference point with 42.5% mAP and 78.0% Rank-1 after 10 epochs. "
            "This run is efficient and stable, but its retrieval quality leaves substantial headroom for a stronger backbone.",
            styles["Body"],
        )
    )
    story.append(Paragraph("VGG16 Comparison Run", styles["Subsection"]))
    story.append(
        paragraph(
            "VGG16 reaches only 27.3% mAP and 65.8% Rank-1. "
            "Relative to the MobileNetV3-Small baseline, this result suggests that the older non-residual design is less effective at learning the discriminative fine-grained features required by vehicle re-identification.",
            styles["Body"],
        )
    )
    story.append(Paragraph("ResNet-50 Comparison Run", styles["Subsection"]))
    story.append(
        paragraph(
            "ResNet-50 improves to 58.1% mAP and 87.5% Rank-1, clearly outperforming both earlier architectures. "
            "Its residual structure and stronger representation capacity make it the most suitable backbone for the later tuning stages.",
            styles["Body"],
        )
    )
    story.append(architecture_table(core_arch))
    story.append(Spacer(1, 0.1 * cm))
    story.append(paragraph("Table 1: Baseline performance comparison of different architectures.", styles["Caption"]))
    story.extend(figure(FIGURES_DIR / "core_architecture_comparison.png", 15.2, "Figure 1: Core-track architecture comparison on VeRi.", styles))

    story.append(Paragraph("Section 2: Augmentation Study", styles["Section"]))
    story.append(
        paragraph(
            "This section starts from the ResNet-50 baseline and appends two additional augmentations on top of the default pipeline. "
            "The tested additions are random erasing (RE) and color jitter (CJ), followed by their combined use.",
            styles["Body"],
        )
    )
    story.append(Paragraph("Individual Augmentation Effects", styles["Subsection"]))
    story.append(
        paragraph(
            "Random erasing increases mAP from 58.1% to 59.9%, indicating that simulated occlusion improves robustness. "
            "Color jitter leaves performance almost unchanged at 58.2% mAP, suggesting that color variation alone is not the main limitation in this setup.",
            styles["Body"],
        )
    )
    story.append(Paragraph("Combined Augmentation Configuration", styles["Subsection"]))
    story.append(
        paragraph(
            "Combining RE and CJ yields the highest augmentation-stage result at 60.3% mAP. "
            "The gain over RE alone is modest, but the combined setting becomes the configuration used for the controlled hyperparameter sweeps.",
            styles["Body"],
        )
    )
    story.append(augmentation_table(core_aug))
    story.append(Spacer(1, 0.1 * cm))
    story.append(paragraph("Table 2: Performance comparison of augmentation strategies on ResNet-50.", styles["Caption"]))
    story.extend(figure(FIGURES_DIR / "core_augmentation_comparison.png", 15.2, "Figure 2: Augmentation comparison for the controlled ResNet-50 track.", styles))

    story.append(Paragraph("Section 3: Hyperparameter Sweeps", styles["Section"]))
    story.append(Paragraph("Learning-Rate Sweep", styles["Subsection"]))
    story.append(
        paragraph(
            "Using the best augmentation setup, the learning-rate sweep compares the default 3e-4 against 1e-2, 1e-3, 1e-4, and 3e-5. "
            "The best final result occurs at 1e-4 with 62.6% mAP. "
            "Very large updates at 1e-2 collapse performance, while 1e-3 and 3e-5 are both inferior to the best value.",
            styles["Body"],
        )
    )
    story.append(lr_table(core_lr))
    story.append(Spacer(1, 0.1 * cm))
    story.append(paragraph("Table 3: Performance comparison of learning rates on the controlled ResNet-50 setup.", styles["Caption"]))
    story.extend(figure(FIGURES_DIR / "core_learning_rate_sweep.png", 14.5, "Figure 3: Learning-rate sweep for ResNet-50 with RE+CJ.", styles))

    story.append(Paragraph("Batch-Size Sweep", styles["Subsection"]))
    story.append(
        paragraph(
            "With the best learning rate fixed at 1e-4, smaller batch sizes generalize better. "
            "Batch size 16 reaches the best value at 63.7% mAP, followed by 32, then 64, then 128. "
            "This pattern suggests that the additional stochasticity from smaller batches was beneficial for the final retrieval model.",
            styles["Body"],
        )
    )
    story.append(batch_table(core_bs))
    story.append(Spacer(1, 0.1 * cm))
    story.append(paragraph("Table 4: Performance comparison of batch sizes on the controlled ResNet-50 setup.", styles["Caption"]))
    story.extend(figure(FIGURES_DIR / "core_batch_size_sweep.png", 14.5, "Figure 4: Batch-size sweep with learning rate fixed at 1e-4.", styles))

    story.append(Paragraph("Optimizer Comparison", styles["Subsection"]))
    story.append(
        paragraph(
            "Optimizer comparison is performed with learning rate 1e-4 and batch size 32. "
            "AMSGrad is the best optimizer at 63.2% mAP, Adam follows at 57.0%, and SGD trails far behind at 27.2%. "
            "The adaptive optimizers are clearly better suited to this controlled configuration than plain SGD.",
            styles["Body"],
        )
    )
    story.append(optimizer_table(core_opt))
    story.append(Spacer(1, 0.1 * cm))
    story.append(paragraph("Table 5: Performance comparison of optimizers on the controlled ResNet-50 setup.", styles["Caption"]))
    story.extend(figure(FIGURES_DIR / "core_optimizer_comparison.png", 14.5, "Figure 5: Optimizer comparison with learning rate 1e-4 and batch size 32.", styles))

    story.append(Paragraph("Section 4: Controlled Tuning Summary", styles["Section"]))
    story.append(
        paragraph(
            "The table below condenses the best choice obtained at each stage of the controlled tuning chain. "
            "It makes the progression from backbone selection to final optimizer choice explicit.",
            styles["Body"],
        )
    )
    story.append(summary_table(core_arch, core_aug, core_lr, core_bs, core_opt))
    story.append(Spacer(1, 0.1 * cm))
    story.append(paragraph("Table 6: Summary of best configurations across the controlled tuning stages.", styles["Caption"]))

    story.append(Paragraph("Extended Experiments", styles["Section"]))
    story.append(
        paragraph(
            "The repository also preserves a second layer of 30-epoch follow-up runs. "
            "These are not part of the controlled 10-epoch chain above, but they strengthen the public project package by showing how the codebase behaves under longer training and additional architecture coverage.",
            styles["Body"],
        )
    )
    story.append(
        paragraph(
            "In this extended view, ResNet-34 reaches 60.2% mAP, the 30-epoch ResNet-50 baseline reaches 63.5% mAP, "
            "and the strongest run reaches 65.9% mAP with ResNet-50, random erasing, and AMSGrad.",
            styles["Body"],
        )
    )
    story.append(extended_table(extended_arch + extended_follow))
    story.append(Spacer(1, 0.1 * cm))
    story.append(paragraph("Table 7: Extended 30-epoch follow-up runs retained in the public project package.", styles["Caption"]))
    story.extend(figure(FIGURES_DIR / "extended_architecture_comparison.png", 15.2, "Figure 6: Extended-track 30-epoch architecture comparison.", styles))
    story.extend(figure(FIGURES_DIR / "extended_follow_up_comparison.png", 14.5, "Figure 7: Extended-track follow-up comparison.", styles))
    story.extend(figure(FIGURES_DIR / "extended_best_run_training_accuracy.png", 14.5, "Figure 8: Training accuracy progression for the best extended run.", styles))

    story.append(Paragraph("References", styles["Section"]))
    refs = [
        "1. He, K., Zhang, X., Ren, S., and Sun, J. Deep residual learning for image recognition. CVPR, 2016.",
        "2. Howard, A. et al. Searching for MobileNetV3. ICCV, 2019.",
        "3. Simonyan, K. and Zisserman, A. Very deep convolutional networks for large-scale image recognition. ICLR, 2015.",
        "4. Zhong, Z. et al. Random Erasing Data Augmentation. AAAI, 2020.",
        "5. Liu, H. et al. Deep relative distance learning: Tell the difference between similar vehicles. CVPR, 2016.",
        "6. Kingma, D. and Ba, J. Adam: A method for stochastic optimization. ICLR, 2015.",
    ]
    for ref in refs:
        story.append(paragraph(ref, styles["Ref"]))

    return story


def main():
    rows = load_results()
    doc = SimpleDocTemplate(
        OUTPUT_PDF.as_posix(),
        pagesize=A4,
        leftMargin=1.5 * cm,
        rightMargin=1.5 * cm,
        topMargin=1.4 * cm,
        bottomMargin=1.4 * cm,
        title="Vehicle Re-Identification Experiment Tuning",
        author="OpenAI Codex",
    )
    doc.build(build_story(rows))
    print(f"Wrote {OUTPUT_PDF}")


if __name__ == "__main__":
    main()
