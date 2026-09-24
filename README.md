# vehicle-reid-experiment-tuning

The project report is available here: [`report.pdf`](./report.pdf).

This repository presents a hybrid vehicle re-identification study on the VeRi benchmark. It separates the experiment archive into two explicit tracks:

- `core`: a controlled 10-epoch tuning sequence with step-by-step architecture, augmentation, learning-rate, batch-size, and optimizer decisions
- `extended`: 30-epoch follow-up runs that strengthen the public project narrative with broader architecture coverage and better final scores

The point of the split is clarity. The `core` track is the most methodologically coherent subset. The `extended` track is the most portfolio-friendly subset.

## Problem

Vehicle re-identification matches the same vehicle across non-overlapping cameras. The project evaluates retrieval quality with mean Average Precision (mAP) and CMC metrics on VeRi.

## Dataset

- Benchmark: VeRi
- Train split: 576 identities, 37,778 images
- Query split: 200 identities, 1,678 images
- Gallery split: 200 identities, 11,579 images
- Cameras: 20 in training, 19 in evaluation

The dataset is not bundled in this repository. Place the extracted data under `data/VeRi/`.

## Tracks

### Core Track

The core track preserves a sequential tuning study:

1. Architecture comparison: `MobileNetV3-Small`, `VGG16`, `ResNet-50`
2. Augmentation study on `ResNet-50`
3. Learning-rate sweep on the best augmentation setup
4. Batch-size sweep with the best learning rate
5. Optimizer comparison under the same controlled setup

Best core result:

- Run: `logs/core/batch_size_16_ep10.log`
- Backbone: `ResNet-50`
- Optimizer: `AMSGrad`
- Learning rate: `1e-4`
- Batch size: `16`
- Augmentation: `Random Erasing + Color Jitter`
- Epochs: `10`
- mAP: `63.7%`
- Rank-1: `91.3%`

### Extended Track

The extended track adds stronger 30-epoch public-facing runs:

- `MobileNetV3-Small`, `ResNet-34`, `ResNet-50` baseline comparison
- `ResNet-50 + Random Erasing + Adam`
- `ResNet-50 + Random Erasing + AMSGrad`

Best extended result:

- Run: `logs/extended/best_resnet50_re_amsgrad_lr1e4_ep30.log`
- Backbone: `ResNet-50`
- Optimizer: `AMSGrad`
- Learning rate: `1e-4`
- Batch size: `64`
- Augmentation: `Random Erasing`
- Epochs: `30`
- mAP: `65.9%`
- Rank-1: `90.4%`

## Notes On Comparability

- The `core` track should be read as the primary controlled experiment chain.
- The `extended` track should be read as a follow-up exploration, not as a direct replacement for each step in the core chain.
- Input resolution is recorded in `results.csv` because some archived runs preserve different executed settings.

## Repository Contents

- `logs/core/`: curated logs for the controlled 10-epoch tuning chain
- `logs/extended/`: curated logs for longer follow-up runs
- `results.csv`: parsed summary table with `track`, `stage`, and run settings
- `figures/`: regenerated charts for both tracks
- `report.pdf`: short project report
- `scripts/`: parsers, plot generation, report generation, and run templates

## Rebuild Artifacts

```bash
python scripts/parse_logs.py
python scripts/generate_figures.py
python scripts/render_report.py
```

## Run Template

Example commands are in `scripts/run_selected_experiments.sh`. Set `DATA_ROOT` to the directory that contains `VeRi/`.

## Credits

Parts of the training code build on openly available re-identification code. Source references are also kept in the individual files:

- Hard-mining triplet loss and logging utilities: [open-reid](https://github.com/Cysu/open-reid) (Hermans et al., *In Defense of the Triplet Loss for Person Re-Identification*, arXiv:1703.07737)
- Random Erasing augmentation: [zhunzhong07/Random-Erasing](https://github.com/zhunzhong07/Random-Erasing) (Zhong et al., AAAI 2020)
- `AverageMeter`: [pytorch/examples](https://github.com/pytorch/examples/blob/main/imagenet/main.py)
- ImageNet-pretrained backbones: [torchvision](https://pytorch.org/vision/stable/models.html)
- Dataset: VeRi (Liu et al., ICME 2016), not redistributed here

## License

Code in this repository is released under the [MIT License](LICENSE). Third-party code keeps the terms of its original project.
