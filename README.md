# Vehicle Re-Identification: Experiment Tuning

An inspectable VeRi experiment archive with PyTorch training code, **24 preserved log entries**, a log-derived results table and retrieval-metric checks. Four baseline files are reused across tuning stages, leaving 20 distinct file contents; the row count is not a count of independent training runs. The study compares backbones, augmentation, learning rate, batch size and optimizer settings.

The strongest evidence here is the traceable experiment record and its methodological limitations. This repository does not claim a new state-of-the-art architecture or a fresh reproduction of every archived score.

## Archived results

| Track | Run | Epochs | mAP | Rank-1 |
| --- | --- | ---: | ---: | ---: |
| Core | ResNet-50, random erasing + color jitter, AMSGrad, lr 1e-4, batch 16 | 10 | 63.7% | 91.3% |
| Extended | ResNet-50, random erasing, AMSGrad, lr 1e-4, batch 64 | 30 | 65.9% | 90.4% |

Sources: [core log](logs/core/batch_size_16_ep10.log), [extended log](logs/extended/best_resnet50_re_amsgrad_lr1e4_ep30.log), and [all parsed runs](results.csv). These are two separate configurations. Combining the higher mAP from one with the higher Rank-1 from the other would misreport the experiment.

The core track is a sequential 10-epoch exploratory tuning study; the extended track contains 30-epoch follow-ups. Resolution, augmentation, batch size and other executed settings vary between runs. They are not all single-variable ablations. The archive does not establish an untouched validation-based model-selection procedure, repeated-seed uncertainty or a new independent test. Selecting the best test result after a sweep creates optimism even when training and test identities are distinct.

## Verify without a GPU or dataset

From the repository root, using Python 3.12:

```bash
python -m pip install -r requirements-checks.txt
python -m unittest discover -s tests -v
python scripts/parse_logs.py
```

The parser's default mode is read-only: it regenerates 24 rows in memory and checks their cells against `results.csv`. It does not replace results, plots or the historical [report](report.pdf). To export a new copy, use an unused destination:

```bash
python scripts/parse_logs.py --output runs/rebuilt/results.csv
```

The checks cover known mAP examples, camera exclusion, unequal eligible gallery sizes, stable ties, explicit VeRi/VehicleID dispatch, invalid inputs and archive preservation. They do not run image-feature extraction or verify that a recovered checkpoint reproduces the log.

## Dataset and training

VeRi is not bundled. Obtain it from its legitimate source and preserve its usage terms. The archived loader/logs describe 576 training identities (37,778 images), 200 evaluation identities, 1,678 queries and 11,579 gallery images. A local data root should contain `VeRi/` with the layout expected by `src/datasets/veri.py`.

Install the full dependencies from `requirements.txt` in a separate GPU-compatible environment. The file does not pin a complete historical software environment. Example run templates are in `scripts/run_selected_experiments.sh`; review the settings and compute budget before executing it because it launches several training jobs.

For a single explicitly configured run:

```bash
python main.py --root ./data -s veri -t veri -a resnet50 \
  --height 224 --width 224 --max-epoch 10 --train-batch-size 16 \
  --optim amsgrad --lr 0.0001 --random-erase --color-jitter \
  --eval-freq -1 --save-dir runs/veri-resnet50-example
```

This is an example invocation, not a guarantee of reproducing an archived score. Recover the exact environment, seed, dataset manifest and checkpoint/configuration linkage before making that claim.

## Retrieval protocol

For VeRi, every query excludes gallery images with the **same identity and same camera**. mAP averages precision over all relevant gallery matches, and CMC records whether a match has occurred by rank k. Queries without any eligible relevant image are excluded; no-valid-query input raises an error.

The metric now pads CMC after the final eligible gallery item so different camera-filtered gallery lengths can be aggregated safely. Equal distances use stable input order. The training/evaluation entry point passes the target dataset explicitly; VehicleID no longer silently uses the VeRi camera protocol.

The VehicleID loader samples one gallery image per identity. A single call scores that one provided split; repeated single-shot trials and their uncertainty are not implemented by the metric function and have not been claimed for this archive. See [protocol and recovery tasks](docs/evaluation_protocol.md).

## Attribution and licensing

The experimental setup uses standard architectures and includes adapted re-identification utilities. [Third-party notices](THIRD_PARTY_NOTICES.md) preserve the origins explicitly recorded in the source. The archive supports ownership of the experiment study, not authorship of all underlying architectures or training utilities. No repository-wide license has yet been established; do not infer MIT licensing from public availability or an unmerged branch.
