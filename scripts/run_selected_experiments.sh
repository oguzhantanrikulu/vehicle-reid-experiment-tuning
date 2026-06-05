#!/bin/bash

set -euo pipefail

PYTHON_CMD="${PYTHON_CMD:-python}"
DATA_ROOT="${DATA_ROOT:-./data}"
GPU_DEVICES="${GPU_DEVICES:-0}"

run() {
  local run_label="$1"
  shift
  RUN_LABEL="$run_label" CUDA_VISIBLE_DEVICES="$GPU_DEVICES" \
    "$PYTHON_CMD" main.py \
    --root "$DATA_ROOT" \
    -s veri \
    -t veri \
    --eval-freq -1 \
    "$@"
}

# Core track examples

run "core-mobilenet-baseline-ep10" \
  --save-dir logs/core_repro/mobilenet_baseline_ep10 \
  --height 128 \
  --width 256 \
  --max-epoch 10 \
  --train-batch-size 64 \
  --optim amsgrad \
  --lr 0.0003 \
  -a mobilenet_v3_small

run "core-resnet50-re-cj-ep10" \
  --save-dir logs/core_repro/resnet50_re_cj_ep10 \
  --height 224 \
  --width 224 \
  --max-epoch 10 \
  --train-batch-size 64 \
  --optim amsgrad \
  --lr 0.0003 \
  --random-erase \
  --color-jitter \
  -a resnet50

# Extended track examples

run "extended-resnet34-baseline-ep30" \
  --save-dir logs/extended_repro/resnet34_baseline_ep30 \
  --height 224 \
  --width 224 \
  --max-epoch 30 \
  --train-batch-size 64 \
  --optim amsgrad \
  --lr 0.0003 \
  -a resnet34

run "extended-resnet50-re-amsgrad-ep30" \
  --save-dir logs/extended_repro/resnet50_re_amsgrad_ep30 \
  --height 224 \
  --width 224 \
  --max-epoch 30 \
  --train-batch-size 64 \
  --optim amsgrad \
  --lr 0.0001 \
  --random-erase \
  -a resnet50
