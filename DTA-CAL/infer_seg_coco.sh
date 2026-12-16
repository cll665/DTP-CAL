#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${COCO_ROOT:?Set COCO_ROOT to your COCO directory}"
: "${COCO_CKPT:?Set COCO_CKPT to the COCO checkpoint}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "${PYTHON_BIN:-python}" tools/infer_seg_coco.py \
  --data_folder "${COCO_ROOT}" --model_path "${COCO_CKPT}" --infer_set val \
  --use_tpe 1 --use_aar --use_hybrid 1 --use_lac 1 \
  --aar_topk 16 --aar_lambda 1.0 --crf_post "${CRF_POST:-true}" "$@"
