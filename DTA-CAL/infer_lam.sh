#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${VOC_ROOT:?Set VOC_ROOT to your VOC2012 directory}"
: "${VOC_CKPT:?Set VOC_CKPT to the VOC checkpoint}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "${PYTHON_BIN:-python}" tools/infer_lam.py \
  --data_folder "${VOC_ROOT}" --model_path "${VOC_CKPT}" --infer_set train_aug \
  --training_free false --use_tpe 1 --use_aar true --use_hybrid 1 --use_lac 1 \
  --aar_topk 12 --aar_lambda 0.5 --crf_post false "$@"
