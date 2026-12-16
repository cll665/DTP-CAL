#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PYTHON_BIN="${PYTHON_BIN:-python}"
DATASET="${1:-voc}"
if [[ $# -gt 0 ]]; then shift; fi
case "${DATASET}" in
  voc)
    : "${VOC_ROOT:?Set VOC_ROOT to your VOC2012 directory}"
    SCRIPT=scripts/train_voc.py
    ROOT="${VOC_ROOT}"
    TOPK=12; ATTR_WEIGHT=0.5; ITERS=30000; PORT=29733
    ;;
  coco)
    : "${COCO_ROOT:?Set COCO_ROOT to your COCO directory}"
    SCRIPT=scripts/train_coco.py
    ROOT="${COCO_ROOT}"
    TOPK=16; ATTR_WEIGHT=1.0; ITERS=100000; PORT=29734
    ;;
  *) echo "Usage: bash run_train.sh {voc|coco} [additional arguments]" >&2; exit 2 ;;
esac
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "${PYTHON_BIN}" -m torch.distributed.run \
  --nproc_per_node=1 --master_port="${MASTER_PORT:-${PORT}}" "${SCRIPT}" \
  --data_folder "${ROOT}" --work_dir ./outputs --log_tag "dtp_cal_${DATASET}" \
  --max_iters "${ITERS}" --seed 0 --use_tpe 1 --use_aar --use_hybrid 1 --use_lac 1 \
  --aar_topk "${TOPK}" --aar_lambda "${ATTR_WEIGHT}" "$@"
