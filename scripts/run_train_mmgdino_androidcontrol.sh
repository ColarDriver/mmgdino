#!/bin/bash
# Fine-tune MM-GDINO (MMDetection) on AndroidControl.
# This shell script is a thin launcher for scripts/train_mmgdino_androidcontrol.py

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
DATA_ROOT="${DATA_ROOT:-${REPO_ROOT}/data}"
GDINO_ROOT="${GDINO_ROOT:-${DATA_ROOT}/gdino}"

PYTHON_BIN="${PYTHON_BIN:-python}"
MMDET_ROOT="${MMDET_ROOT:-${REPO_ROOT}/mmdetection}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export CUDA_VISIBLE_DEVICES

TRAIN_JSONL="${TRAIN_JSONL:-${GDINO_ROOT}/androidcontrol_train.jsonl}"
VAL_JSONL="${VAL_JSONL:-${GDINO_ROOT}/androidcontrol_val.jsonl}"
IMG_ROOT="${IMG_ROOT:-${DATA_ROOT}/AndroidControl/tfrecord/images}"

MMGDINO_CKPT="${MMGDINO_CKPT:-${REPO_ROOT}/resources/grounding_dino_swin-l_pretrain_all-56d69e78.pth}"
TEXT_MODEL_NAME="${TEXT_MODEL_NAME:-${REPO_ROOT}/resources/bert-base-uncased}"

TMP_DATA_DIR="${TMP_DATA_DIR:-${REPO_ROOT}/data/mmgdino_data}"
TRAIN_JSONL_MM="${TRAIN_JSONL_MM:-${GDINO_ROOT}/androidcontrol_train_mmgdino_vg.jsonl}"
VAL_JSONL_MM="${VAL_JSONL_MM:-${GDINO_ROOT}/androidcontrol_val_mmgdino_vg.jsonl}"
MMDET_CFG_OUT="${MMDET_CFG_OUT:-${TMP_DATA_DIR}/mmgdino_androidcontrol_swinl_finetune.py}"

WORK_DIR="${WORK_DIR:-${REPO_ROOT}/outputs/mmgdino_androidcontrol_swinl}"

if [[ -z "${GPUS:-}" ]]; then
  IFS=',' read -ra _VISIBLE_DEVS <<< "${CUDA_VISIBLE_DEVICES}"
  GPUS="${#_VISIBLE_DEVS[@]}"
fi
NNODES="${NNODES:-1}"
NODE_RANK="${NODE_RANK:-0}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29600}"

BATCH_SIZE="${BATCH_SIZE:-1}"          # per GPU (single-GPU friendly default)
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-8}"
ENABLE_AMP="${ENABLE_AMP:-1}"
NUM_WORKERS="${NUM_WORKERS:-4}"        # per GPU
MAX_ITERS="${MAX_ITERS:-20000}"
SAVE_INTERVAL="${SAVE_INTERVAL:-500}"
LOG_INTERVAL="${LOG_INTERVAL:-50}"
LR="${LR:-5e-5}"
BACKBONE_LR_MULT="${BACKBONE_LR_MULT:-0.1}"
LANGUAGE_LR_MULT="${LANGUAGE_LR_MULT:-0.1}"
SEED="${SEED:-42}"
ENCODER_NUM_CP="${ENCODER_NUM_CP:-0}"  # requires fairscale if > 0
BACKBONE_WITH_CP="${BACKBONE_WITH_CP:-1}"
PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTORCH_CUDA_ALLOC_CONF

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "ERROR: python command not found: ${PYTHON_BIN}"
  exit 1
fi

"${PYTHON_BIN}" "${REPO_ROOT}/scripts/train_mmgdino_androidcontrol.py" \
  --python-bin "${PYTHON_BIN}" \
  --repo-root "${REPO_ROOT}" \
  --mmdet-root "${MMDET_ROOT}" \
  --train-jsonl "${TRAIN_JSONL}" \
  --val-jsonl "${VAL_JSONL}" \
  --img-root "${IMG_ROOT}" \
  --checkpoint "${MMGDINO_CKPT}" \
  --text-model-name "${TEXT_MODEL_NAME}" \
  --tmp-data-dir "${TMP_DATA_DIR}" \
  --train-jsonl-mm "${TRAIN_JSONL_MM}" \
  --val-jsonl-mm "${VAL_JSONL_MM}" \
  --cfg-out "${MMDET_CFG_OUT}" \
  --work-dir "${WORK_DIR}" \
  --batch-size "${BATCH_SIZE}" \
  --grad-accum-steps "${GRAD_ACCUM_STEPS}" \
  --amp "${ENABLE_AMP}" \
  --num-workers "${NUM_WORKERS}" \
  --max-iters "${MAX_ITERS}" \
  --save-interval "${SAVE_INTERVAL}" \
  --log-interval "${LOG_INTERVAL}" \
  --lr "${LR}" \
  --backbone-lr-mult "${BACKBONE_LR_MULT}" \
  --language-lr-mult "${LANGUAGE_LR_MULT}" \
  --seed "${SEED}" \
  --encoder-num-cp "${ENCODER_NUM_CP}" \
  --backbone-with-cp "${BACKBONE_WITH_CP}" \
  --gpus "${GPUS}" \
  --nnodes "${NNODES}" \
  --node-rank "${NODE_RANK}" \
  --master-addr "${MASTER_ADDR}" \
  --master-port "${MASTER_PORT}"
