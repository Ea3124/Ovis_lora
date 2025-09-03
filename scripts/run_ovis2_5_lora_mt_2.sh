#!/bin/bash
set -euo pipefail

# -------- Resolve paths (make it wrapper-agnostic) --------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OVIS_ROOT="$(realpath "${SCRIPT_DIR}/..")"               # third_party/ovis
WRAPPER_ROOT="$(realpath "${OVIS_ROOT}/../..")"          # deep-chal-ovis
TRAIN_PY="${OVIS_ROOT}/ovis/train/train.py"
DEEPSPEED_CFG="${DEEPSPEED_CFG:-zero3_cp.json}"
DEEPSPEED_CFG_PATH="${OVIS_ROOT}/scripts/zero_configs/${DEEPSPEED_CFG}"

# Ensure imports work from both wrapper and submodule
export PYTHONPATH="${WRAPPER_ROOT}:${OVIS_ROOT}:${PYTHONPATH:-}"

# -------- GPU selection (as you had) --------
GPUS_ENV="${GPUS:-}"
GPUS_ARG=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpus)   GPUS_ARG="$2"; shift 2;;
    --gpus=*) GPUS_ARG="${1#*=}"; shift;;
    *) shift;;
  esac
done
if [[ -n "$GPUS_ARG" ]]; then
  export CUDA_VISIBLE_DEVICES="$GPUS_ARG"
elif [[ -n "$GPUS_ENV" ]]; then
  export CUDA_VISIBLE_DEVICES="$GPUS_ENV"
fi

# Derive nproc from CUDA_VISIBLE_DEVICES
NPROC=${NPROC_PER_NODE:-$(python - <<'PY'
import os
s=os.environ.get("CUDA_VISIBLE_DEVICES")
print(len(s.split(',')) if s else 1)
PY
)}
echo "[GPU] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-'(all)'}; nproc_per_node=${NPROC}"

# -------- Core configs (same as yours; only DS path fixed) --------
EXPNAME="${0##*/}"; EXPNAME="${EXPNAME%.sh}"
MODEL="AIDC-AI/Ovis2.5-9B"
DATA_INFO_VERSION="datainfo"
DATA_NAME="my_dataset_train"
OUT="${WRAPPER_ROOT}/third_party/ovis/checkpoints/${EXPNAME}"
USE_LORA=1

CMDARG="--deepspeed ${DEEPSPEED_CFG_PATH} \
  --stage 3 \
  --data_info_version ${DATA_INFO_VERSION} \
  --data_name ${DATA_NAME} \
  --data_type conversation \
  --data_seed 5171 \
  --accepts_loss_kwargs True \
  --ovis_pretrained_path ${MODEL} \
  --attn_implementation flash_attention_2 \
  --single_image_min_pixels 600000 \
  --single_image_max_pixels 1000000 \
  --multimodal_max_length 2048 \
  --text_max_length 2048 \
  --output_dir ${OUT} \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 16 \
  --num_train_epochs 1 \
  --eval_strategy steps \
  --eval_steps 2000 \
  --save_strategy steps \
  --save_steps 2000 \
  --save_total_limit 2 \
  --learning_rate 1e-4 \
  --max_grad_norm 1.0 \
  --weight_decay 0.0 \
  --warmup_ratio 0.03 \
  --lr_scheduler_type cosine \
  --logging_steps 10 \
  --tf32 True \
  --bf16 True \
  --dataloader_num_workers 8 \
  --dataloader_drop_last True \
  --dataloader_persistent_workers True \
  --gradient_checkpointing True \
  --report_to none \
  --run_name ${EXPNAME}"

if [[ "${USE_LORA}" == "1" ]]; then
  CMDARG="${CMDARG} --train_modules lora"
else
  CMDARG="${CMDARG} --train_modules all --learning_rate 2e-5"
fi

echo "Training args:"
echo "${CMDARG}"

# (선택) 통신 충돌 방지
export MASTER_PORT=${MASTER_PORT:-29541}

# Final launch (note: use absolute TRAIN_PY)
torchrun --nproc_per_node=${NPROC} "${TRAIN_PY}" ${CMDARG}
