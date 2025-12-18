#!/bin/bash

export OMP_NUM_THREADS=8

ROOT="${HOME}/fmri-fm"
cd $ROOT

# export all env variables
set -a
source .env
set +a

EXP_NAME="pretrain_mae"
EXP_DIR="experiments/${EXP_NAME}"

# fill with the name of your home folder on lightning
SHARE_USER=${SHARE_USER:-volunteer}
SHARE_DIR="/teamspace/gcs_folders/share/fmri-fm/${SHARE_USER}"
OUT_DIR="${SHARE_DIR}/${EXP_DIR}"

# save output to persistent shared storage
mkdir -p "${OUT_DIR}" 2>/dev/null
export WANDB_DIR="${OUT_DIR}"

# allow passing a config path as the first arg; default to stream pretrain
CFG_PATH=${1:-"src/flat_mae/config/stream_pretrain.yaml"}

uv run torchrun --standalone --nproc_per_node=1 \
    src/flat_mae/main_pretrain.py \
    --cfg-path "${CFG_PATH}" \
    --overrides \
    output_dir="${OUT_DIR}" \
    wandb_project="fMRI-MAE-recipe-tuning"
