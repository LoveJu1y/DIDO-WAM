#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

# Use the caller's environment; optional activation is explicit.
if [[ -n "${CONDA_ENV:-}" ]]; then
  source "${CONDA_SH:?Set CONDA_SH when CONDA_ENV is used}"
  conda activate "${CONDA_ENV}"
fi

export DIFFSYNTH_MODEL_BASE_PATH="${ROOT_DIR}/checkpoints"
export DIFFSYNTH_SKIP_DOWNLOAD=true

TASK_NAME="${TASK_NAME:-robotwin_uncond_3cam384_action_only_dmd_objectaware_v2_1e-4}"
DATASET_DIR="${DATASET_DIR:-${POLICY_DATA_ROOT:?Set POLICY_DATA_ROOT}}"
TEXT_EMBEDDING_CACHE_DIR="${TEXT_EMBEDDING_CACHE_DIR:-${POLICY_TEXT_CACHE:?Set POLICY_TEXT_CACHE}}"
PROMPT_STYLE="${PROMPT_STYLE:-dido_progress_instruction}"
OVERWRITE="${OVERWRITE:-false}"
GPUS="${GPUS:-8}"
NNODES="${NNODES:-1}"
NODE_RANK="${NODE_RANK:-0}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29610}"
PRECOMPUTE_TEXT_DISTRIBUTED_BACKEND="${PRECOMPUTE_TEXT_DISTRIBUTED_BACKEND:-gloo}"
PRECOMPUTE_TEXT_FINAL_REDUCE="${PRECOMPUTE_TEXT_FINAL_REDUCE:-0}"
PRECOMPUTE_TEXT_FINAL_BARRIER="${PRECOMPUTE_TEXT_FINAL_BARRIER:-0}"
export PRECOMPUTE_TEXT_DISTRIBUTED_BACKEND
export PRECOMPUTE_TEXT_FINAL_REDUCE
export PRECOMPUTE_TEXT_FINAL_BARRIER

if [[ ! -d "${DATASET_DIR}" ]]; then
  echo "Missing RobotWin dataset dir: ${DATASET_DIR}" >&2
  exit 1
fi

if [[ ! -f "${DATASET_DIR}/meta/tasks.jsonl" ]]; then
  echo "Missing RobotWin tasks file: ${DATASET_DIR}/meta/tasks.jsonl" >&2
  exit 1
fi

if [[ ! -d "${ROOT_DIR}/checkpoints" ]]; then
  echo "Missing checkpoints dir: ${ROOT_DIR}/checkpoints" >&2
  exit 1
fi

mkdir -p "${TEXT_EMBEDDING_CACHE_DIR}"

PRECOMPUTE_ARGS=(
  task="${TASK_NAME}" \
  "data.train.dataset_dirs=[${DATASET_DIR}]" \
  "data.train.text_embedding_cache_dir=${TEXT_EMBEDDING_CACHE_DIR}" \
  "data.train.prompt_style=${PROMPT_STYLE}" \
  "data.val=null" \
  "model.video_dit_pretrained_path=null" \
  "model.loss.lambda_object_bbox_ft=0.0" \
  "model.loss.lambda_gripper_bbox_ft=0.0" \
  "model.loss.lambda_dino_v2_ft=0.0" \
  "model.loss.lambda_bbox_giou=0.0" \
  "+overwrite=${OVERWRITE}"
)

if [[ -n "${OVERRIDE_INSTRUCTION:-}" ]]; then
  PRECOMPUTE_ARGS+=("+override_instruction=${OVERRIDE_INSTRUCTION}")
fi

echo "[precompute-text] RobotWin progress-instruction text embedding cache"
echo "[precompute-text] dataset_dir=${DATASET_DIR}"
echo "[precompute-text] tasks=${DATASET_DIR}/meta/tasks.jsonl"
echo "[precompute-text] cache_dir=${TEXT_EMBEDDING_CACHE_DIR}"
echo "[precompute-text] prompt_style=${PROMPT_STYLE}"
echo "[precompute-text] overwrite=${OVERWRITE}"
echo "[precompute-text] distributed_backend=${PRECOMPUTE_TEXT_DISTRIBUTED_BACKEND}"
echo "[precompute-text] final_reduce=${PRECOMPUTE_TEXT_FINAL_REDUCE}"
echo "[precompute-text] final_barrier=${PRECOMPUTE_TEXT_FINAL_BARRIER}"
if [[ -n "${OVERRIDE_INSTRUCTION:-}" ]]; then
  echo "[precompute-text] override_instruction=${OVERRIDE_INSTRUCTION}"
else
  echo "[precompute-text] full dataset mode: this scans all task rows and encodes every unique prompt"
fi
echo "[precompute-text] torchrun nproc_per_node=${GPUS} nnodes=${NNODES} node_rank=${NODE_RANK} master=${MASTER_ADDR}:${MASTER_PORT}"

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  printf '[dry-run] torchrun --nproc_per_node %q --nnodes %q --node_rank %q --master_addr %q --master_port %q scripts/precompute_text_embeds.py' \
    "${GPUS}" "${NNODES}" "${NODE_RANK}" "${MASTER_ADDR}" "${MASTER_PORT}"
  printf ' %q' "${PRECOMPUTE_ARGS[@]}"
  printf '\n'
  exit 0
fi

torchrun \
  --nproc_per_node "${GPUS}" \
  --nnodes "${NNODES}" \
  --node_rank "${NODE_RANK}" \
  --master_addr "${MASTER_ADDR}" \
  --master_port "${MASTER_PORT}" \
  scripts/precompute_text_embeds.py \
  "${PRECOMPUTE_ARGS[@]}"
