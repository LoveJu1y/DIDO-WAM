#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

# Use the caller's environment; optional activation is explicit.
if [[ -n "${CONDA_ENV:-}" ]]; then
  source "${CONDA_SH:?Set CONDA_SH when CONDA_ENV is used}"
  conda activate "${CONDA_ENV}"
fi

export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"

TASK_CONFIG="${TASK_CONFIG:-libero_uncond_2cam224_action_only_dmd_objectaware_v2_1e-4}"
RUN_VARIANT="${RUN_VARIANT:-clean}"

case "${RUN_VARIANT}" in
  clean)
    DEFAULT_RUN_DIR="${ROOT_DIR}/runs/libero_uncond_2cam224_action_only_dmd_objectaware_v2_1e-4/2026-06-23_00-06-18_action_only_dmd_objectaware_v2"
    ;;
  blur)
    DEFAULT_RUN_DIR="${ROOT_DIR}/runs/libero_uncond_2cam224_action_only_dmd_objectaware_v2_1e-4/2026-06-23_00-06-09_action_only_dmd_objectaware_v2"
    ;;
  *)
    echo "Invalid RUN_VARIANT=${RUN_VARIANT}; expected clean or blur." >&2
    exit 1
    ;;
esac

RUN_DIR="${RUN_DIR:-${DEFAULT_RUN_DIR}}"
CKPT_PATH="${CKPT_PATH:-${RUN_DIR}/checkpoints/weights/step_032550.pt}"
STATS_PATH="${STATS_PATH:-${RUN_DIR}/dataset_stats.json}"
NUM_GPUS="${NUM_GPUS:-8}"
MAX_TASKS_PER_GPU="${MAX_TASKS_PER_GPU:-2}"
NUM_TRIALS="${NUM_TRIALS:-50}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/evaluate_results/libero/${TASK_CONFIG}/$(date +%Y%m%d_%H%M%S)_${RUN_VARIANT}_dmd_objectaware_v2_action_only}"
USE_CACHED_TEXT_CONTEXT="${USE_CACHED_TEXT_CONTEXT:-1}"
PROMPT_STYLE="${PROMPT_STYLE:-}"
TEXT_EMBEDDING_CACHE_DIR="${TEXT_EMBEDDING_CACHE_DIR:-}"
VIDEO_ATTENTION_MASK_MODE="${VIDEO_ATTENTION_MASK_MODE:-}"
VIDEO_CONDITION_MODE="${VIDEO_CONDITION_MODE:-}"
USE_PREDICTED_FUTURE_LATENT_CONDITION="${USE_PREDICTED_FUTURE_LATENT_CONDITION:-}"
VIDEO_CONDITION_NUM_INFERENCE_STEPS="${VIDEO_CONDITION_NUM_INFERENCE_STEPS:-}"
VIDEO_CONDITION_DENOISING_STEP_LIST="${VIDEO_CONDITION_DENOISING_STEP_LIST:-}"
VIDEO_CONDITION_TRAIN_NUM_STEPS="${VIDEO_CONDITION_TRAIN_NUM_STEPS:-}"
VIDEO_CONDITION_DETACH="${VIDEO_CONDITION_DETACH:-}"
MOT_VIDEO_KV_MERGE_ENABLED="${MOT_VIDEO_KV_MERGE_ENABLED:-}"
MOT_VIDEO_KV_MERGE_MODE="${MOT_VIDEO_KV_MERGE_MODE:-}"
MOT_VIDEO_KV_CAMERA_SPLIT_COLS="${MOT_VIDEO_KV_CAMERA_SPLIT_COLS:-}"
MOT_VIDEO_KV_FUTURE_TOPK_PER_CAMERA="${MOT_VIDEO_KV_FUTURE_TOPK_PER_CAMERA:-}"
MOT_VIDEO_KV_FUTURE_POOL_HW_PER_CAMERA="${MOT_VIDEO_KV_FUTURE_POOL_HW_PER_CAMERA:-}"
MOT_VIDEO_KV_FUTURE_TOPK_PER_FRAME="${MOT_VIDEO_KV_FUTURE_TOPK_PER_FRAME:-}"
MOT_VIDEO_KV_FUTURE_POOL_HW="${MOT_VIDEO_KV_FUTURE_POOL_HW:-}"
MOT_VIDEO_KV_FUTURE_POOL_REGIONS="${MOT_VIDEO_KV_FUTURE_POOL_REGIONS:-}"
MOT_VIDEO_KV_DYNAMIC_REFINE_REGION="${MOT_VIDEO_KV_DYNAMIC_REFINE_REGION:-}"
MOT_VIDEO_KV_SOFT_POOL_TOKENS_PER_CAMERA="${MOT_VIDEO_KV_SOFT_POOL_TOKENS_PER_CAMERA:-}"
MOT_VIDEO_KV_SOFT_POOL_TEMPERATURE="${MOT_VIDEO_KV_SOFT_POOL_TEMPERATURE:-}"
MOT_VIDEO_KV_SOFT_POOL_DYNAMIC_WEIGHT="${MOT_VIDEO_KV_SOFT_POOL_DYNAMIC_WEIGHT:-}"
MOT_VIDEO_KV_SOFT_POOL_SPATIAL_WEIGHT="${MOT_VIDEO_KV_SOFT_POOL_SPATIAL_WEIGHT:-}"
MOT_VIDEO_KV_SOFT_POOL_DYNAMIC_SIGMA="${MOT_VIDEO_KV_SOFT_POOL_DYNAMIC_SIGMA:-}"
MOT_VIDEO_KV_SOFT_POOL_SPATIAL_SIGMA="${MOT_VIDEO_KV_SOFT_POOL_SPATIAL_SIGMA:-}"

if [[ ! -f "${CKPT_PATH}" ]]; then
  echo "Missing checkpoint: ${CKPT_PATH}" >&2
  exit 1
fi

if [[ ! -f "${STATS_PATH}" ]]; then
  echo "Missing dataset stats: ${STATS_PATH}" >&2
  exit 1
fi

eval "$(
python - "${RUN_DIR}/config.yaml" <<'PY'
import sys
import json
import shlex
from pathlib import Path
from omegaconf import OmegaConf

config_path = Path(sys.argv[1])
if not config_path.is_file():
    raise SystemExit(f"Missing run config: {config_path}")
cfg = OmegaConf.load(config_path)

def render(value):
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (list, tuple)):
        return json.dumps(OmegaConf.to_container(value, resolve=True), separators=(",", ":"))
    if hasattr(value, "_metadata"):
        return json.dumps(OmegaConf.to_container(value, resolve=True), separators=(",", ":"))
    return str(value)

def emit(name, value):
    print(f"{name}={shlex.quote(render(value))}")

def render_hydra(value):
    if hasattr(value, "_metadata"):
        value = OmegaConf.to_container(value, resolve=True)
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, dict):
        return "{" + ",".join(f"{key}:{render_hydra(item)}" for key, item in value.items()) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(render_hydra(item) for item in value) + "]"
    return str(value)

def emit_hydra(name, value):
    print(f"{name}={shlex.quote(render_hydra(value))}")

path = cfg.model.get("video_dit_pretrained_path")
if path is None or str(path).strip() == "":
    raise SystemExit(f"Missing model.video_dit_pretrained_path in {config_path}")
emit("RUN_VIDEO_DIT_PRETRAINED_PATH", path)

data_train = cfg.get("data", {}).get("train", {})
video_cfg = cfg.model.get("video_dit_config", {})
loss_cfg = cfg.model.get("loss", {})
kv_cfg = cfg.model.get("mot_video_kv_merge", {})

emit("RUN_PROMPT_STYLE", data_train.get("prompt_style", "turbo_instruction"))
emit("RUN_TEXT_EMBEDDING_CACHE_DIR", data_train.get("text_embedding_cache_dir", ""))
emit("RUN_VIDEO_ATTENTION_MASK_MODE", video_cfg.get("video_attention_mask_mode", "object_prefix_current_frame_only"))
emit("RUN_VIDEO_CONDITION_MODE", loss_cfg.get("video_condition_mode", "predicted_latent_cache"))
emit("RUN_USE_PREDICTED_FUTURE_LATENT_CONDITION", loss_cfg.get("use_predicted_future_latent_condition", True))
emit("RUN_VIDEO_CONDITION_NUM_INFERENCE_STEPS", loss_cfg.get("video_condition_num_inference_steps", 1))
emit("RUN_VIDEO_CONDITION_DENOISING_STEP_LIST", loss_cfg.get("video_condition_denoising_step_list", "null"))
emit("RUN_VIDEO_CONDITION_TRAIN_NUM_STEPS", loss_cfg.get("video_condition_train_num_steps", "null"))
emit("RUN_VIDEO_CONDITION_DETACH", loss_cfg.get("video_condition_detach", False))

emit("RUN_MOT_VIDEO_KV_MERGE_ENABLED", kv_cfg.get("enabled", False))
emit("RUN_MOT_VIDEO_KV_MERGE_MODE", kv_cfg.get("mode", ""))
emit("RUN_MOT_VIDEO_KV_CAMERA_SPLIT_COLS", kv_cfg.get("camera_split_cols", "null"))
emit("RUN_MOT_VIDEO_KV_FUTURE_TOPK_PER_CAMERA", kv_cfg.get("future_topk_per_camera", "null"))
emit("RUN_MOT_VIDEO_KV_FUTURE_POOL_HW_PER_CAMERA", kv_cfg.get("future_pool_hw_per_camera", "null"))
emit("RUN_MOT_VIDEO_KV_FUTURE_TOPK_PER_FRAME", kv_cfg.get("future_topk_per_frame", "null"))
emit("RUN_MOT_VIDEO_KV_FUTURE_POOL_HW", kv_cfg.get("future_pool_hw", "null"))
emit_hydra("RUN_MOT_VIDEO_KV_FUTURE_POOL_REGIONS", kv_cfg.get("future_pool_regions", None))
emit_hydra("RUN_MOT_VIDEO_KV_DYNAMIC_REFINE_REGION", kv_cfg.get("dynamic_refine_region", None))
emit("RUN_MOT_VIDEO_KV_SOFT_POOL_TOKENS_PER_CAMERA", kv_cfg.get("soft_pool_tokens_per_camera", "null"))
emit("RUN_MOT_VIDEO_KV_SOFT_POOL_TEMPERATURE", kv_cfg.get("soft_pool_temperature", "null"))
emit("RUN_MOT_VIDEO_KV_SOFT_POOL_DYNAMIC_WEIGHT", kv_cfg.get("soft_pool_dynamic_weight", "null"))
emit("RUN_MOT_VIDEO_KV_SOFT_POOL_SPATIAL_WEIGHT", kv_cfg.get("soft_pool_spatial_weight", "null"))
emit("RUN_MOT_VIDEO_KV_SOFT_POOL_DYNAMIC_SIGMA", kv_cfg.get("soft_pool_dynamic_sigma", "null"))
emit("RUN_MOT_VIDEO_KV_SOFT_POOL_SPATIAL_SIGMA", kv_cfg.get("soft_pool_spatial_sigma", "null"))
PY
)"

VIDEO_DIT_PRETRAINED_PATH="${RUN_VIDEO_DIT_PRETRAINED_PATH}"
PROMPT_STYLE="${PROMPT_STYLE:-${RUN_PROMPT_STYLE}}"
TEXT_EMBEDDING_CACHE_DIR="${TEXT_EMBEDDING_CACHE_DIR:-${RUN_TEXT_EMBEDDING_CACHE_DIR}}"
VIDEO_ATTENTION_MASK_MODE="${VIDEO_ATTENTION_MASK_MODE:-${RUN_VIDEO_ATTENTION_MASK_MODE}}"
VIDEO_CONDITION_MODE="${VIDEO_CONDITION_MODE:-${RUN_VIDEO_CONDITION_MODE}}"
USE_PREDICTED_FUTURE_LATENT_CONDITION="${USE_PREDICTED_FUTURE_LATENT_CONDITION:-${RUN_USE_PREDICTED_FUTURE_LATENT_CONDITION}}"
VIDEO_CONDITION_NUM_INFERENCE_STEPS="${VIDEO_CONDITION_NUM_INFERENCE_STEPS:-${RUN_VIDEO_CONDITION_NUM_INFERENCE_STEPS}}"
VIDEO_CONDITION_DENOISING_STEP_LIST="${VIDEO_CONDITION_DENOISING_STEP_LIST:-${RUN_VIDEO_CONDITION_DENOISING_STEP_LIST}}"
VIDEO_CONDITION_TRAIN_NUM_STEPS="${VIDEO_CONDITION_TRAIN_NUM_STEPS:-${RUN_VIDEO_CONDITION_TRAIN_NUM_STEPS}}"
VIDEO_CONDITION_DETACH="${VIDEO_CONDITION_DETACH:-${RUN_VIDEO_CONDITION_DETACH}}"
MOT_VIDEO_KV_MERGE_ENABLED="${MOT_VIDEO_KV_MERGE_ENABLED:-${RUN_MOT_VIDEO_KV_MERGE_ENABLED}}"
MOT_VIDEO_KV_MERGE_MODE="${MOT_VIDEO_KV_MERGE_MODE:-${RUN_MOT_VIDEO_KV_MERGE_MODE}}"
MOT_VIDEO_KV_CAMERA_SPLIT_COLS="${MOT_VIDEO_KV_CAMERA_SPLIT_COLS:-${RUN_MOT_VIDEO_KV_CAMERA_SPLIT_COLS}}"
MOT_VIDEO_KV_FUTURE_TOPK_PER_CAMERA="${MOT_VIDEO_KV_FUTURE_TOPK_PER_CAMERA:-${RUN_MOT_VIDEO_KV_FUTURE_TOPK_PER_CAMERA}}"
MOT_VIDEO_KV_FUTURE_POOL_HW_PER_CAMERA="${MOT_VIDEO_KV_FUTURE_POOL_HW_PER_CAMERA:-${RUN_MOT_VIDEO_KV_FUTURE_POOL_HW_PER_CAMERA}}"
MOT_VIDEO_KV_FUTURE_TOPK_PER_FRAME="${MOT_VIDEO_KV_FUTURE_TOPK_PER_FRAME:-${RUN_MOT_VIDEO_KV_FUTURE_TOPK_PER_FRAME}}"
MOT_VIDEO_KV_FUTURE_POOL_HW="${MOT_VIDEO_KV_FUTURE_POOL_HW:-${RUN_MOT_VIDEO_KV_FUTURE_POOL_HW}}"
MOT_VIDEO_KV_FUTURE_POOL_REGIONS="${MOT_VIDEO_KV_FUTURE_POOL_REGIONS:-${RUN_MOT_VIDEO_KV_FUTURE_POOL_REGIONS}}"
MOT_VIDEO_KV_DYNAMIC_REFINE_REGION="${MOT_VIDEO_KV_DYNAMIC_REFINE_REGION:-${RUN_MOT_VIDEO_KV_DYNAMIC_REFINE_REGION}}"
MOT_VIDEO_KV_SOFT_POOL_TOKENS_PER_CAMERA="${MOT_VIDEO_KV_SOFT_POOL_TOKENS_PER_CAMERA:-${RUN_MOT_VIDEO_KV_SOFT_POOL_TOKENS_PER_CAMERA}}"
MOT_VIDEO_KV_SOFT_POOL_TEMPERATURE="${MOT_VIDEO_KV_SOFT_POOL_TEMPERATURE:-${RUN_MOT_VIDEO_KV_SOFT_POOL_TEMPERATURE}}"
MOT_VIDEO_KV_SOFT_POOL_DYNAMIC_WEIGHT="${MOT_VIDEO_KV_SOFT_POOL_DYNAMIC_WEIGHT:-${RUN_MOT_VIDEO_KV_SOFT_POOL_DYNAMIC_WEIGHT}}"
MOT_VIDEO_KV_SOFT_POOL_SPATIAL_WEIGHT="${MOT_VIDEO_KV_SOFT_POOL_SPATIAL_WEIGHT:-${RUN_MOT_VIDEO_KV_SOFT_POOL_SPATIAL_WEIGHT}}"
MOT_VIDEO_KV_SOFT_POOL_DYNAMIC_SIGMA="${MOT_VIDEO_KV_SOFT_POOL_DYNAMIC_SIGMA:-${RUN_MOT_VIDEO_KV_SOFT_POOL_DYNAMIC_SIGMA}}"
MOT_VIDEO_KV_SOFT_POOL_SPATIAL_SIGMA="${MOT_VIDEO_KV_SOFT_POOL_SPATIAL_SIGMA:-${RUN_MOT_VIDEO_KV_SOFT_POOL_SPATIAL_SIGMA}}"

if [[ ! -f "${VIDEO_DIT_PRETRAINED_PATH}" ]]; then
  echo "Missing video DiT pretrained path from run config: ${VIDEO_DIT_PRETRAINED_PATH}" >&2
  exit 1
fi

if [[ "${USE_CACHED_TEXT_CONTEXT}" == "1" && -z "${TEXT_EMBEDDING_CACHE_DIR}" ]]; then
  echo "USE_CACHED_TEXT_CONTEXT=1 requires TEXT_EMBEDDING_CACHE_DIR or data.train.text_embedding_cache_dir in run config." >&2
  exit 1
fi

EXTRA_ARGS=(
  "model.video_dit_pretrained_path=${VIDEO_DIT_PRETRAINED_PATH}"
  "model.loss.lambda_object_bbox_ft=0.0"
  "model.loss.lambda_gripper_bbox_ft=0.0"
  "model.loss.lambda_dino_v2_ft=0.0"
  "model.loss.lambda_bbox_giou=0.0"
  "model.loss.object_dino_online=false"
  "model.loss.require_object_targets=false"
  "data.train.return_sample_metadata=false"
  "data.train.return_object_gripper_bbox_traj=false"
  "data.train.require_object_gripper_bbox_traj=false"
  "data.train.prompt_style=${PROMPT_STYLE}"
  "data.train.text_embedding_cache_dir=${TEXT_EMBEDDING_CACHE_DIR}"
  "EVALUATION.prompt_style=${PROMPT_STYLE}"
  "EVALUATION.text_embedding_cache_dir=${TEXT_EMBEDDING_CACHE_DIR}"
  "model.video_dit_config.video_attention_mask_mode=${VIDEO_ATTENTION_MASK_MODE}"
  "model.loss.video_condition_mode=${VIDEO_CONDITION_MODE}"
  "model.loss.use_predicted_future_latent_condition=${USE_PREDICTED_FUTURE_LATENT_CONDITION}"
  "model.loss.video_condition_num_inference_steps=${VIDEO_CONDITION_NUM_INFERENCE_STEPS}"
  "model.loss.video_condition_denoising_step_list=${VIDEO_CONDITION_DENOISING_STEP_LIST}"
  "model.loss.video_condition_train_num_steps=${VIDEO_CONDITION_TRAIN_NUM_STEPS}"
  "model.loss.video_condition_detach=${VIDEO_CONDITION_DETACH}"
  "model.mot_video_kv_merge.enabled=${MOT_VIDEO_KV_MERGE_ENABLED}"
  "model.mot_video_kv_merge.mode=${MOT_VIDEO_KV_MERGE_MODE}"
  "model.mot_video_kv_merge.camera_split_cols=${MOT_VIDEO_KV_CAMERA_SPLIT_COLS}"
  "model.mot_video_kv_merge.future_topk_per_camera=${MOT_VIDEO_KV_FUTURE_TOPK_PER_CAMERA}"
  "model.mot_video_kv_merge.future_pool_hw_per_camera=${MOT_VIDEO_KV_FUTURE_POOL_HW_PER_CAMERA}"
  "model.mot_video_kv_merge.future_topk_per_frame=${MOT_VIDEO_KV_FUTURE_TOPK_PER_FRAME}"
  "model.mot_video_kv_merge.future_pool_hw=${MOT_VIDEO_KV_FUTURE_POOL_HW}"
  "model.mot_video_kv_merge.future_pool_regions=${MOT_VIDEO_KV_FUTURE_POOL_REGIONS}"
  "model.mot_video_kv_merge.dynamic_refine_region=${MOT_VIDEO_KV_DYNAMIC_REFINE_REGION}"
  "model.mot_video_kv_merge.soft_pool_tokens_per_camera=${MOT_VIDEO_KV_SOFT_POOL_TOKENS_PER_CAMERA}"
  "model.mot_video_kv_merge.soft_pool_temperature=${MOT_VIDEO_KV_SOFT_POOL_TEMPERATURE}"
  "model.mot_video_kv_merge.soft_pool_dynamic_weight=${MOT_VIDEO_KV_SOFT_POOL_DYNAMIC_WEIGHT}"
  "model.mot_video_kv_merge.soft_pool_spatial_weight=${MOT_VIDEO_KV_SOFT_POOL_SPATIAL_WEIGHT}"
  "model.mot_video_kv_merge.soft_pool_dynamic_sigma=${MOT_VIDEO_KV_SOFT_POOL_DYNAMIC_SIGMA}"
  "model.mot_video_kv_merge.soft_pool_spatial_sigma=${MOT_VIDEO_KV_SOFT_POOL_SPATIAL_SIGMA}"
)

if [[ "${USE_CACHED_TEXT_CONTEXT}" == "1" ]]; then
  EXTRA_ARGS+=(
    "EVALUATION.use_cached_text_context=true"
    "model.load_text_encoder=false"
  )
else
  EXTRA_ARGS+=(
    "EVALUATION.use_cached_text_context=false"
    "model.load_text_encoder=true"
  )
fi

EXTRA_ARGS+=("$@")

echo "[eval-v2] task=${TASK_CONFIG}"
echo "[eval-v2] variant=${RUN_VARIANT}"
echo "[eval-v2] run_dir=${RUN_DIR}"
echo "[eval-v2] ckpt=${CKPT_PATH}"
echo "[eval-v2] stats=${STATS_PATH}"
echo "[eval-v2] video_dit_pretrained_path=${VIDEO_DIT_PRETRAINED_PATH}"
echo "[eval-v2] num_gpus=${NUM_GPUS} max_tasks_per_gpu=${MAX_TASKS_PER_GPU} num_trials=${NUM_TRIALS}"
echo "[eval-v2] output_dir=${OUTPUT_DIR}"
echo "[eval-v2] use_cached_text_context=${USE_CACHED_TEXT_CONTEXT}"
echo "[eval-v2] prompt_style=${PROMPT_STYLE}"
echo "[eval-v2] text_embedding_cache_dir=${TEXT_EMBEDDING_CACHE_DIR}"
echo "[eval-v2] video_attention_mask_mode=${VIDEO_ATTENTION_MASK_MODE}"
echo "[eval-v2] video_condition_mode=${VIDEO_CONDITION_MODE}"
echo "[eval-v2] video_condition_num_inference_steps=${VIDEO_CONDITION_NUM_INFERENCE_STEPS}"
echo "[eval-v2] video_condition_denoising_step_list=${VIDEO_CONDITION_DENOISING_STEP_LIST}"
echo "[eval-v2] use_predicted_future_latent_condition=${USE_PREDICTED_FUTURE_LATENT_CONDITION}"
echo "[eval-v2] mot_video_kv_merge.enabled=${MOT_VIDEO_KV_MERGE_ENABLED}"
echo "[eval-v2] mot_video_kv_merge.mode=${MOT_VIDEO_KV_MERGE_MODE}"
echo "[eval-v2] mot_video_kv_merge.dynamic_refine_region=${MOT_VIDEO_KV_DYNAMIC_REFINE_REGION}"
echo "[eval-v2] mot_video_kv_merge.future_pool_regions=${MOT_VIDEO_KV_FUTURE_POOL_REGIONS}"
echo "[eval-v2] mot_video_kv_merge.soft_pool_tokens_per_camera=${MOT_VIDEO_KV_SOFT_POOL_TOKENS_PER_CAMERA}"

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  printf '[dry-run] python experiments/libero/run_libero_manager.py task=%q ckpt=%q' "${TASK_CONFIG}" "${CKPT_PATH}"
  printf ' %q' \
    "EVALUATION.dataset_stats_path=${STATS_PATH}" \
    "EVALUATION.num_trials=${NUM_TRIALS}" \
    "EVALUATION.output_dir=${OUTPUT_DIR}" \
    "MULTIRUN.num_gpus=${NUM_GPUS}" \
    "MULTIRUN.max_tasks_per_gpu=${MAX_TASKS_PER_GPU}"
  printf ' %q' "${EXTRA_ARGS[@]}"
  printf '\n'
  exit 0
fi

python experiments/libero/run_libero_manager.py \
  task="${TASK_CONFIG}" \
  ckpt="${CKPT_PATH}" \
  EVALUATION.dataset_stats_path="${STATS_PATH}" \
  EVALUATION.num_trials="${NUM_TRIALS}" \
  EVALUATION.output_dir="${OUTPUT_DIR}" \
  MULTIRUN.num_gpus="${NUM_GPUS}" \
  MULTIRUN.max_tasks_per_gpu="${MAX_TASKS_PER_GPU}" \
  "${EXTRA_ARGS[@]}"
