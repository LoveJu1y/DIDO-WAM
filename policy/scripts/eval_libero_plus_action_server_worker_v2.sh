#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

PYTHON_BIN="${PYTHON_BIN:-$(command -v python)}"
CONDA_ENV="${CONDA_ENV:-}"
LIBERO_PLUS_CONFIG_PATH="${LIBERO_PLUS_CONFIG_PATH:?Set the LIBERO Plus configuration directory}"
LIBERO_PLUS_MAGICK_LIB="${LIBERO_PLUS_MAGICK_LIB:-}"

export LIBERO_CONFIG_PATH="${LIBERO_PLUS_CONFIG_PATH}"
export WORKER_LD_LIBRARY_PATH="${LIBERO_PLUS_MAGICK_LIB}:${LD_LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="${WORKER_LD_LIBRARY_PATH}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export PYTHON_BIN CONDA_ENV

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
TASK_SUITES="${TASK_SUITES:-libero_10,libero_goal,libero_spatial,libero_object}"
MAX_TASKS_PER_SUITE="${MAX_TASKS_PER_SUITE:-}"
NUM_TRIALS="${NUM_TRIALS:-1}"
NUM_GPUS="${NUM_GPUS:-1}"
SERVERS_PER_GPU="${SERVERS_PER_GPU:-3}"
WORKERS_PER_SERVER="${WORKERS_PER_SERVER:-4}"
BASE_PORT="${BASE_PORT:-18100}"
SERVER_READY_TIMEOUT="${SERVER_READY_TIMEOUT:-900}"
ACTION_SERVER_TIMEOUT="${ACTION_SERVER_TIMEOUT:-900}"
USE_CACHED_TEXT_CONTEXT="${USE_CACHED_TEXT_CONTEXT:-0}"
RESUME_EVAL="${RESUME_EVAL:-1}"
CREATE_TASKS_ONLY="${CREATE_TASKS_ONLY:-0}"
PROMPT_STYLE="${PROMPT_STYLE:-}"
TEXT_EMBEDDING_CACHE_DIR="${TEXT_EMBEDDING_CACHE_DIR:-}"
VIDEO_ATTENTION_MASK_MODE="${VIDEO_ATTENTION_MASK_MODE:-}"
VIDEO_CONDITION_MODE="${VIDEO_CONDITION_MODE:-}"
USE_PREDICTED_FUTURE_LATENT_CONDITION="${USE_PREDICTED_FUTURE_LATENT_CONDITION:-}"
VIDEO_CONDITION_NUM_INFERENCE_STEPS="${VIDEO_CONDITION_NUM_INFERENCE_STEPS:-}"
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
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/evaluate_results/libero_plus/${TASK_CONFIG}/$(date +%Y%m%d_%H%M%S)_${RUN_VARIANT}_server_worker_s${SERVERS_PER_GPU}w${WORKERS_PER_SERVER}}"
SESSION_NAME="${SESSION_NAME:-libero_plus_sw_eval}"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Missing executable python: ${PYTHON_BIN}" >&2
  exit 1
fi
if [[ ! -f "${CKPT_PATH}" ]]; then
  echo "Missing checkpoint: ${CKPT_PATH}" >&2
  exit 1
fi
if [[ ! -f "${STATS_PATH}" ]]; then
  echo "Missing dataset stats: ${STATS_PATH}" >&2
  exit 1
fi

VIDEO_DIT_PRETRAINED_PATH="$("${PYTHON_BIN}" - "${RUN_DIR}/config.yaml" <<'PY'
import sys
from pathlib import Path
from omegaconf import OmegaConf

config_path = Path(sys.argv[1])
if not config_path.is_file():
    raise SystemExit(f"Missing run config: {config_path}")
cfg = OmegaConf.load(config_path)
path = cfg.model.get("video_dit_pretrained_path")
if path is None or str(path).strip() == "":
    print("null")
else:
    print(path)
PY
)"

eval "$(${PYTHON_BIN} - "${RUN_DIR}/config.yaml" <<'PY'
import sys
import json
import shlex
from pathlib import Path
from omegaconf import OmegaConf

cfg = OmegaConf.load(Path(sys.argv[1]))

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

def emit(name, value, hydra=False):
    value = render_hydra(value) if hydra else render(value)
    print(f"{name}={shlex.quote(value)}")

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
emit("RUN_VIDEO_CONDITION_DETACH", loss_cfg.get("video_condition_detach", False))
emit("RUN_MOT_VIDEO_KV_MERGE_ENABLED", kv_cfg.get("enabled", False))
emit("RUN_MOT_VIDEO_KV_MERGE_MODE", kv_cfg.get("mode", ""))
emit("RUN_MOT_VIDEO_KV_CAMERA_SPLIT_COLS", kv_cfg.get("camera_split_cols", "null"))
emit("RUN_MOT_VIDEO_KV_FUTURE_TOPK_PER_CAMERA", kv_cfg.get("future_topk_per_camera", "null"))
emit("RUN_MOT_VIDEO_KV_FUTURE_POOL_HW_PER_CAMERA", kv_cfg.get("future_pool_hw_per_camera", "null"))
emit("RUN_MOT_VIDEO_KV_FUTURE_TOPK_PER_FRAME", kv_cfg.get("future_topk_per_frame", "null"))
emit("RUN_MOT_VIDEO_KV_FUTURE_POOL_HW", kv_cfg.get("future_pool_hw", "null"))
emit("RUN_MOT_VIDEO_KV_FUTURE_POOL_REGIONS", kv_cfg.get("future_pool_regions", None), hydra=True)
emit("RUN_MOT_VIDEO_KV_DYNAMIC_REFINE_REGION", kv_cfg.get("dynamic_refine_region", None), hydra=True)
emit("RUN_MOT_VIDEO_KV_SOFT_POOL_TOKENS_PER_CAMERA", kv_cfg.get("soft_pool_tokens_per_camera", "null"))
emit("RUN_MOT_VIDEO_KV_SOFT_POOL_TEMPERATURE", kv_cfg.get("soft_pool_temperature", "null"))
emit("RUN_MOT_VIDEO_KV_SOFT_POOL_DYNAMIC_WEIGHT", kv_cfg.get("soft_pool_dynamic_weight", "null"))
emit("RUN_MOT_VIDEO_KV_SOFT_POOL_SPATIAL_WEIGHT", kv_cfg.get("soft_pool_spatial_weight", "null"))
emit("RUN_MOT_VIDEO_KV_SOFT_POOL_DYNAMIC_SIGMA", kv_cfg.get("soft_pool_dynamic_sigma", "null"))
emit("RUN_MOT_VIDEO_KV_SOFT_POOL_SPATIAL_SIGMA", kv_cfg.get("soft_pool_spatial_sigma", "null"))
PY
)"

PROMPT_STYLE="${PROMPT_STYLE:-${RUN_PROMPT_STYLE}}"
TEXT_EMBEDDING_CACHE_DIR="${TEXT_EMBEDDING_CACHE_DIR:-${RUN_TEXT_EMBEDDING_CACHE_DIR}}"
VIDEO_ATTENTION_MASK_MODE="${VIDEO_ATTENTION_MASK_MODE:-${RUN_VIDEO_ATTENTION_MASK_MODE}}"
VIDEO_CONDITION_MODE="${VIDEO_CONDITION_MODE:-${RUN_VIDEO_CONDITION_MODE}}"
USE_PREDICTED_FUTURE_LATENT_CONDITION="${USE_PREDICTED_FUTURE_LATENT_CONDITION:-${RUN_USE_PREDICTED_FUTURE_LATENT_CONDITION}}"
VIDEO_CONDITION_NUM_INFERENCE_STEPS="${VIDEO_CONDITION_NUM_INFERENCE_STEPS:-${RUN_VIDEO_CONDITION_NUM_INFERENCE_STEPS}}"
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

if [[ "${VIDEO_DIT_PRETRAINED_PATH}" != "null" && ! -f "${VIDEO_DIT_PRETRAINED_PATH}" ]]; then
  echo "Missing video DiT pretrained path from run config: ${VIDEO_DIT_PRETRAINED_PATH}" >&2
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
  EXTRA_ARGS+=("EVALUATION.use_cached_text_context=true" "model.load_text_encoder=false")
else
  EXTRA_ARGS+=("EVALUATION.use_cached_text_context=false" "model.load_text_encoder=true")
fi
EXTRA_ARGS+=("$@")

TOTAL_SERVERS=$((NUM_GPUS * SERVERS_PER_GPU))
TOTAL_WORKERS=$((TOTAL_SERVERS * WORKERS_PER_SERVER))
TASK_DIR="${OUTPUT_DIR}/server_worker_tasks"
LOG_DIR="${OUTPUT_DIR}/server_worker_logs"
STATUS_DIR="${OUTPUT_DIR}/server_worker_status"
OVERRIDE_FILE="${OUTPUT_DIR}/hydra_overrides.sh"
mkdir -p "${TASK_DIR}" "${LOG_DIR}" "${STATUS_DIR}"
rm -f "${STATUS_DIR}"/worker_*.status 2>/dev/null || true

{
  printf '%s\n' 'EXTRA_ARGS=('
  printf '  %q\n' "${EXTRA_ARGS[@]}"
  printf '%s\n' ')'
} > "${OVERRIDE_FILE}"

TASK_FILE="${OUTPUT_DIR}/tasks.txt"

echo "[libero-plus-sw] task=${TASK_CONFIG}"
echo "[libero-plus-sw] variant=${RUN_VARIANT}"
echo "[libero-plus-sw] run_dir=${RUN_DIR}"
echo "[libero-plus-sw] ckpt=${CKPT_PATH}"
echo "[libero-plus-sw] stats=${STATS_PATH}"
echo "[libero-plus-sw] video_dit_pretrained_path=${VIDEO_DIT_PRETRAINED_PATH}"
echo "[libero-plus-sw] suites=${TASK_SUITES}"
echo "[libero-plus-sw] max_tasks_per_suite=${MAX_TASKS_PER_SUITE:-<all>}"
echo "[libero-plus-sw] num_gpus=${NUM_GPUS} servers_per_gpu=${SERVERS_PER_GPU} workers_per_server=${WORKERS_PER_SERVER}"
echo "[libero-plus-sw] total_servers=${TOTAL_SERVERS} total_workers=${TOTAL_WORKERS}"
echo "[libero-plus-sw] num_trials=${NUM_TRIALS}"
echo "[libero-plus-sw] resume_eval=${RESUME_EVAL}"
echo "[libero-plus-sw] output_dir=${OUTPUT_DIR}"
echo "[libero-plus-sw] prompt_style=${PROMPT_STYLE}"
echo "[libero-plus-sw] video_attention_mask_mode=${VIDEO_ATTENTION_MASK_MODE}"
echo "[libero-plus-sw] video_condition_mode=${VIDEO_CONDITION_MODE}"
echo "[libero-plus-sw] use_predicted_future_latent_condition=${USE_PREDICTED_FUTURE_LATENT_CONDITION}"
echo "[libero-plus-sw] video_condition_num_inference_steps=${VIDEO_CONDITION_NUM_INFERENCE_STEPS}"
echo "[libero-plus-sw] video_condition_detach=${VIDEO_CONDITION_DETACH}"
echo "[libero-plus-sw] mot_video_kv_merge.enabled=${MOT_VIDEO_KV_MERGE_ENABLED}"
echo "[libero-plus-sw] mot_video_kv_merge.mode=${MOT_VIDEO_KV_MERGE_MODE}"
echo "[libero-plus-sw] mot_video_kv_merge.dynamic_refine_region=${MOT_VIDEO_KV_DYNAMIC_REFINE_REGION}"
echo "[libero-plus-sw] mot_video_kv_merge.future_pool_regions=${MOT_VIDEO_KV_FUTURE_POOL_REGIONS}"
echo "[libero-plus-sw] base_port=${BASE_PORT}"
echo "[libero-plus-sw] python=${PYTHON_BIN}"
echo "[libero-plus-sw] libero_config_path=${LIBERO_CONFIG_PATH}"
echo "[libero-plus-sw] worker_ld_library_path=${WORKER_LD_LIBRARY_PATH}"

CREATE_ONLY_OUT="${OUTPUT_DIR}/create_tasks.log"
env -u RANK -u WORLD_SIZE -u LOCAL_RANK -u MASTER_ADDR -u MASTER_PORT \
  "${PYTHON_BIN}" experiments/libero/run_libero_manager.py \
    task="${TASK_CONFIG}" \
    ckpt="${CKPT_PATH}" \
    EVALUATION.dataset_stats_path="${STATS_PATH}" \
    EVALUATION.num_trials="${NUM_TRIALS}" \
    EVALUATION.output_dir="${OUTPUT_DIR}" \
    MULTIRUN.task_file="${TASK_FILE}" \
    MULTIRUN.task_suite_names="[${TASK_SUITES}]" \
    MULTIRUN.max_tasks_per_suite="${MAX_TASKS_PER_SUITE:-null}" \
    MULTIRUN.create_only=true \
    "${EXTRA_ARGS[@]}" > "${CREATE_ONLY_OUT}" 2>&1

if [[ ! -s "${TASK_FILE}" ]]; then
  echo "Task file was not created: ${TASK_FILE}" >&2
  cat "${CREATE_ONLY_OUT}" >&2
  exit 1
fi

if [[ "${CREATE_TASKS_ONLY}" == "1" ]]; then
  echo "[libero-plus-sw] create_tasks_only=1; task list and manager config are ready."
  exit 0
fi

"${PYTHON_BIN}" - "${TASK_FILE}" "${TASK_DIR}" "${TOTAL_WORKERS}" <<'PY'
import sys
from pathlib import Path

task_file = Path(sys.argv[1])
task_dir = Path(sys.argv[2])
total_workers = int(sys.argv[3])
tasks = [line.strip() for line in task_file.read_text().splitlines() if line.strip()]
for worker_idx in range(total_workers):
    out = task_dir / f"worker_{worker_idx:04d}.txt"
    shard = tasks[worker_idx::total_workers]
    out.write_text("\n".join(shard) + ("\n" if shard else ""))
print(f"split {len(tasks)} tasks over {total_workers} workers")
PY

worker_setup="true"
if [[ -n "${CONDA_ENV}" ]]; then
  worker_setup="${worker_setup} && source '${CONDA_SH:?Set CONDA_SH when CONDA_ENV is used}' && conda activate ${CONDA_ENV}"
fi
worker_setup="${worker_setup} && unset RANK WORLD_SIZE LOCAL_RANK MASTER_ADDR MASTER_PORT PET_NNODES PET_NODE_RANK PET_WORLD_SIZE PET_MASTER_ADDR PET_MASTER_PORT"
worker_setup="${worker_setup} && cd ${ROOT_DIR}"
worker_setup="${worker_setup} && export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}"
worker_setup="${worker_setup} && export DIFFSYNTH_MODEL_BASE_PATH='${ROOT_DIR}/checkpoints' DIFFSYNTH_SKIP_DOWNLOAD=true"
worker_setup="${worker_setup} && source '${OVERRIDE_FILE}'"
worker_setup="${worker_setup} && export LIBERO_CONFIG_PATH=${LIBERO_CONFIG_PATH}"
worker_setup="${worker_setup} && export LD_LIBRARY_PATH=${WORKER_LD_LIBRARY_PATH}"
worker_setup="${worker_setup} && export MUJOCO_GL=${MUJOCO_GL} && export PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM}"
worker_setup="${worker_setup} && export DIDO_EVAL_RESUME=${RESUME_EVAL}"

for name in RANK WORLD_SIZE LOCAL_RANK MASTER_ADDR MASTER_PORT PET_NNODES PET_NODE_RANK PET_WORLD_SIZE PET_MASTER_ADDR PET_MASTER_PORT; do
  tmux set-environment -gu "${name}" 2>/dev/null || true
done
if tmux has-session -t "${SESSION_NAME}" 2>/dev/null; then
  tmux kill-session -t "${SESSION_NAME}"
fi
tmux new-session -d -s "${SESSION_NAME}" -n control

wait_for_server() {
  local port="$1"
  local deadline=$((SECONDS + SERVER_READY_TIMEOUT))
  while (( SECONDS < deadline )); do
    if "${PYTHON_BIN}" - "${port}" <<'PY' >/dev/null 2>&1
import sys
from experiments.libero.action_server_rpc import request
port = int(sys.argv[1])
resp = request("127.0.0.1", port, {"cmd": "ping"}, timeout_s=5)
raise SystemExit(0 if resp.get("ok") else 1)
PY
    then
      return 0
    fi
    sleep 5
  done
  return 1
}

declare -a SERVER_PORTS
server_global_idx=0
for ((gpu_idx=0; gpu_idx<NUM_GPUS; gpu_idx++)); do
  for ((server_idx=0; server_idx<SERVERS_PER_GPU; server_idx++)); do
    port=$((BASE_PORT + gpu_idx * 100 + server_idx))
    SERVER_PORTS[server_global_idx]="${port}"
    log_file="${LOG_DIR}/server_gpu${gpu_idx}_s${server_idx}_port${port}.log"
    tmux new-window -t "${SESSION_NAME}" -n "srv_g${gpu_idx}_${server_idx}"
    tmux send-keys -t "${SESSION_NAME}:srv_g${gpu_idx}_${server_idx}" \
      "${worker_setup} && DIDO_ACTION_SERVER_HOST=127.0.0.1 DIDO_ACTION_SERVER_PORT=${port} DIDO_ACTION_SERVER_ID=g${gpu_idx}s${server_idx} CUDA_VISIBLE_DEVICES=${gpu_idx} ${PYTHON_BIN} experiments/libero/eval_libero_action_server.py task=${TASK_CONFIG} ckpt=${CKPT_PATH} EVALUATION.dataset_stats_path=${STATS_PATH} gpu_id=${gpu_idx} \"\${EXTRA_ARGS[@]}\" > '${log_file}' 2>&1" C-m
    echo "[libero-plus-sw] launched server gpu=${gpu_idx} server=${server_idx} port=${port} log=${log_file}"
    server_global_idx=$((server_global_idx + 1))
  done
done

for port in "${SERVER_PORTS[@]}"; do
  if ! wait_for_server "${port}"; then
    echo "Server did not become ready on port ${port}" >&2
    tail -120 "${LOG_DIR}"/server_*_port"${port}".log >&2 || true
    tmux kill-session -t "${SESSION_NAME}" || true
    exit 1
  fi
  echo "[libero-plus-sw] server ready port=${port}"
done

worker_global_idx=0
for ((server_global_idx=0; server_global_idx<TOTAL_SERVERS; server_global_idx++)); do
  port="${SERVER_PORTS[server_global_idx]}"
  gpu_idx=$((server_global_idx / SERVERS_PER_GPU))
  server_idx=$((server_global_idx % SERVERS_PER_GPU))
  for ((worker_local_idx=0; worker_local_idx<WORKERS_PER_SERVER; worker_local_idx++)); do
    task_shard="${TASK_DIR}/worker_$(printf '%04d' "${worker_global_idx}").txt"
    if [[ ! -s "${task_shard}" ]]; then
      echo "[libero-plus-sw] skip empty worker shard idx=${worker_global_idx}"
      worker_global_idx=$((worker_global_idx + 1))
      continue
    fi
    worker_id="g${gpu_idx}s${server_idx}w${worker_local_idx}"
    # Match the working LIBERO Plus EGL device mapping used by the IDM launcher.
    worker_cuda_visible="${gpu_idx},0"
    if [[ "${gpu_idx}" == "0" ]]; then
      worker_cuda_visible="0"
    fi
    log_file="${LOG_DIR}/worker_${worker_id}.log"
    status_file="${STATUS_DIR}/worker_${worker_id}.status"
    tmux new-window -t "${SESSION_NAME}" -n "w_${worker_id}"
    tmux send-keys -t "${SESSION_NAME}:w_${worker_id}" \
      "${worker_setup} && STATUS_FILE='${status_file}' LOG_FILE='${log_file}' && MUJOCO_EGL_DEVICE_ID=0 DIDO_ACTION_SERVER_HOST=127.0.0.1 DIDO_ACTION_SERVER_PORT=${port} DIDO_ACTION_SERVER_TIMEOUT=${ACTION_SERVER_TIMEOUT} DIDO_WORKER_TASK_FILE='${task_shard}' DIDO_WORKER_ID='${worker_id}' CUDA_VISIBLE_DEVICES=${worker_cuda_visible} ${PYTHON_BIN} experiments/libero/eval_libero_action_worker.py task=${TASK_CONFIG} ckpt=${CKPT_PATH} EVALUATION.dataset_stats_path=${STATS_PATH} EVALUATION.num_trials=${NUM_TRIALS} EVALUATION.output_dir=${OUTPUT_DIR} gpu_id=${gpu_idx} \"\${EXTRA_ARGS[@]}\" > \"\$LOG_FILE\" 2>&1; rc=\$?; echo \"\$rc\" > \"\$STATUS_FILE\"" C-m
    echo "[libero-plus-sw] launched worker=${worker_id} server_port=${port} tasks=$(wc -l < "${task_shard}") log=${log_file}"
    worker_global_idx=$((worker_global_idx + 1))
  done
done

echo "[libero-plus-sw] all workers launched in tmux session ${SESSION_NAME}"
echo "[libero-plus-sw] attach with: tmux attach -t ${SESSION_NAME}"

while true; do
  total_status=$(find "${STATUS_DIR}" -type f -name 'worker_*.status' | wc -l)
  total_expected=$(find "${TASK_DIR}" -type f -name 'worker_*.txt' -size +0c | wc -l)
  failures=0
  for status in "${STATUS_DIR}"/worker_*.status; do
    [[ -e "${status}" ]] || continue
    rc="$(cat "${status}")"
    [[ "${rc}" == "0" ]] || failures=$((failures + 1))
  done
  echo "[libero-plus-sw] status ${total_status}/${total_expected} workers finished, failures=${failures}"
  if (( total_status >= total_expected )); then
    break
  fi
  sleep 30
done

echo "[libero-plus-sw] all workers finished"
tmux kill-session -t "${SESSION_NAME}" || true
failures=0
for status in "${STATUS_DIR}"/worker_*.status; do
  [[ -e "${status}" ]] || continue
  rc="$(cat "${status}")"
  [[ "${rc}" == "0" ]] || failures=$((failures + 1))
done
if (( failures > 0 )); then
  echo "[libero-plus-sw] worker failures detected after all workers finished" >&2
  for status in "${STATUS_DIR}"/worker_*.status; do
    [[ -e "${status}" ]] || continue
    rc="$(cat "${status}")"
    if [[ "${rc}" != "0" ]]; then
      worker_name="$(basename "${status}" .status)"
      echo "failed ${worker_name} rc=${rc}" >&2
      tail -160 "${LOG_DIR}/${worker_name}.log" >&2 || true
    fi
  done
fi
CKPT="${CKPT_PATH}" CONFIG="${TASK_CONFIG}" "${PYTHON_BIN}" experiments/libero/summarize_results.py --output_dir="${OUTPUT_DIR}"
if (( failures > 0 )); then
  exit 1
fi
