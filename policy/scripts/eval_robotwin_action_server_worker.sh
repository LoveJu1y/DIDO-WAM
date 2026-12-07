#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

DIDO_PYTHON="${DIDO_PYTHON-${FASTWAM_PYTHON-}}"
DIDO_PYTHON="${DIDO_PYTHON:-$(command -v python)}"
ROBOTWIN_PYTHON="${ROBOTWIN_PYTHON:?Set the simulator Python executable}"
FFMPEG_BIN="${FFMPEG_BIN:-$(command -v ffmpeg || true)}"
ROBOTWIN_ROOT="${ROBOTWIN_ROOT:?Set the external RoboTwin root}"
ROBOTWIN_ASSET_ROOT="${ROBOTWIN_ASSET_ROOT:-${ROBOTWIN_ROOT}}"

TASK_CONFIG="${TASK_CONFIG:-robotwin_uncond_3cam384_action_only_dmd_objectaware_v2_1e-4}"
RUN_DIR="${RUN_DIR:-${ROOT_DIR}/runs/robotwin_uncond_3cam384_action_only_dmd_objectaware_v2_1e-4/2026-07-04_15-57-robotwin_dmd3k_softpool_48gpu_bs12_6ep_bbox005_retry3_ib}"
CKPT_PATH="${CKPT_PATH:-${RUN_DIR}/checkpoints/weights/step_060000.pt}"
STATS_PATH="${STATS_PATH:-${RUN_DIR}/dataset_stats.json}"
NUM_GPUS="${NUM_GPUS:-8}"
SERVERS_PER_GPU="${SERVERS_PER_GPU:-1}"
BASE_PORT="${BASE_PORT:-19100}"
EVAL_NUM_EPISODES="${EVAL_NUM_EPISODES:-50}"
ROBOTWIN_PHASES="${ROBOTWIN_PHASES:-clean,random}"
TASK_NAMES="${TASK_NAMES:-}"
SERVER_READY_TIMEOUT="${SERVER_READY_TIMEOUT:-900}"
ACTION_SERVER_TIMEOUT="${ACTION_SERVER_TIMEOUT:-900}"
RESUME_EVAL="${RESUME_EVAL:-1}"
REPLAN_STEPS="${REPLAN_STEPS:-24}"
SESSION_NAME="${SESSION_NAME:-robotwin_sw_eval}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/evaluate_results/robotwin/${TASK_CONFIG}/$(date +%Y%m%d_%H%M%S)_$(basename "${CKPT_PATH}" .pt)_server_worker_8gpu}"

if [[ ! -x "${DIDO_PYTHON}" ]]; then
  echo "Missing DIDO python: ${DIDO_PYTHON}" >&2
  exit 1
fi
if [[ ! -x "${ROBOTWIN_PYTHON}" ]]; then
  echo "Missing RoboTwin python: ${ROBOTWIN_PYTHON}" >&2
  exit 1
fi
if [[ ! -x "${FFMPEG_BIN}" ]]; then
  echo "Missing ffmpeg executable: ${FFMPEG_BIN:-<unset>}" >&2
  exit 1
fi
FFMPEG_BIN_DIR="$(dirname "${FFMPEG_BIN}")"
if [[ ! -f "${CKPT_PATH}" ]]; then
  echo "Missing checkpoint: ${CKPT_PATH}" >&2
  exit 1
fi
if [[ ! -f "${STATS_PATH}" ]]; then
  echo "Missing dataset stats: ${STATS_PATH}" >&2
  exit 1
fi
if [[ ! -f "${RUN_DIR}/config.yaml" ]]; then
  echo "Missing run config: ${RUN_DIR}/config.yaml" >&2
  exit 1
fi

for name in assets task_config; do
  src="${ROBOTWIN_ASSET_ROOT}/${name}"
  dst="${ROBOTWIN_ROOT}/${name}"
  if [[ ! -e "${dst}" && ! -L "${dst}" ]]; then
    ln -s "${src}" "${dst}"
  fi
done
remote_policy_src="${ROOT_DIR}/experiments/robotwin/dido_remote_policy"
remote_policy_dst="${ROBOTWIN_ROOT}/policy/dido_remote_policy"
if ! ln -sT "${remote_policy_src}" "${remote_policy_dst}" 2>/dev/null; then
  if [[ ! -L "${remote_policy_dst}" || ! "${remote_policy_dst}" -ef "${remote_policy_src}" ]]; then
    echo "Conflicting RoboTwin policy path: ${remote_policy_dst} (expected link to ${remote_policy_src})" >&2
    exit 1
  fi
fi

eval "$(
"${DIDO_PYTHON}" - "${RUN_DIR}/config.yaml" <<'PY'
import json
import shlex
import sys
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

def emit(name, value):
    print(f"{name}={shlex.quote(render(value))}")

def emit_hydra(name, value):
    print(f"{name}={shlex.quote(render_hydra(value))}")

data_train = cfg.get("data", {}).get("train", {})
video_cfg = cfg.model.get("video_dit_config", {})
loss_cfg = cfg.model.get("loss", {})
kv_cfg = cfg.model.get("mot_video_kv_merge", {})

emit("RUN_VIDEO_DIT_PRETRAINED_PATH", cfg.model.get("video_dit_pretrained_path"))
emit("RUN_PROMPT_STYLE", data_train.get("prompt_style", "dido_progress_instruction"))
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
emit_hydra("RUN_MOT_VIDEO_KV_FUTURE_POOL_REGIONS", kv_cfg.get("future_pool_regions", None))
emit_hydra("RUN_MOT_VIDEO_KV_DYNAMIC_REFINE_REGION", kv_cfg.get("dynamic_refine_region", None))
emit("RUN_MOT_VIDEO_KV_SOFT_POOL_TOKENS_PER_CAMERA", kv_cfg.get("soft_pool_tokens_per_camera", "null"))
emit("RUN_MOT_VIDEO_KV_SOFT_POOL_TEMPERATURE", kv_cfg.get("soft_pool_temperature", "null"))
emit("RUN_MOT_VIDEO_KV_SOFT_POOL_DYNAMIC_WEIGHT", kv_cfg.get("soft_pool_dynamic_weight", "null"))
emit("RUN_MOT_VIDEO_KV_SOFT_POOL_SPATIAL_WEIGHT", kv_cfg.get("soft_pool_spatial_weight", "null"))
emit("RUN_MOT_VIDEO_KV_SOFT_POOL_DYNAMIC_SIGMA", kv_cfg.get("soft_pool_dynamic_sigma", "null"))
emit("RUN_MOT_VIDEO_KV_SOFT_POOL_SPATIAL_SIGMA", kv_cfg.get("soft_pool_spatial_sigma", "null"))
emit("RUN_MOT_VIDEO_KV_SOFT_POOL_LEFT_DYNAMIC_ANCHORS", kv_cfg.get("soft_pool_left_dynamic_anchors", "null"))
emit("RUN_MOT_VIDEO_KV_SOFT_POOL_RIGHT_DYNAMIC_ANCHORS", kv_cfg.get("soft_pool_right_dynamic_anchors", "null"))
PY
)"

VIDEO_DIT_PRETRAINED_PATH="${VIDEO_DIT_PRETRAINED_PATH:-${RUN_VIDEO_DIT_PRETRAINED_PATH}}"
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
MOT_VIDEO_KV_SOFT_POOL_LEFT_DYNAMIC_ANCHORS="${MOT_VIDEO_KV_SOFT_POOL_LEFT_DYNAMIC_ANCHORS:-${RUN_MOT_VIDEO_KV_SOFT_POOL_LEFT_DYNAMIC_ANCHORS}}"
MOT_VIDEO_KV_SOFT_POOL_RIGHT_DYNAMIC_ANCHORS="${MOT_VIDEO_KV_SOFT_POOL_RIGHT_DYNAMIC_ANCHORS:-${RUN_MOT_VIDEO_KV_SOFT_POOL_RIGHT_DYNAMIC_ANCHORS}}"

if [[ ! -f "${VIDEO_DIT_PRETRAINED_PATH}" ]]; then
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
  "model.mot_video_kv_merge.soft_pool_left_dynamic_anchors=${MOT_VIDEO_KV_SOFT_POOL_LEFT_DYNAMIC_ANCHORS}"
  "model.mot_video_kv_merge.soft_pool_right_dynamic_anchors=${MOT_VIDEO_KV_SOFT_POOL_RIGHT_DYNAMIC_ANCHORS}"
  "model.load_text_encoder=true"
)
EXTRA_ARGS+=("$@")
printf -v EXTRA_ARGS_SHELL ' %q' "${EXTRA_ARGS[@]}"

TASK_DIR="${OUTPUT_DIR}/server_worker_tasks"
LOG_DIR="${OUTPUT_DIR}/server_worker_logs"
STATUS_DIR="${OUTPUT_DIR}/server_worker_status"
mkdir -p "${TASK_DIR}" "${LOG_DIR}" "${STATUS_DIR}"
rm -f "${STATUS_DIR}"/worker_*.status 2>/dev/null || true

"${DIDO_PYTHON}" - "${ROBOTWIN_ROOT}/task_config/_eval_step_limit.yml" "${TASK_DIR}/all_tasks.txt" "${ROBOTWIN_PHASES}" "${TASK_NAMES}" <<'PY'
import sys
from pathlib import Path
import yaml

task_file = Path(sys.argv[1])
out_file = Path(sys.argv[2])
phases = [p.strip() for p in sys.argv[3].split(",") if p.strip()]
task_names_arg = sys.argv[4].strip()
with task_file.open("r", encoding="utf-8") as f:
    task_map = yaml.safe_load(f)
if task_names_arg:
    tasks = [t.strip() for t in task_names_arg.split(",") if t.strip()]
else:
    tasks = list(task_map.keys())
lines = []
for task in tasks:
    if task not in task_map:
        raise SystemExit(f"Unknown RobotWin task: {task}")
    for phase in phases:
        if phase not in {"clean", "random"}:
            raise SystemExit(f"Unsupported phase: {phase}")
        lines.append(f"{task},{phase}")
out_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"wrote {len(lines)} task-phase lines to {out_file}")
PY

"${DIDO_PYTHON}" - "${TASK_DIR}/all_tasks.txt" "${TASK_DIR}" "${NUM_GPUS}" "${SERVERS_PER_GPU}" <<'PY'
import sys
from pathlib import Path
task_file = Path(sys.argv[1])
task_dir = Path(sys.argv[2])
num_gpus = int(sys.argv[3])
servers_per_gpu = int(sys.argv[4])
if num_gpus <= 0:
    raise SystemExit(f"NUM_GPUS must be positive, got {num_gpus}")
if servers_per_gpu <= 0:
    raise SystemExit(f"SERVERS_PER_GPU must be positive, got {servers_per_gpu}")
n = num_gpus * servers_per_gpu
tasks = [line.strip() for line in task_file.read_text().splitlines() if line.strip()]
for idx in range(n):
    shard = tasks[idx::n]
    out = task_dir / f"worker_{idx:02d}.txt"
    out.write_text("\n".join(shard) + ("\n" if shard else ""), encoding="utf-8")
print(f"split {len(tasks)} task-phase lines over {n} workers ({num_gpus} GPUs x {servers_per_gpu} servers/GPU)")
PY

echo "[robotwin-sw] task=${TASK_CONFIG}"
echo "[robotwin-sw] run_dir=${RUN_DIR}"
echo "[robotwin-sw] ckpt=${CKPT_PATH}"
echo "[robotwin-sw] stats=${STATS_PATH}"
echo "[robotwin-sw] output_dir=${OUTPUT_DIR}"
echo "[robotwin-sw] num_gpus=${NUM_GPUS} servers_per_gpu=${SERVERS_PER_GPU} eval_num_episodes=${EVAL_NUM_EPISODES} phases=${ROBOTWIN_PHASES}"
echo "[robotwin-sw] prompt_style=${PROMPT_STYLE}"
echo "[robotwin-sw] video_dit_pretrained_path=${VIDEO_DIT_PRETRAINED_PATH}"
echo "[robotwin-sw] ffmpeg=${FFMPEG_BIN}"

if tmux has-session -t "${SESSION_NAME}" 2>/dev/null; then
  tmux kill-session -t "${SESSION_NAME}"
fi
env -u RANK -u WORLD_SIZE -u LOCAL_RANK -u MASTER_ADDR -u MASTER_PORT -u PET_NNODES -u PET_NODE_RANK -u PET_WORLD_SIZE -u PET_MASTER_ADDR -u PET_MASTER_PORT \
  tmux new-session -d -s "${SESSION_NAME}" -n control
for var in RANK WORLD_SIZE LOCAL_RANK MASTER_ADDR MASTER_PORT PET_NNODES PET_NODE_RANK PET_WORLD_SIZE PET_MASTER_ADDR PET_MASTER_PORT; do
  tmux set-environment -t "${SESSION_NAME}" -r "${var}" 2>/dev/null || true
done

wait_for_server() {
  local port="$1"
  local deadline=$((SECONDS + SERVER_READY_TIMEOUT))
  while (( SECONDS < deadline )); do
    if "${DIDO_PYTHON}" - "${port}" <<'PY' >/dev/null 2>&1
import sys
from experiments.robotwin.action_server_rpc import request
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

for ((gpu_idx=0; gpu_idx<NUM_GPUS; gpu_idx++)); do
  for ((server_idx=0; server_idx<SERVERS_PER_GPU; server_idx++)); do
    worker_idx=$((gpu_idx * SERVERS_PER_GPU + server_idx))
    port=$((BASE_PORT + worker_idx))
    server_id="g${gpu_idx}s${server_idx}"
    server_log="${LOG_DIR}/server_${server_id}_port${port}.log"
    tmux new-window -t "${SESSION_NAME}" -n "srv_${server_id}"
    tmux send-keys -t "${SESSION_NAME}:srv_${server_id}" \
      "cd '${ROOT_DIR}' && env -u RANK -u WORLD_SIZE -u LOCAL_RANK -u MASTER_ADDR -u MASTER_PORT -u PET_NNODES -u PET_NODE_RANK -u PET_WORLD_SIZE -u PET_MASTER_ADDR -u PET_MASTER_PORT DIDO_ACTION_SERVER_HOST=127.0.0.1 DIDO_ACTION_SERVER_PORT=${port} DIDO_ACTION_SERVER_ID=${server_id} CUDA_VISIBLE_DEVICES=${gpu_idx} '${DIDO_PYTHON}' -u experiments/robotwin/eval_robotwin_action_server.py task=${TASK_CONFIG} ckpt='${CKPT_PATH}' EVALUATION.dataset_stats_path='${STATS_PATH}' EVALUATION.device=cuda gpu_id=0${EXTRA_ARGS_SHELL} > '${server_log}' 2>&1" C-m
    echo "[robotwin-sw] launched server gpu=${gpu_idx} server=${server_idx} port=${port} log=${server_log}"
  done
done

for ((gpu_idx=0; gpu_idx<NUM_GPUS; gpu_idx++)); do
  for ((server_idx=0; server_idx<SERVERS_PER_GPU; server_idx++)); do
    worker_idx=$((gpu_idx * SERVERS_PER_GPU + server_idx))
    port=$((BASE_PORT + worker_idx))
    server_id="g${gpu_idx}s${server_idx}"
    if ! wait_for_server "${port}"; then
      echo "Server did not become ready on port ${port}" >&2
      tail -160 "${LOG_DIR}/server_${server_id}_port${port}.log" >&2 || true
      tmux kill-session -t "${SESSION_NAME}" || true
      exit 1
    fi
    echo "[robotwin-sw] server ready gpu=${gpu_idx} server=${server_idx} port=${port}"
  done
done

for ((gpu_idx=0; gpu_idx<NUM_GPUS; gpu_idx++)); do
  for ((server_idx=0; server_idx<SERVERS_PER_GPU; server_idx++)); do
    worker_idx=$((gpu_idx * SERVERS_PER_GPU + server_idx))
    port=$((BASE_PORT + worker_idx))
    shard="${TASK_DIR}/worker_$(printf '%02d' "${worker_idx}").txt"
    if [[ ! -s "${shard}" ]]; then
      continue
    fi
    worker_id="g${gpu_idx}s${server_idx}"
    worker_log="${LOG_DIR}/worker_${worker_id}.log"
    status_file="${STATUS_DIR}/worker_${worker_id}.status"
    tmux new-window -t "${SESSION_NAME}" -n "w_${worker_id}"
    tmux send-keys -t "${SESSION_NAME}:w_${worker_id}" \
      "cd '${ROOT_DIR}' && env -u RANK -u WORLD_SIZE -u LOCAL_RANK -u MASTER_ADDR -u MASTER_PORT -u PET_NNODES -u PET_NODE_RANK -u PET_WORLD_SIZE -u PET_MASTER_ADDR -u PET_MASTER_PORT PATH='${FFMPEG_BIN_DIR}':\$PATH ROBOTWIN_ROOT='${ROBOTWIN_ROOT}' DIDO_ROBOTWIN_OUTPUT_DIR='${OUTPUT_DIR}' DIDO_ROBOTWIN_CKPT='${CKPT_PATH}' DIDO_ROBOTWIN_EVAL_NUM_EPISODES='${EVAL_NUM_EPISODES}' DIDO_ROBOTWIN_REPLAN_STEPS='${REPLAN_STEPS}' DIDO_ACTION_SERVER_HOST=127.0.0.1 DIDO_ACTION_SERVER_PORT=${port} DIDO_ACTION_SERVER_TIMEOUT=${ACTION_SERVER_TIMEOUT} DIDO_WORKER_TASK_FILE='${shard}' DIDO_WORKER_ID='${worker_id}' DIDO_EVAL_RESUME='${RESUME_EVAL}' CUDA_VISIBLE_DEVICES=${gpu_idx} '${ROBOTWIN_PYTHON}' -u experiments/robotwin/eval_robotwin_action_worker.py > '${worker_log}' 2>&1; rc=\$?; echo \$rc > '${status_file}'" C-m
    echo "[robotwin-sw] launched worker=${worker_id} port=${port} tasks=$(wc -l < "${shard}") log=${worker_log}"
  done
done

echo "[robotwin-sw] all workers launched in tmux session ${SESSION_NAME}"
echo "[robotwin-sw] attach: tmux attach -t ${SESSION_NAME}"

while true; do
  total_expected=$(find "${TASK_DIR}" -type f -name 'worker_*.txt' -size +0c | wc -l)
  total_status=$(find "${STATUS_DIR}" -type f -name 'worker_*.status' | wc -l)
  failures=0
  for status in "${STATUS_DIR}"/worker_*.status; do
    [[ -e "${status}" ]] || continue
    rc="$(cat "${status}")"
    [[ "${rc}" == "0" ]] || failures=$((failures + 1))
  done
  echo "[robotwin-sw] status ${total_status}/${total_expected} workers finished, failures=${failures}"
  if (( total_status >= total_expected )); then
    break
  fi
  sleep 60
done

tmux kill-session -t "${SESSION_NAME}" || true
failures=0
for status in "${STATUS_DIR}"/worker_*.status; do
  [[ -e "${status}" ]] || continue
  rc="$(cat "${status}")"
  [[ "${rc}" == "0" ]] || failures=$((failures + 1))
done
"${DIDO_PYTHON}" experiments/robotwin/summarize_server_worker_results.py --output_dir "${OUTPUT_DIR}" --task_file "${ROBOTWIN_ROOT}/task_config/_eval_step_limit.yml"
if (( failures > 0 )); then
  echo "[robotwin-sw] worker failures detected" >&2
  exit 1
fi
echo "[robotwin-sw] finished successfully"
