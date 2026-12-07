#!/usr/bin/env bash
set -euo pipefail
VIDEO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
CHECKPOINT="${DIDO_LIBERO_FT_CKPT:?Set DIDO_LIBERO_FT_CKPT to model.pt}"
if [[ "$(basename -- "$CHECKPOINT")" != model.pt ]]; then
  echo "Evaluation requires a checkpoint named model.pt; use wan2.2_fewstep.py for another filename." >&2
  exit 2
fi
exec "${PYTHON:-python}" "${VIDEO_ROOT}/scripts/robot/eval_goal_checkpoints_5samples_steps.py" \
  --config_path "${CONFIG_PATH:-${VIDEO_ROOT}/configs/robot_finetune/libero_ft.yaml}" \
  --csv_path "${DIDO_LIBERO_CSV:?Set DIDO_LIBERO_CSV}" \
  --checkpoint_dirs "$(dirname -- "$CHECKPOINT")" \
  --output_dir "${OUTPUT_DIR:-${DIDO_OUTPUT_ROOT:?Set OUTPUT_DIR or DIDO_OUTPUT_ROOT}/libero_ft_eval}" \
  --num_samples "${NUM_SAMPLES:-20}" --gpus "${GPUS:-0}" \
  --seed "${SEED:-43}" --random_samples --save_steps "${SAVE_STEPS:-all}" "$@"
