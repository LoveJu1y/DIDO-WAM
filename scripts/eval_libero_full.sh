#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../policy"
export PYTHONPATH="$PWD/src:$PWD:$PWD/experiments/libero${PYTHONPATH:+:$PYTHONPATH}"
export DIFFSYNTH_SKIP_DOWNLOAD=true

mode="${1:-}"
case "$mode" in
  --server)
    shift
    exec python experiments/libero/eval_libero_action_server.py --config-name eval_policy_libero "$@"
    ;;
  --worker)
    shift
    exec python experiments/libero/eval_libero_action_worker.py --config-name eval_policy_libero "$@"
    ;;
  --help|-h)
    cat <<'EOF'
Usage:
  bash scripts/eval_libero_full.sh [hydra_overrides...]
  SUITES="libero_spatial libero_object" bash scripts/eval_libero_full.sh [hydra_overrides...]
  bash scripts/eval_libero_full.sh --server [hydra_overrides...]
  bash scripts/eval_libero_full.sh --worker [hydra_overrides...]
EOF
    exit 0
    ;;
esac

SUITES="${SUITES:-libero_spatial libero_object libero_goal libero_10}"
OUTPUT_DIR="${POLICY_OUTPUT_DIR:-./evaluate_results/policy_libero}"

for suite in $SUITES; do
  for task_id in $(seq 0 9); do
    python experiments/libero/eval_libero_single.py --config-name eval_policy_libero       "EVALUATION.task_suite_name=${suite}"       "EVALUATION.task_id=${task_id}"       "$@"
  done
done

python experiments/libero/summarize_results.py --output_dir "${OUTPUT_DIR}"
