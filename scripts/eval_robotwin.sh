#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../policy"
export PYTHONPATH="$PWD/src:$PWD:$PWD/experiments/robotwin${PYTHONPATH:+:$PYTHONPATH}"
export DIFFSYNTH_SKIP_DOWNLOAD=true

mode="${1:-}"
case "$mode" in
  --server|server)
    shift
    exec python experiments/robotwin/eval_robotwin_action_server.py --config-name eval_policy_robotwin "$@"
    ;;
  --worker|worker)
    shift
    exec python experiments/robotwin/eval_robotwin_action_worker.py "$@"
    ;;
  --summarize|summarize)
    shift
    exec python experiments/robotwin/summarize_server_worker_results.py       --output_dir "${DIDO_ROBOTWIN_OUTPUT_DIR:-${POLICY_OUTPUT_DIR:-./evaluate_results/policy_robotwin}}"       --task_file "${ROBOTWIN_ROOT:?Set ROBOTWIN_ROOT}/task_config/_eval_step_limit.yml"       "$@"
    ;;
  --help|-h|"")
    cat <<'EOF'
Usage:
  bash scripts/eval_robotwin.sh --server [hydra_overrides...]
  bash scripts/eval_robotwin.sh --worker [extra_args...]
  bash scripts/eval_robotwin.sh --summarize [extra_args...]
EOF
    exit 0
    ;;
  *)
    echo "Unknown mode: $mode (expected --server, --worker, or --summarize)" >&2
    exit 1
    ;;
esac
