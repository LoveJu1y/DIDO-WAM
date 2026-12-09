#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../policy"
export PYTHONPATH="$PWD/src:$PWD:$PWD/experiments/libero${PYTHONPATH:+:$PYTHONPATH}"
export DIFFSYNTH_SKIP_DOWNLOAD=true

mode="${1:-}"
case "$mode" in
  --server)
    shift
    exec python experiments/libero/eval_libero_action_server.py --config-name eval_policy_libero_plus "$@"
    ;;
  --worker)
    shift
    exec python experiments/libero/eval_libero_action_worker.py --config-name eval_policy_libero_plus "$@"
    ;;
  --summarize)
    shift
    exec python experiments/libero/summarize_results.py       --output_dir "${POLICY_OUTPUT_DIR:-./evaluate_results/policy_libero_plus}" "$@"
    ;;
  --help|-h)
    cat <<'EOF'
Usage:
  bash scripts/eval_libero_plus.sh [hydra_overrides...]
  bash scripts/eval_libero_plus.sh --server [hydra_overrides...]
  bash scripts/eval_libero_plus.sh --worker [hydra_overrides...]
  bash scripts/eval_libero_plus.sh --summarize [extra_args...]
EOF
    exit 0
    ;;
  *)
    exec python experiments/libero/eval_libero_single.py --config-name eval_policy_libero_plus "$@"
    ;;
esac
