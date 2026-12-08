#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../policy"
export PYTHONPATH="$PWD/src:$PWD:$PWD/experiments/libero${PYTHONPATH:+:$PYTHONPATH}"
export DIFFSYNTH_SKIP_DOWNLOAD=true

exec python experiments/libero/eval_libero_single.py --config-name eval_policy_libero \
    EVALUATION.task_suite_name=libero_spatial EVALUATION.task_id=0 EVALUATION.num_trials=1 "$@"
