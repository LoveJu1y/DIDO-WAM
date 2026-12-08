#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../policy"
venv="$PWD/../.cache/quickstart"
unset PYTHONPATH PYTHONHOME
if [[ ! -x "$venv/bin/python" ]]; then
    python3.10 -m venv "$venv"
fi
if ! "$venv/bin/python" -c 'import torch, omegaconf, numpy' >/dev/null 2>&1; then
    "$venv/bin/python" -m pip install --extra-index-url https://download.pytorch.org/whl/cpu \
        'torch==2.5.1+cpu' 'omegaconf==2.3.0' 'numpy==1.26.4'
fi

export CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$PWD/src"
exec "$venv/bin/python" scripts/verify_policy_release_cpu.py
