#!/usr/bin/env bash
set -euo pipefail
export TOKENIZERS_PARALLELISM=false
exec torchrun --standalone --nproc-per-node="${GPUS:-8}" run.py evaluate "$@"
