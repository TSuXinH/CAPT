#!/usr/bin/env bash
set -euo pipefail
python -m capt_hydra.run_stage stage=decode_pretrain "$@"
