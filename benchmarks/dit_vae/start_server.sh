#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export PYTHONPATH="$here/../..${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn

if [[ ${1:-} == --dry-run ]]; then
    shift
    exec python "$here/config.py" "$@"
fi
if [[ $# == 0 || $1 == --help || $1 == -h ]]; then
    echo "Usage: MODEL=/path/to/Qwen-Image bash start_server.sh [--dry-run] LAYOUT [options]"
    exec python "$here/config.py" --help
fi

: "${MODEL:?Set MODEL to your Qwen-Image directory or model ID}"
if [[ -n ${DIT_VAE_METRICS_DIR:-} ]]; then
    mkdir -p -- "$DIT_VAE_METRICS_DIR"
    config="$DIT_VAE_METRICS_DIR/stage.yaml"
else
    config=$(mktemp "${TMPDIR:-/tmp}/dit-vae.XXXXXXXX.yaml")
    trap 'rm -f -- "$config"' EXIT
fi
python "$here/config.py" "$@" > "$config"
cat "$config"
cmd=(vllm serve "$MODEL" --omni --stage-configs-path "$config"
    --host "${HOST:-127.0.0.1}" --port "${PORT:-8000}"
    --stage-init-timeout "${STAGE_INIT_TIMEOUT:-900}" --init-timeout "${INIT_TIMEOUT:-1800}")
if [[ -n ${DIT_VAE_METRICS_DIR:-} ]]; then
    exec "${cmd[@]}"
fi
"${cmd[@]}"
