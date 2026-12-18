#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Preserve the original HBM columns and device IDs across driver versions.
set -euo pipefail

interval=${1:-1}
if ! [[ "$interval" =~ ^[1-9][0-9]*$ ]]; then
    echo 'Usage: bash collect_memory.sh [positive interval in seconds]' >&2
    exit 2
fi
while true; do
    date -u '+=== %Y-%m-%dT%H:%M:%SZ ==='
    npu-smi info
    sleep "$interval"
done
