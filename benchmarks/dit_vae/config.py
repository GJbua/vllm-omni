# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Render one Qwen-Image diffusion stage for the Ascend serving experiments."""

import argparse
import math
import os
import re
import sys

import yaml


def build_config(layout: str, tp: int, quantization: str, batch: int, wait_ms: float, visible: str | None) -> dict:
    match = re.fullmatch(r"([1-9][0-9]*)d1v|baseline(?:-([1-9][0-9]*))?", layout)
    if not match:
        raise ValueError("use Nd1v (e.g. 2d1v), baseline, or baseline-N (e.g. baseline-3)")
    groups = int(match[1] or 1)
    replicas = int(match[2] or 1)
    split = match[1] is not None
    if tp < 1 or batch < 1 or not math.isfinite(wait_ms) or wait_ms < 0:
        raise ValueError("TP and batch size must be positive, wait must be finite and non-negative")
    count = groups * replicas * tp + int(split)
    if visible is not None:
        ids = [part.strip() for part in visible.split(",")]
        if not all(part.isdecimal() for part in ids) or len(set(map(int, ids))) != len(ids):
            raise ValueError("ASCEND_RT_VISIBLE_DEVICES must list distinct numeric device IDs")
        if len(ids) < count:
            raise ValueError(f"{layout} with TP={tp} needs {count} NPUs, only {len(ids)} visible")
    elif count > 8:
        raise ValueError("more than eight NPUs requested, set ASCEND_RT_VISIBLE_DEVICES explicitly")

    # Stage setup maps these logical indices into the inherited visibility mask.
    runtime = {"process": True, "devices": ",".join(map(str, range(count))), "num_replicas": replicas}
    engine = {
        "model_stage": "diffusion",
        "model_class_name": "QwenImagePipeline",
        "dtype": "bfloat16",
        "enforce_eager": True,
        "step_execution": True,
        "max_num_seqs": 1,
        "parallel_config": {"tensor_parallel_size": tp},
        "enable_vae_disaggregation": split,
        "dit_group_count": groups,
    }
    if quantization == "int8":
        engine["quantization_config"] = "int8"
    if split:
        engine.update(vae_device=groups * tp, vae_batch_size=batch, vae_max_wait_ms=wait_ms)
    stage = {
        "stage_id": 0,
        "stage_type": "diffusion",
        "runtime": runtime,
        "engine_args": engine,
        "default_sampling_params": {},
        "final_output": True,
        "final_output_type": "image",
    }
    return {"stage_args": [stage]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layout", help="Nd1v for N DiT groups sharing one VAE, or baseline-N for N coupled replicas")
    parser.add_argument("--tp", type=int, default=1, help="NPUs per DiT group or coupled replica")
    parser.add_argument("--quantization", choices=["int8", "none"], default="int8")
    parser.add_argument("--vae-batch-size", type=int, default=4)
    parser.add_argument("--vae-max-wait-ms", type=float, default=5.0)
    args = parser.parse_args()
    try:
        config = build_config(
            args.layout,
            args.tp,
            args.quantization,
            args.vae_batch_size,
            args.vae_max_wait_ms,
            os.getenv("ASCEND_RT_VISIBLE_DEVICES"),
        )
    except ValueError as exc:
        parser.error(str(exc))
    yaml.safe_dump(config, sys.stdout, sort_keys=False)


if __name__ == "__main__":
    main()
