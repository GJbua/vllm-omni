# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in local traces. Each spawned worker owns one append-only file."""

import json
import logging
import os
from pathlib import Path


def record_event(event: str, **fields) -> None:
    directory = os.getenv("DIT_VAE_METRICS_DIR")
    if not directory:
        return
    pid = os.getpid()
    row = dict(event=event, worker_id=pid, **fields)
    with (Path(directory) / f"worker-{pid}.jsonl").open("a", encoding="utf-8") as file:
        file.write(json.dumps(row, separators=(",", ":")) + "\n")


def record_startup(phase, device, role, rank=0) -> None:
    """Best-effort device attribution even when loading fails before record_model."""
    if not os.getenv("DIT_VAE_METRICS_DIR"):
        return
    fields = dict(
        phase=phase, role=role, rank=rank, local_device=device.index, visible=os.getenv("ASCEND_RT_VISIBLE_DEVICES")
    )
    try:
        if device.type == "npu":
            import torch

            fields["current_device"] = torch.npu.current_device()
            fields["free_bytes"], fields["total_bytes"] = torch.npu.mem_get_info(device)
            fields["peak_allocated_bytes"] = torch.npu.max_memory_allocated(device)
            fields["peak_reserved_bytes"] = torch.npu.max_memory_reserved(device)
    except Exception:
        logging.getLogger(__name__).warning("Cannot read NPU memory during %s", phase, exc_info=True)
    try:
        record_event("startup", **fields)
    except OSError:
        logging.getLogger(__name__).warning("Cannot record worker startup", exc_info=True)


def record_model(device, vae, transformer=None, rank=0) -> None:
    if not os.getenv("DIT_VAE_METRICS_DIR"):
        return
    for model in (vae, transformer):
        if model is not None:
            actual = {t.device for t in model.parameters()}
            if actual != {device}:
                raise RuntimeError(f"Expected {type(model).__name__} on {device}, found parameters on {actual}")
    record_event(
        "model",
        role="vae" if transformer is None else ("coupled" if vae is not None else "dit"),
        local_device=device.index,
        visible=os.getenv("ASCEND_RT_VISIBLE_DEVICES"),
        rank=rank,
        int8_tensors=sum(str(t.dtype) == "torch.int8" for t in transformer.parameters())
        if transformer is not None
        else 0,
        vae_dtype=str(vae.dtype) if vae is not None else None,
        slicing=bool(getattr(vae, "use_slicing", False)),
        tiling=bool(getattr(vae, "use_tiling", False)),
    )
