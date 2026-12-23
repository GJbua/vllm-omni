# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in local traces. Each spawned worker owns one append-only file."""

import json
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
