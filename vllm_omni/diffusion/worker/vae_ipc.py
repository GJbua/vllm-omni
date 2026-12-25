# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU staging for DiT -> VAE. Queue messages own their bytes, never device storage."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import torch

_DTYPES = {str(dtype): dtype for dtype in (torch.float16, torch.bfloat16, torch.float32)}


@dataclass
class CPULatents:
    shape: tuple[int, ...]
    dtype: str
    data: bytearray

    @classmethod
    def pack(cls, tensor: torch.Tensor) -> CPULatents:
        if tensor.ndim != 3 or not tensor.numel():
            raise ValueError(f"Expected nonempty packed latents, got {tensor.shape}")
        if str(tensor.dtype) not in _DTYPES:
            raise ValueError(f"Unsupported VAE latent dtype {tensor.dtype}")
        # Blocking D2H before Queue.put: its feeder thread can run after DiT
        # reuses the source. View BF16 as bytes without converting to FP32.
        cpu = tensor.detach().cpu().contiguous()
        return cls(tuple(cpu.shape), str(cpu.dtype), bytearray(cpu.view(torch.uint8).numpy()))

    def tensor(self) -> torch.Tensor:
        dtype = _DTYPES.get(self.dtype)
        if dtype is None or len(self.shape) != 3 or any(n <= 0 for n in self.shape):
            raise ValueError(f"Invalid CPU latent metadata: {self.dtype}, {self.shape}")
        if len(self.data) != math.prod(self.shape) * dtype.itemsize:
            raise ValueError(f"CPU latent byte count does not match {self.shape} and {self.dtype}")
        # frombuffer holds the writable bytearray alive until the copy completes.
        return torch.frombuffer(self.data, dtype=dtype).view(self.shape)


@dataclass
class VAEDecodeTask:
    """A local task starts with a tensor. Only its CPU snapshot crosses processes."""

    req_id: str
    latents: torch.Tensor | None
    height: int
    width: int
    output_type: str = "pil"
    stage_durations: dict[str, float] = field(default_factory=dict)
    cpu_latents: CPULatents | None = None
    dit_group: int = 0
    submitted_ns: int = 0
    received_ns: int = 0

    def stage_for_queue(self) -> None:
        if self.latents is None or self.cpu_latents is not None:
            raise ValueError("VAE submission requires an unsubmitted latent tensor")
        start = time.perf_counter()
        self.cpu_latents = CPULatents.pack(self.latents)
        self.latents = None
        self.stage_durations["vae_cpu_pack"] = time.perf_counter() - start
        # The batching budget starts after D2H, just before Queue.put.
        self.submitted_ns = time.monotonic_ns()

    def to_device(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if self.cpu_latents is not None:
            return self.cpu_latents.tensor().to(device=device, dtype=dtype, non_blocking=False)
        if self.latents is not None:
            # Direct in-process decoding (e.g. parity checks).
            return self.latents.to(device=device, dtype=dtype)
        raise ValueError("VAE task has neither latents nor a CPU payload")
