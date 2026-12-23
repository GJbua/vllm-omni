# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Time the shared Qwen-Image VAE decode on one NPU, without DiT or IPC."""

import argparse
import gc
import math
import os
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "benchmarks.dit_vae"

from .common import percentile, save, table, timestamp


def micro_options(parser):
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 2, 3, 4, 6, 8])
    parser.add_argument("--micro-warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--device", type=int, default=0, help="logical NPU in the visibility mask")
    parser.add_argument("--atol", type=float, default=0.05)
    parser.add_argument("--rtol", type=float, default=0.05)


def validate_micro(a):
    if min(*a.batch_sizes, a.iterations, a.width, a.height) < 1 or a.width % 16 or a.height % 16:
        raise ValueError("use positive batches, iterations and image sizes aligned to 16")
    if len(set(a.batch_sizes)) != len(a.batch_sizes) or a.micro_warmup < 0 or a.device < 0:
        raise ValueError("check batch sizes, warmup count and device")
    if not all(math.isfinite(x) and x >= 0 for x in (a.atol, a.rtol)):
        raise ValueError("invalid tolerance")


def summarize(raw):
    summaries = []
    for size in sorted({r["batch_size"] for r in raw}):
        rows = [r for r in raw if r["batch_size"] == size]
        paired = dict(batch_size=size, speedup=None)
        stats = []
        for mode in ("serial", "batched"):
            group = [r for r in rows if r["execution_mode"] == mode]
            times = [r["total_decode_time_ms"] for r in group if r["status"] == "ok"]
            status = next((r["status"] for r in group if r["status"] != "ok"), "ok" if times else "missing")
            mean = statistics.fmean(times) if times and status == "ok" else None
            paired[f"{mode}_decode_time_ms"] = mean
            paired[f"{mode}_throughput"] = 1000 * size / mean if mean else None
            stats.append(
                dict(
                    execution_mode=mode,
                    status=status,
                    iterations=len(times),
                    mean_decode_time_ms=mean,
                    std_decode_time_ms=statistics.stdev(times) if mean and len(times) > 1 else None,
                    p50_decode_time_ms=percentile(times, 0.5) if mean else None,
                    p95_decode_time_ms=percentile(times, 0.95) if mean else None,
                    peak_memory_mib=max(
                        (r["peak_memory_mib"] for r in group if r["peak_memory_mib"] is not None), default=None
                    ),
                )
            )
        if paired["serial_decode_time_ms"] and paired["batched_decode_time_ms"]:
            paired["speedup"] = paired["serial_decode_time_ms"] / paired["batched_decode_time_ms"]
        summaries.extend({**paired, **s} for s in stats)
    return summaries


def decode(worker, inputs):
    # Serial calls do not retain all outputs on the device.
    for x in inputs:
        worker.decode_prepared(x)


def verify(torch, worker, inputs, a):
    serial = torch.cat([worker.decode_prepared(x).cpu() for x in inputs.split(1)])
    batched = worker.decode_prepared(inputs).cpu()
    expected = (len(inputs), 3, a.height, a.width)
    if serial.shape != expected or batched.shape != expected:
        raise ValueError(f"expected {expected}, got {serial.shape} and {batched.shape}")
    if not torch.isfinite(serial).all() or not torch.isfinite(batched).all():
        raise ValueError("nonfinite decoder output")
    # Compare corresponding indices, never sort generated images.
    errors = [(s.float() - b.float()).abs().max().item() for s, b in zip(serial, batched, strict=True)]
    torch.testing.assert_close(serial, batched, atol=a.atol, rtol=a.rtol)
    return errors


def verify_decoder(torch, worker, inputs, a):
    # One latent frame per image. Detect implicit batch slicing even if the
    # public decode() entrypoint was called only once. Never hook timed calls.
    observed = []
    hook = worker.vae.decoder.register_forward_pre_hook(lambda module, args: observed.append(args[0].shape[0]))
    try:
        errors = verify(torch, worker, inputs, a)
    finally:
        hook.remove()
    if observed != [1] * len(inputs) + [len(inputs)]:
        raise ValueError(f"unexpected decoder batch dimensions {observed}")
    return dict(batch_size=len(inputs), max_abs_error_by_index=errors, decoder_batch_sizes=observed, status="ok")


def measure(torch, worker, task_type, a, size, raw, checks):
    npu = torch.npu
    device = worker.device
    dtype = worker.vae.dtype
    scale = worker.vae_scale_factor
    mode = "serial"
    iteration = 0
    try:
        # Seed on CPU and transfer once. The timed calls operate only on prepared inputs.
        shape = (size, (a.height // (2 * scale)) * (a.width // (2 * scale)), worker.vae.config.z_dim * 4)
        packed = torch.randn(shape, generator=torch.Generator().manual_seed(a.seed)).to(device, dtype)
        task = task_type("micro", None, a.height, a.width)
        x = worker.prepare_latents(task, packed)
        singles = x.split(1)
        for mode, inputs in (("serial", singles), ("batched", (x,))):
            iteration = 0
            if mode == "batched":
                checks.append(verify_decoder(torch, worker, x, a))
            for _ in range(a.micro_warmup):
                decode(worker, inputs)
            for iteration in range(1, a.iterations + 1):
                npu.synchronize(device)
                npu.reset_peak_memory_stats(device)
                start = time.perf_counter_ns()
                decode(worker, inputs)
                npu.synchronize(device)
                elapsed = (time.perf_counter_ns() - start) / 1e6
                raw.append(
                    dict(
                        batch_size=size,
                        execution_mode=mode,
                        iteration=iteration,
                        total_decode_time_ms=elapsed,
                        per_image_decode_time_ms=elapsed / size,
                        throughput_images_per_second=1000 * size / elapsed,
                        peak_memory_mib=npu.max_memory_allocated(device) / 2**20,
                        status="ok",
                        error="",
                    )
                )
    except Exception as exc:
        oom = isinstance(exc, torch.OutOfMemoryError) or "out of memory" in str(exc).lower()
        status = "oom" if oom else "error"
        raw.append(
            dict(
                batch_size=size,
                execution_mode=mode,
                iteration=iteration,
                total_decode_time_ms=None,
                per_image_decode_time_ms=None,
                throughput_images_per_second=None,
                peak_memory_mib=None,
                status=status,
                error=str(exc),
            )
        )
        checks.append(dict(batch_size=size, status=status, error=str(exc)))
        if not oom:
            raise


def run(a, out):
    import torch
    import torch_npu  # noqa: F401

    from vllm_omni.diffusion.worker.vae_worker import VAEDecodeTask, VAEWorkerProc

    config = SimpleNamespace(
        model=a.model, vae_device=a.device, dtype=getattr(torch, a.dtype), vae_use_slicing=False, vae_use_tiling=False
    )
    worker = VAEWorkerProc(config, None, None)
    if worker.vae.training or worker.vae.dtype != config.dtype or worker.vae.use_slicing or worker.vae.use_tiling:
        raise RuntimeError("expected eval, requested dtype and no slicing or tiling")
    raw, checks = [], []
    with torch.inference_mode():
        for size in a.batch_sizes:
            try:
                measure(torch, worker, VAEDecodeTask, a, size, raw, checks)
            finally:
                save(out / "checks.json", checks)
                table(out / "vae_batch_raw.csv", raw)
                table(out / "vae_batch_summary.csv", summarize(raw))
            if hasattr(worker.vae, "clear_cache"):
                worker.vae.clear_cache()
            gc.collect()
            torch.npu.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.environ.get("MODEL"))
    parser.add_argument("--dtype", choices=["bfloat16", "float16"], default="bfloat16")
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    micro_options(parser)
    a = parser.parse_args()
    validate_micro(a)
    if a.dry_run:
        print(vars(a))
        return
    if not a.model:
        parser.error("set MODEL or pass --model")
    out = a.output_dir or Path("results") / timestamp().replace(":", "")
    out.mkdir(parents=True)
    save(out / "config.json", {**vars(a), "visible": os.getenv("ASCEND_RT_VISIBLE_DEVICES")})
    run(a, out)


if __name__ == "__main__":
    main()
