# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""910B checks: CPU-staged transfer, decode parity, independent groups and shared VAE batching.

Run from the repository root in the real Ascend environment. Both devices must
be visible to all processes. See vae_disaggregation_p0.md for commands.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import multiprocessing as mp
import os
import queue
import time
import traceback
from contextlib import suppress
from pathlib import Path
from types import SimpleNamespace

import torch


def _latent(args):
    generator = torch.Generator(device="cpu").manual_seed(42)
    return torch.randn(1, (args.height // 16) * (args.width // 16), 64, generator=generator).to(
        getattr(torch, args.dtype)
    )


def _sender(args, tasks, report):
    try:
        import torch_npu  # noqa: F401

        from vllm_omni.diffusion.worker.vae_ipc import VAEDecodeTask

        torch.npu.set_device(args.dit_device)
        task = VAEDecodeTask("p0-parity", _latent(args).to(f"npu:{args.dit_device}"), args.height, args.width)
        task.stage_for_queue()
        tasks.put(task)
        report.send({"role": "sender", "ok": True, "cpu_pack_s": task.stage_durations["vae_cpu_pack"]})
    except Exception:
        report.send({"role": "sender", "ok": False, "error": traceback.format_exc()})
    finally:
        report.close()


def _receiver(args, tasks, report):
    try:
        import torch_npu  # noqa: F401

        from vllm_omni.diffusion.worker.vae_ipc import VAEDecodeTask

        torch.npu.set_device(args.vae_device)
        device = torch.device("npu", args.vae_device)
        task = tasks.get(timeout=args.timeout)
        received_ns = time.monotonic_ns()
        if not isinstance(task, VAEDecodeTask) or task.latents is not None or task.cpu_latents is None:
            raise RuntimeError("Expected a CPU-staged VAE task")
        if (task.req_id, task.height, task.width) != ("p0-parity", args.height, args.width):
            raise RuntimeError("Mismatched VAE task metadata")
        start = time.perf_counter()
        local = task.to_device(device, getattr(torch, args.dtype))
        metrics = {
            "input_copy_s": time.perf_counter() - start,
            "submit_to_receive_s": (received_ns - task.submitted_ns) / 1e9,
            "latent_bytes": len(task.cpu_latents.data),
        }
        torch.testing.assert_close(local.cpu().view(torch.uint8), _latent(args).view(torch.uint8), rtol=0, atol=0)
        if args.mode == "decode":
            from vllm_omni.diffusion.ipc import unpack_diffusion_output_shm
            from vllm_omni.diffusion.models.qwen_image.pipeline_qwen_image import QwenImagePipeline
            from vllm_omni.diffusion.worker.vae_worker import VAEWorkerProc

            config = SimpleNamespace(
                model=args.model,
                vae_device=args.vae_device,
                dtype=getattr(torch, args.dtype),
                vae_use_slicing=False,
                vae_use_tiling=False,
            )
            worker = VAEWorkerProc(config, None, None)
            with torch.inference_mode():
                actual = worker.decode(task).output
                # Invoke the existing inline pipeline's decode implementation
                # without allocating its text encoder or DiT transformer.
                inline = SimpleNamespace(
                    vae=worker.vae,
                    vae_scale_factor=worker.vae_scale_factor,
                    _unpack_latents=QwenImagePipeline._unpack_latents,
                )
                expected = QwenImagePipeline._decode_latents(
                    inline, _latent(args).to(device), args.height, args.width
                ).output
            torch.npu.synchronize(device)
            torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=args.rtol, atol=args.atol)
            metrics["decode_max_abs_error"] = (actual.float() - expected.float()).abs().max().item()
            if args.vae_batch_size > 1:
                # Exercise the actual merge, decode, split and result packing
                # with distinct rows, independent of denoiser arrival timing.
                worker.result_queue = queue.Queue()
                sources = [local * (1 + i / args.vae_batch_size) for i in range(args.vae_batch_size)]
                batch = [VAEDecodeTask(f"parity-{i}", x, args.height, args.width) for i, x in enumerate(sources)]
                for member in batch:
                    member.stage_for_queue()
                worker._process_batch(batch, "full")
                errors = []
                for member, source in zip(batch, sources, strict=True):
                    reply = worker.result_queue.get_nowait()
                    if reply.req_id != member.req_id or reply.error:
                        raise RuntimeError(reply.error or "Batch result order mismatch")
                    batched = unpack_diffusion_output_shm(reply.result).output
                    with torch.inference_mode():
                        reference = QwenImagePipeline._decode_latents(
                            inline, source, member.height, member.width
                        ).output.cpu()
                    torch.testing.assert_close(batched, reference, rtol=args.rtol, atol=args.atol)
                    errors.append((batched.float() - reference.float()).abs().max().item())
                metrics.update(batch_size=len(batch), batch_max_abs_error=max(errors))
        report.send({"role": "receiver", "ok": True, **metrics})
    except Exception:
        report.send({"role": "receiver", "ok": False, "error": traceback.format_exc()})
    finally:
        report.close()


def _run_pair(args):
    ctx = mp.get_context("spawn")
    tasks = ctx.Queue()
    processes, readers = [], []
    try:
        for target in (_sender, _receiver):
            reader, writer = ctx.Pipe(duplex=False)
            process = ctx.Process(target=target, args=(args, tasks, writer))
            process.start()
            writer.close()
            processes.append(process)
            readers.append(reader)
        for reader in readers:
            if not reader.poll(args.timeout):
                raise TimeoutError("Timed out waiting for CPU transfer smoke worker.")
            result = reader.recv()
            print(json.dumps(result), flush=True)
            if not result["ok"]:
                raise RuntimeError(result["error"])
        for process in processes:
            process.join(30)
            if process.exitcode != 0:
                raise RuntimeError(f"Smoke worker exit code: {process.exitcode}")
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
            process.join(30)
        for reader in readers:
            reader.close()
        tasks.close()
        tasks.join_thread()


async def _run_overlap(args):
    from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
    from vllm_omni.diffusion.diffusion_engine import DiffusionEngine
    from vllm_omni.diffusion.request import OmniDiffusionRequest
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    config = OmniDiffusionConfig(
        model=args.model,
        model_class_name="QwenImagePipeline",
        dtype=getattr(torch, args.dtype),
        quantization_config=args.quantization,
        parallel_config=DiffusionParallelConfig(tensor_parallel_size=args.dit_devices),
        step_execution=True,
        enable_vae_disaggregation=True,
        vae_device=args.vae_device,
        dit_group_count=args.dit_groups,
        vae_batch_size=args.vae_batch_size,
        vae_max_wait_ms=args.vae_max_wait_ms,
        max_num_seqs=1,
        enforce_eager=True,
        profiler_config=(
            {"profiler": "torch", "torch_profiler_dir": str(Path(args.trace_dir).resolve())} if args.trace_dir else None
        ),
    )
    # Match stage startup, which enriches the config before creating the engine.
    config.enrich_config()
    engine = DiffusionEngine.make_engine(config)
    try:
        if args.trace_dir:
            engine.profile(is_start=True)
        await engine._check_and_start_background_loop()

        async def submit(index):
            request = OmniDiffusionRequest(
                prompts=[{"prompt": f"A photograph of a red cup on a table, view {index}."}],
                request_ids=[f"p0-{index}"],
                sampling_params=OmniDiffusionSamplingParams(
                    height=args.height,
                    width=args.width,
                    num_inference_steps=args.steps,
                    num_outputs_per_prompt=1,
                    seed=42 + index,
                ),
            )
            output = await engine.async_add_req_and_wait_for_response(request)
            if output.error or output.output is None:
                raise RuntimeError(output.error or "Missing decoded output")
            print(
                json.dumps(
                    {
                        "req_id": f"p0-{index}",
                        "finished_ns": time.monotonic_ns(),
                        "shape": list(output.output.shape),
                        "stages": output.stage_durations,
                        "batch": output.custom_output,
                    }
                ),
                flush=True,
            )

            return output.custom_output

        results = await asyncio.wait_for(asyncio.gather(*(submit(i) for i in range(args.requests))), args.timeout)
        if engine.scheduler.get_decoding_req_ids() or engine._out_queue or engine._pending_vae_results:
            raise RuntimeError("Engine retained pending requests after completion.")
        groups = {r["dit_group"] for r in results}
        if groups != set(range(args.dit_groups)):
            raise RuntimeError(f"Only DiT groups {sorted(groups)} returned results.")
        batches = {}
        for result in results:
            batches.setdefault(result["vae_batch_id"], []).append(result)
        shared = False
        for batch in batches.values():
            if any(r["vae_batch_size"] != len(batch) for r in batch) or len(batch) > args.vae_batch_size:
                raise RuntimeError(f"Inconsistent VAE batch membership: {batch}")
            if len(batch) == args.vae_batch_size and len({r["dit_group"] for r in batch}) > 1:
                shared = True
        print(json.dumps({"groups": sorted(groups), "batch_sizes": [len(b) for b in batches.values()],
                          "shared_full_batch": shared}), flush=True)
        if args.require_shared_batch and not shared:
            raise RuntimeError("No full VAE batch combined different DiT groups within the configured wait.")
        print("All requests completed. Inspect device traces to establish actual overlap.", flush=True)
    finally:
        if args.trace_dir:
            with suppress(RuntimeError):
                engine.profile(is_start=False)
        engine.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("ipc", "decode", "overlap"),
        default="ipc",
        help="ipc checks NPU -> CPU -> queue -> CPU -> NPU without peer IPC",
    )
    parser.add_argument("--model", help="Local Qwen-Image directory or Hugging Face model ID")
    parser.add_argument("--dit-device", type=int, default=0, help="Source device for ipc/decode modes")
    parser.add_argument("--dit-devices", type=int, default=1, help="TP size per DiT group in overlap mode")
    parser.add_argument("--dit-groups", type=int, default=1, help="Number of independent DiT groups")
    parser.add_argument("--vae-batch-size", type=int, default=1, help="Target number of requests per VAE decode")
    parser.add_argument("--vae-max-wait-ms", type=float, default=0.0, help="Max extra wait since oldest submission")
    parser.add_argument("--require-shared-batch", action="store_true", help="Require a full batch from multiple groups")
    parser.add_argument("--vae-device", type=int, default=1)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--quantization", choices=("int8",), help="Quantize the DiT in overlap mode only")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--requests", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--trace-dir", help="Collect DiT and VAE device traces in overlap mode")
    parser.add_argument("--rtol", type=float, default=1e-3)
    parser.add_argument("--atol", type=float, default=1e-3)
    args = parser.parse_args()
    if args.quantization and args.mode != "overlap":
        parser.error("--quantization applies only to --mode overlap")
    if args.mode != "ipc" and not args.model:
        parser.error("--model is required for decode/overlap")
    if min(args.height, args.width) <= 0 or args.height % 16 or args.width % 16:
        parser.error("height and width must be positive multiples of 16")
    if args.dit_devices < 1 or args.requests < 2 or args.steps < 1 or args.timeout <= 0:
        parser.error("require dit-devices >= 1, requests >= 2, steps >= 1, timeout > 0")
    if args.dit_groups < 1 or args.vae_batch_size < 1 or args.requests < args.dit_groups:
        parser.error("require requests >= dit-groups >= 1 and vae-batch-size >= 1")
    if not math.isfinite(args.vae_max_wait_ms) or args.vae_max_wait_ms < 0:
        parser.error("vae-max-wait-ms must be finite and non-negative")
    if args.require_shared_batch and (
        args.mode != "overlap" or args.dit_groups < 2 or not 2 <= args.vae_batch_size <= args.requests
    ):
        parser.error("shared batch verification needs overlap, multiple groups and 2 <= batch size <= requests")
    import torch_npu

    count = torch.npu.device_count()
    if min(args.dit_device, args.vae_device) < 0 or max(args.dit_device, args.vae_device) >= count:
        parser.error(f"devices must be within the {count} visible NPUs")
    if args.mode == "overlap":
        if args.vae_device < args.dit_devices * args.dit_groups:
            parser.error("VAE must use a visible device outside DiT devices 0..N-1")
    elif args.dit_device == args.vae_device:
        parser.error("DiT/source and VAE must use different NPUs")
    print(
        json.dumps(
            {
                "torch": torch.__version__,
                "torch_npu": torch_npu.__version__,
                "ASCEND_RT_VISIBLE_DEVICES": os.getenv("ASCEND_RT_VISIBLE_DEVICES"),
                "ASCEND_HOME_PATH": os.getenv("ASCEND_HOME_PATH"),
                "visible_npus": count,
                "quantization": args.quantization,
                "latent_transport": "cpu",
            }
        ),
        flush=True,
    )
    if args.mode == "overlap":
        asyncio.run(_run_overlap(args))
    else:
        _run_pair(args)


if __name__ == "__main__":
    main()
