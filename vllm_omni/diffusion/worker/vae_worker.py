# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Standalone VAE decode process and its IPC payloads."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import queue
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
from vllm.logger import init_logger
from vllm.utils.torch_utils import set_default_torch_dtype

from vllm_omni.diffusion.data import DiffusionOutput, OmniDiffusionConfig
from vllm_omni.diffusion.ipc import pack_diffusion_output_shm
from vllm_omni.diffusion.worker.dit_vae_metrics import record_event, record_model
from vllm_omni.diffusion.worker.vae_ipc import NPUTensorIPC, copy_npu_tensor, ipc_from_wire, ipc_to_wire
from vllm_omni.platforms import current_omni_platform

if TYPE_CHECKING:
    from multiprocessing.connection import Connection

    from diffusers.models.autoencoders import AutoencoderKLQwenImage

logger = init_logger(__name__)


@dataclass
class VAEDecodeTask:
    """Minimal state needed to decode one Qwen-Image latent."""

    req_id: str
    latents: torch.Tensor | None
    height: int
    width: int
    output_type: str = "pil"
    stage_durations: dict[str, float] = field(default_factory=dict)
    latent_ipc: NPUTensorIPC | None = None
    dit_group: int = 0
    submitted_ns: int = 0
    received_ns: int = 0


@dataclass
class VAEDecodeResult:
    """Result envelope returned from the VAE process to the engine."""

    req_id: str
    result: DiffusionOutput | None = None
    error: str | None = None


def encode_vae_task(task: VAEDecodeTask) -> str:
    if task.latents is not None or task.latent_ipc is None:
        raise ValueError("Only descriptor-only NPU tasks may use the JSON transport.")
    return json.dumps(
        {
            "req_id": task.req_id,
            "height": task.height,
            "width": task.width,
            "output_type": task.output_type,
            "stage_durations": task.stage_durations,
            "latent_ipc": ipc_to_wire(task.latent_ipc),
            "dit_group": task.dit_group,
            "submitted_ns": task.submitted_ns,
        }
    )


def decode_vae_task(message: str) -> VAEDecodeTask:
    data = json.loads(message)
    payload = ipc_from_wire(data.pop("latent_ipc"))
    return VAEDecodeTask(latents=None, latent_ipc=payload, **data)


class VAEWorkerProc:
    """Own a VAE module and service decode tasks in a separate process."""

    def __init__(
        self,
        od_config: OmniDiffusionConfig,
        task_queue: mp.Queue,
        result_queue: mp.Queue,
    ) -> None:
        self.od_config = od_config
        self.task_queue = task_queue
        self.result_queue = result_queue
        self._batch_id = 0
        self.device = self._init_device()
        self.vae = self._load_vae()
        self.vae_scale_factor = 2 ** len(self.vae.temperal_downsample)
        record_model(self.device, self.vae)

    def _init_device(self) -> torch.device:
        device_index = int(getattr(self.od_config, "vae_device", 0))
        os.environ["LOCAL_RANK"] = str(device_index)
        device = current_omni_platform.get_torch_device(device_index)
        current_omni_platform.set_device(device)
        return device

    def _load_vae(self) -> AutoencoderKLQwenImage:
        # The distributed wrapper requires a DiT process group.  A standalone
        # VAE worker deliberately loads the underlying local diffusers module.
        from diffusers.models.autoencoders import AutoencoderKLQwenImage

        model = self.od_config.model
        local_files_only = os.path.exists(model)
        # Match the inline pipeline even when diffusers defaults to FP32.
        with set_default_torch_dtype(self.od_config.dtype):
            vae = AutoencoderKLQwenImage.from_pretrained(
                model,
                subfolder="vae",
                local_files_only=local_files_only,
                torch_dtype=self.od_config.dtype,
            ).to(self.device)
        vae.use_slicing = bool(self.od_config.vae_use_slicing)
        vae.use_tiling = bool(self.od_config.vae_use_tiling)
        logger.info("VAE_MODEL_READY device=%s dtype=%s", self.device, vae.dtype)
        return vae.eval()

    @staticmethod
    def _unpack_latents(
        latents: torch.Tensor,
        height: int,
        width: int,
        vae_scale_factor: int,
    ) -> torch.Tensor:
        batch_size, _, channels = latents.shape
        height = 2 * (int(height) // (vae_scale_factor * 2))
        width = 2 * (int(width) // (vae_scale_factor * 2))
        latents = latents.view(batch_size, height // 2, width // 2, channels // 4, 2, 2)
        latents = latents.permute(0, 3, 1, 4, 2, 5)
        return latents.reshape(batch_size, channels // 4, 1, height, width)

    def decode(self, task: VAEDecodeTask) -> DiffusionOutput:
        return self._decode_latents(task, self._copy_latents(task))

    def _copy_latents(self, task: VAEDecodeTask) -> torch.Tensor:
        copy_start = time.perf_counter()
        if task.latent_ipc is not None:
            # copy_npu_tensor synchronizes the destination before releasing
            # the imported mapping. A second device barrier is redundant.
            latents = copy_npu_tensor(task.latent_ipc, self.device, self.vae.dtype)
        elif task.latents is not None:
            latents = task.latents.to(device=self.device, dtype=self.vae.dtype)
            current_omni_platform.synchronize()
        else:
            raise ValueError("VAE task has neither latents nor an IPC descriptor.")
        task.stage_durations["vae_input_copy"] = time.perf_counter() - copy_start
        logger.info("VAE_LOCAL_COPY_END req_id=%s device=%s ts_ns=%d", task.req_id, self.device, time.monotonic_ns())
        return latents

    def prepare_latents(self, task: VAEDecodeTask, latents: torch.Tensor) -> torch.Tensor:
        latents = self._unpack_latents(latents, task.height, task.width, self.vae_scale_factor)
        latents_mean = (
            torch.tensor(self.vae.config.latents_mean)
            .view(1, self.vae.config.z_dim, 1, 1, 1)
            .to(latents.device, latents.dtype)
        )
        latents_std = 1.0 / torch.tensor(self.vae.config.latents_std).view(1, self.vae.config.z_dim, 1, 1, 1).to(
            latents.device, latents.dtype
        )
        return latents / latents_std + latents_mean

    def decode_prepared(self, latents: torch.Tensor) -> torch.Tensor:
        """One device-resident decode, also used by the standalone microbenchmark."""
        return self.vae.decode(latents, return_dict=False)[0][:, :, 0]

    def _decode_latents(self, task: VAEDecodeTask, latents: torch.Tensor) -> DiffusionOutput:
        if task.output_type == "latent":
            return DiffusionOutput(output=latents, stage_durations=task.stage_durations)

        latents = self.prepare_latents(task, latents)
        current_omni_platform.synchronize()
        logger.info("VAE_DECODE_BEGIN req_id=%s device=%s ts_ns=%d", task.req_id, self.device, time.monotonic_ns())
        with torch.inference_mode(), torch.profiler.record_function(f"vae_decode:{task.req_id}"):
            self._decode_start_ns = time.monotonic_ns()
            image = self.decode_prepared(latents)
            current_omni_platform.synchronize()
            self._decode_end_ns = time.monotonic_ns()
        task.stage_durations["vae_decode"] = (self._decode_end_ns - self._decode_start_ns) / 1e9
        logger.info("VAE_DECODE_END req_id=%s device=%s ts_ns=%d", task.req_id, self.device, time.monotonic_ns())
        return DiffusionOutput(output=image, stage_durations=task.stage_durations)

    def _collect_batch(self) -> tuple[list[VAEDecodeTask], str]:
        """Bound extra waiting by the oldest submission, including time queued.

        A zero/expired budget still permits taking immediately available tasks.
        No Queue.empty() or qsize() checks are needed across processes.
        """
        config = getattr(self, "od_config", None)
        limit = getattr(config, "vae_batch_size", 1)
        wait_ns = int(getattr(config, "vae_max_wait_ms", 0.0) * 1_000_000)
        tasks = []
        deadline = None
        while len(tasks) < limit:
            try:
                if deadline is None:
                    task = self.task_queue.get()
                else:
                    remaining = deadline - time.monotonic_ns()
                    task = (
                        self.task_queue.get(timeout=remaining / 1e9) if remaining > 0 else self.task_queue.get_nowait()
                    )
            except queue.Empty:
                return tasks, "timeout"
            if task is None:
                return tasks, "shutdown"
            if isinstance(task, str):
                try:
                    task = decode_vae_task(task)
                except Exception as exc:
                    # The normal path parses the descriptor only once.
                    req_id = json.loads(task)["req_id"]
                    logger.exception("VAE IPC metadata invalid for req_id=%s", req_id)
                    self.result_queue.put(VAEDecodeResult(req_id=req_id, error=f"VAE IPC metadata invalid: {exc}"))
                    continue
            if not isinstance(task, VAEDecodeTask):
                logger.error("VAE worker received unexpected task type %r", type(task))
                continue

            now = time.monotonic_ns()
            task.received_ns = now
            if not task.submitted_ns:
                task.submitted_ns = now
            expires = task.submitted_ns + wait_ns
            deadline = expires if deadline is None else min(deadline, expires)
            logger.info("VAE_RECEIVE req_id=%s group=%d ts_ns=%d", task.req_id, task.dit_group, now)
            tasks.append(task)
        return tasks, "full"

    def _return_output(self, task: VAEDecodeTask, output: DiffusionOutput, size: int, trigger: str) -> None:
        try:
            output.custom_output.update(
                dit_group=task.dit_group,
                vae_batch_id=self._batch_id,
                vae_batch_size=size,
                vae_batch_trigger=trigger,
            )
            if isinstance(output.output, torch.Tensor):
                output.output = output.output.detach().cpu()
            pack_diffusion_output_shm(output)
            result = VAEDecodeResult(req_id=task.req_id, result=output)
        except Exception as exc:
            logger.exception("VAE output packing failed for req_id=%s", task.req_id)
            result = VAEDecodeResult(req_id=task.req_id, error=str(exc))
        self.result_queue.put(result)

    def _process_batch(self, tasks: list[VAEDecodeTask], trigger: str) -> None:
        now = time.monotonic_ns()
        # Collection time after parsing the first descriptor. Includes parsing
        # subsequent descriptors, excludes waiting for the worker to become idle.
        self._formation_ms = (now - tasks[0].received_ns) / 1e6 if tasks[0].received_ns else None
        for task in tasks:
            task.stage_durations["vae_queue_wait"] = (now - task.submitted_ns) / 1e9
        if len(tasks) == 1:
            task = tasks[0]
            self._begin_decode(tasks, trigger)
            try:
                output = self.decode(task)
            except Exception as exc:
                logger.exception("VAE decode failed for req_id=%s", task.req_id)
                self.result_queue.put(VAEDecodeResult(req_id=task.req_id, error=str(exc)))
                return
            self._record_batch(tasks, trigger, output.output.shape[0])
            self._return_output(task, output, 1, trigger)
            return

        # Import each descriptor exactly once. An invalid peer mapping should
        # fail its request without dropping the other members of the batch.
        ready = []
        for task in tasks:
            try:
                latents = self._copy_latents(task)
                if latents.ndim != 3 or latents.shape[0] == 0:
                    raise ValueError(f"Expected nonempty packed latents, got {latents.shape}")
                ready.append((task, latents))
            except Exception as exc:
                logger.exception("VAE input failed for req_id=%s", task.req_id)
                self.result_queue.put(VAEDecodeResult(req_id=task.req_id, error=str(exc)))
        if not ready:
            return

        # Fixed-shape experiments need no sampling keys or buckets. Never
        # reinterpret a different resolution as the first request's dimensions.
        first, base = ready[0]
        if any(
            (t.height, t.width, t.output_type, x.shape[1:])
            != (first.height, first.width, first.output_type, base.shape[1:])
            for t, x in ready[1:]
        ):
            for pair in ready:
                self._decode_ready([pair], "incompatible")
        else:
            self._decode_ready(ready, trigger)

    def _record_batch(self, tasks: list[VAEDecodeTask], trigger: str, images: int) -> None:
        if not os.getenv("DIT_VAE_METRICS_DIR") or tasks[0].output_type == "latent":
            return
        record_event(
            "batch",
            vae_batch_id=self._batch_id,
            batch_size=images,
            request_ids=[t.req_id for t in tasks],
            dit_groups=[t.dit_group for t in tasks],
            trigger=trigger,
            batch_start_time=self._decode_start_ns,
            batch_end_time=self._decode_end_ns,
            decode_duration_ms=(self._decode_end_ns - self._decode_start_ns) / 1e6,
            queue_wait_time_ms=[t.stage_durations["vae_queue_wait"] * 1000 for t in tasks],
            batch_formation_wait_ms=self._formation_ms,
            input_copy_ms=[t.stage_durations["vae_input_copy"] * 1000 for t in tasks],
            source_export_ms=[
                t.stage_durations["vae_source_export"] * 1000 if "vae_source_export" in t.stage_durations else None
                for t in tasks
            ],
        )

    def _begin_decode(self, tasks: list[VAEDecodeTask], trigger: str) -> None:
        # Assign an ID per actual decode, even when a mixed-shape collection
        # has to be processed as individual requests.
        self._batch_id = getattr(self, "_batch_id", 0) + 1
        logger.info(
            "VAE_BATCH id=%d trigger=%s size=%d req_ids=%s groups=%s ts_ns=%d",
            self._batch_id,
            trigger,
            len(tasks),
            [t.req_id for t in tasks],
            [t.dit_group for t in tasks],
            time.monotonic_ns(),
        )

    def _decode_ready(self, ready: list[tuple[VAEDecodeTask, torch.Tensor]], trigger: str) -> None:
        self._begin_decode([task for task, _ in ready], trigger)
        first = ready[0][0]
        try:
            sizes = [x.shape[0] for _, x in ready]
            merged = torch.cat([x for _, x in ready], dim=0) if len(ready) > 1 else ready[0][1]
            decoded = self._decode_latents(first, merged)
            # A request can itself contain multiple images.
            images = decoded.output.split(sizes, dim=0)
        except Exception as exc:
            logger.exception("VAE batch decode failed for %d requests", len(ready))
            for task, _ in ready:
                self.result_queue.put(VAEDecodeResult(req_id=task.req_id, error=str(exc)))
            return
        self._record_batch([task for task, _ in ready], trigger, sum(sizes))
        for (task, _), image in zip(ready, images, strict=True):
            if "vae_decode" in first.stage_durations:
                task.stage_durations["vae_decode"] = first.stage_durations["vae_decode"]
            output = DiffusionOutput(output=image, stage_durations=task.stage_durations)
            self._return_output(task, output, len(ready), trigger)

    def busy_loop(self) -> None:
        while True:
            tasks, trigger = self._collect_batch()
            if tasks:
                self._process_batch(tasks, trigger)
            if trigger == "shutdown":
                return

    @staticmethod
    def worker_main(
        od_config: OmniDiffusionConfig,
        task_queue: mp.Queue,
        result_queue: mp.Queue,
        ready_writer: Connection,
    ) -> None:
        profiler = None
        try:
            worker = VAEWorkerProc(od_config, task_queue, result_queue)
            if getattr(od_config.profiler_config, "profiler", None) == "torch":
                from vllm_omni.profiler import create_omni_profiler

                profiler = create_omni_profiler(
                    od_config.profiler_config, worker_name="vae_worker", local_rank=od_config.vae_device
                )
                profiler.start()
            ready_writer.send({"status": "ready"})
            worker.busy_loop()
        except Exception as exc:
            logger.exception("VAE worker initialization or loop failed")
            try:
                ready_writer.send({"status": "error", "error": str(exc)})
            except (BrokenPipeError, EOFError, OSError):
                pass
        finally:
            ready_writer.close()
            # Wake a blocking engine-side collector on both normal and
            # unexpected VAE process exits.
            try:
                result_queue.put(None)
            except (OSError, ValueError):
                pass
            if profiler is not None:
                profiler.stop()


__all__ = ["VAEDecodeResult", "VAEDecodeTask", "VAEWorkerProc"]
