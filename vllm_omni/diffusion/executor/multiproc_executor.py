from __future__ import annotations

import copy
import math
import multiprocessing as mp
import multiprocessing.connection
import threading
import time
import weakref
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import zmq
from vllm.distributed.device_communicators.shm_broadcast import MessageQueue
from vllm.logger import init_logger
from vllm.v1.engine.exceptions import EngineDeadError

from vllm_omni.diffusion.data import SHUTDOWN_MESSAGE, DiffusionOutput
from vllm_omni.diffusion.executor.abstract import DiffusionExecutor
from vllm_omni.diffusion.ipc import unpack_diffusion_output_shm
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.worker import WorkerProc
from vllm_omni.diffusion.worker.vae_worker import VAEDecodeResult, VAEWorkerProc
from vllm_omni.platforms import current_omni_platform

if TYPE_CHECKING:
    from vllm_omni.diffusion.sched.interface import DiffusionSchedulerOutput
    from vllm_omni.diffusion.worker.utils import BaseRunnerOutput

logger = init_logger(__name__)

_DEQUEUE_TIMEOUT_S = 5.0


@dataclass
class _DiTChannel:
    broadcast: MessageQueue
    result: MessageQueue
    # A control RPC must never consume the reply to a concurrent denoise step.
    lock: threading.Lock = field(default_factory=threading.Lock)


@dataclass
class BackgroundResources:
    """
    Used as a finalizer for clean shutdown.
    """

    broadcast_mq: MessageQueue | None = None
    result_mq: MessageQueue | None = None
    num_workers: int = 0
    processes: list[mp.Process] | None = None
    wake_events: list[mp.Event] | None = None
    vae_task_queue: mp.Queue | None = None
    vae_result_queue: mp.Queue | None = None
    vae_process: mp.Process | None = None
    extra_broadcasts: list[MessageQueue] = field(default_factory=list)

    def __call__(self):
        """Clean up background resources."""
        if self.wake_events:
            for ev in self.wake_events:
                ev.set()

        # Give the shared VAE a chance to drain queued CPU payloads before
        # shutting down the DiT groups.
        if self.vae_task_queue is not None:
            try:
                self.vae_task_queue.put(None)
            except Exception as exc:
                logger.warning("Failed to send VAE shutdown sentinel: %s", exc)
        if self.vae_process is not None and self.vae_process.is_alive():
            self.vae_process.join(30)
            if self.vae_process.is_alive():
                logger.warning("Terminating VAE worker after drain timeout")
                self.vae_process.terminate()
                self.vae_process.join(30)

        for broadcast in (self.broadcast_mq, *self.extra_broadcasts):
            if broadcast is None:
                continue
            try:
                # Each group has a broadcast queue. All ranks see the sentinel.
                broadcast.enqueue(SHUTDOWN_MESSAGE, timeout=1.0)
            except Exception as exc:
                logger.warning("Failed to send shutdown signal: %s", exc)
        self.broadcast_mq = None
        self.result_mq = None
        self.extra_broadcasts.clear()

        if self.processes:
            for proc in self.processes:
                if not proc.is_alive():
                    continue
                proc.join(30)
                if proc.is_alive():
                    logger.warning("Terminating diffusion worker %s after timeout", proc.name)
                    proc.terminate()
                    proc.join(30)

        for q in (self.vae_task_queue, self.vae_result_queue):
            if q is not None:
                try:
                    # The reader is gone. If shutdown interrupted a large CPU
                    # payload the sentinel's feeder may still be blocked.
                    if q is self.vae_task_queue:
                        q.cancel_join_thread()
                    q.close()
                    if q is not self.vae_task_queue:
                        q.join_thread()
                except Exception as exc:
                    logger.warning("Failed to close VAE multiprocessing queue: %s", exc)


class MultiprocDiffusionExecutor(DiffusionExecutor):
    uses_multiproc: bool = True

    def _init_executor(self) -> None:
        mp.set_start_method("spawn", force=True)
        self._processes: list[mp.Process] = []
        self._closed = False
        self.is_failed = False
        self._failure_callbacks: list[Callable[[], None]] = []

        self._vae_task_queue = None
        self._vae_result_queue = None
        self._vae_process = None
        num_workers = self.od_config.num_gpus
        self.wake_events: list[mp.Event] = []
        self._broadcast_mq = None
        self._result_mq = None
        self._dit_channels: list[_DiTChannel] = []
        extra_broadcasts = []

        try:
            self.dit_group_count = getattr(self.od_config, "dit_group_count", 1)
            if getattr(self.od_config, "enable_vae_disaggregation", False) is True:
                self._validate_vae_disaggregation_config()
                self._vae_task_queue = mp.Queue()
                self._vae_result_queue = mp.Queue()
                self._vae_process = self._launch_vae_worker()
                self._processes.append(self._vae_process)
            elif self.dit_group_count != 1:
                raise ValueError("Multiple DiT groups require enable_vae_disaggregation=True.")

            for group_id in range(self.dit_group_count):
                group_config = self.od_config
                if group_id:
                    # The previous group is ready and owns its rendezvous port.
                    group_config = copy.copy(self.od_config)
                    group_config.master_port = self.od_config.settle_port(self.od_config.master_port + group_id)
                events = [mp.Event() for _ in range(num_workers)]
                self.wake_events.extend(events)
                broadcast = self._init_broadcast_queue(num_workers)
                if group_id:
                    extra_broadcasts.append(broadcast)
                else:
                    self._broadcast_mq = broadcast
                processes, result_handle = self._launch_workers(
                    broadcast.export_handle(), events, self._vae_task_queue, group_id, group_config
                )
                self._processes.extend(processes)
                result = self._init_result_queue(result_handle)
                if result is None:
                    raise RuntimeError(f"No reply channel for DiT group {group_id}.")
                if group_id == 0:
                    self._result_mq = result
                self._dit_channels.append(_DiTChannel(broadcast, result))
        except Exception:
            BackgroundResources(
                broadcast_mq=self._broadcast_mq,
                extra_broadcasts=extra_broadcasts,
                result_mq=self._result_mq,
                num_workers=num_workers,
                processes=self._processes,
                wake_events=self.wake_events,
                vae_task_queue=self._vae_task_queue,
                vae_result_queue=self._vae_result_queue,
                vae_process=self._vae_process,
            )()
            raise

        self.resources = BackgroundResources(
            broadcast_mq=self._broadcast_mq,
            extra_broadcasts=extra_broadcasts,
            result_mq=self._result_mq,
            num_workers=num_workers,
            processes=self._processes,
            wake_events=self.wake_events,
            vae_task_queue=self._vae_task_queue,
            vae_result_queue=self._vae_result_queue,
            vae_process=self._vae_process,
        )
        self._finalizer = weakref.finalize(self, self.resources)

        self.start_worker_monitor()

    def _validate_vae_disaggregation_config(self) -> None:
        if not getattr(self.od_config, "step_execution", False):
            raise ValueError("enable_vae_disaggregation=True requires step_execution=True.")
        if self.od_config.model_class_name != "QwenImagePipeline":
            raise ValueError(
                "VAE disaggregation MVP currently supports only QwenImagePipeline, "
                f"got {self.od_config.model_class_name!r}."
            )
        parallel_config = self.od_config.parallel_config
        if parallel_config.data_parallel_size != 1:
            raise ValueError(
                "Each DiT group requires data_parallel_size=1. Use dit_group_count for independent replicas."
            )
        if parallel_config.pipeline_parallel_size != 1:
            raise ValueError("VAE disaggregation MVP currently requires pipeline_parallel_size=1.")
        if parallel_config.vae_patch_parallel_size != 1:
            raise ValueError("Standalone VAE worker requires vae_patch_parallel_size=1.")
        if self.od_config.num_gpus != parallel_config.world_size:
            raise ValueError("VAE disaggregation requires num_gpus to equal the DiT parallel_config.world_size.")
        for name in ("dit_group_count", "vae_batch_size"):
            value = getattr(self.od_config, name, 1)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        wait_ms = getattr(self.od_config, "vae_max_wait_ms", 0.0)
        if (
            isinstance(wait_ms, bool)
            or not isinstance(wait_ms, (int, float))
            or not math.isfinite(wait_ms)
            or wait_ms < 0
        ):
            raise ValueError("vae_max_wait_ms must be a finite non-negative number.")
        num_dit_workers = self.od_config.num_gpus * getattr(self.od_config, "dit_group_count", 1)
        vae_device = self.od_config.vae_device
        if isinstance(vae_device, bool) or not isinstance(vae_device, int) or vae_device < 0:
            raise ValueError("vae_device must be a non-negative local device index.")
        if vae_device < num_dit_workers:
            raise ValueError(f"vae_device={vae_device} overlaps DiT devices {list(range(num_dit_workers))}.")
        visible_count = current_omni_platform.get_device_count()
        if max(num_dit_workers - 1, vae_device) >= visible_count:
            raise ValueError(
                f"DiT uses {num_dit_workers} device(s), vae_device={vae_device}, but only {visible_count} are visible. "
                "Include the VAE device in stage runtime.devices and the platform visibility environment."
            )
        logger.info("VAE_DEVICE_MAP dit_local_devices=%s vae_local_device=%d", list(range(num_dit_workers)), vae_device)

    def _launch_vae_worker(self) -> mp.Process:
        ready_reader, ready_writer = mp.Pipe(duplex=False)
        process = mp.Process(
            target=VAEWorkerProc.worker_main,
            args=(
                self.od_config,
                self._vae_task_queue,
                self._vae_result_queue,
                ready_writer,
            ),
            name="VAEWorker-0",
            daemon=True,
        )
        try:
            process.start()
        except Exception:
            ready_reader.close()
            ready_writer.close()
            raise
        ready_writer.close()
        if not ready_reader.poll(300):
            ready_reader.close()
            process.terminate()
            process.join(30)
            raise TimeoutError("VAE worker initialization timed out after 300 seconds.")
        try:
            ready = ready_reader.recv()
        except EOFError as exc:
            process.join(30)
            if process.is_alive():
                process.terminate()
                process.join(30)
            raise RuntimeError("VAE worker exited before reporting ready.") from exc
        finally:
            ready_reader.close()
        if ready.get("status") != "ready":
            process.join(30)
            if process.is_alive():
                process.terminate()
                process.join(30)
            raise RuntimeError(f"VAE worker initialization failed: {ready.get('error', 'unknown error')}")
        logger.info("Standalone VAE worker is ready on device %s", self.od_config.vae_device)
        return process

    def _init_broadcast_queue(self, num_workers: int) -> MessageQueue:
        return MessageQueue(
            n_reader=num_workers,
            n_local_reader=num_workers,
            local_reader_ranks=list(range(num_workers)),
        )

    def _init_result_queue(self, result_handle) -> MessageQueue | None:
        if result_handle is None:
            logger.error("Failed to get result queue handle from workers")
            return None
        return MessageQueue.create_from_handle(result_handle, 0)

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("DiffusionExecutor is closed.")
        if self._result_mq is None:
            raise RuntimeError("Result queue not initialized")

    def _dequeue_one_with_failure_polling(self, deadline: float | None, method: str, result_mq=None) -> Any:
        """Block until one result message, polling ``is_failed`` between chunk timeouts."""
        while True:
            if deadline is None:
                chunk_timeout = _DEQUEUE_TIMEOUT_S
            else:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"RPC call to {method} timed out.")
                chunk_timeout = min(_DEQUEUE_TIMEOUT_S, remaining)
            try:
                return (result_mq if result_mq is not None else self._result_mq).dequeue(timeout=chunk_timeout)
            except (TimeoutError, zmq.error.Again):
                if self.is_failed or self._closed:
                    raise EngineDeadError()
                continue

    def _launch_workers(self, broadcast_handle, wake_events, vae_task_queue, group_id, od_config):
        logger.info(
            "Starting DiT group %d on master port %d, local devices=%s",
            group_id,
            od_config.master_port,
            list(range(group_id * od_config.num_gpus, (group_id + 1) * od_config.num_gpus)),
        )

        num_gpus = od_config.num_gpus
        processes = []

        # Extract worker_extension_cls and custom_pipeline_args from od_config
        worker_extension_cls = od_config.worker_extension_cls
        custom_pipeline_args = getattr(od_config, "custom_pipeline_args", None)

        # Launch all worker processes
        scheduler_pipe_readers = []
        scheduler_pipe_writers = []

        for i in range(num_gpus):
            reader, writer = mp.Pipe(duplex=False)
            scheduler_pipe_writers.append(writer)
            process = mp.Process(
                target=WorkerProc.worker_main,
                args=(
                    i,  # rank
                    od_config,
                    writer,
                    broadcast_handle,
                    wake_events[i],
                    worker_extension_cls,
                    custom_pipeline_args,
                    vae_task_queue if i == 0 else None,
                    group_id,
                ),
                name=f"DiffusionWorker-{group_id}-{i}",
                daemon=True,
            )
            scheduler_pipe_readers.append(reader)
            try:
                process.start()
            except Exception:
                for started_process in processes:
                    if started_process.is_alive():
                        started_process.terminate()
                    started_process.join(30)
                for pipe in (*scheduler_pipe_readers, *scheduler_pipe_writers):
                    pipe.close()
                raise
            processes.append(process)

        # Wait for all workers to be ready
        scheduler_infos = []
        result_handle = None
        for writer in scheduler_pipe_writers:
            writer.close()

        try:
            for i, reader in enumerate(scheduler_pipe_readers):
                try:
                    if self.vae_disaggregation_enabled and not reader.poll(300):
                        raise TimeoutError(f"DiT rank {i} initialization timed out after 300 seconds.")
                    data = reader.recv()
                except EOFError:
                    logger.error(f"Rank {i} scheduler is dead. Please check if there are relevant logs.")
                    processes[i].join(30)
                    logger.error(f"Exit code: {processes[i].exitcode}")
                    raise

                if data["status"] != "ready":
                    raise RuntimeError("Initialization failed. Please see the error messages above.")

                if i == 0:
                    result_handle = data.get("result_handle")

                scheduler_infos.append(data)
        except Exception:
            for process in processes:
                if process.is_alive():
                    process.terminate()
                process.join(30)
            raise
        finally:
            for reader in scheduler_pipe_readers:
                reader.close()

        logger.debug("All workers are ready")

        return processes, result_handle

    def start_worker_monitor(self) -> None:
        # Monitors worker process liveness. If any die unexpectedly,
        # logs an error, shuts down the executor and invokes the failure
        # callback to inform the engine.
        sentinels = [p.sentinel for p in self._processes]
        if not sentinels:
            return

        def _monitor() -> None:
            try:
                finished = multiprocessing.connection.wait(sentinels)
            except OSError:
                return

            if self._closed:
                return

            dead = [p.name for p in self._processes if p.sentinel in finished]
            if dead:
                logger.error(
                    "Diffusion worker(s) died unexpectedly: %s",
                    dead,
                )
                self.is_failed = True
                vae_result_queue = getattr(self, "_vae_result_queue", None)
                if vae_result_queue is not None:
                    vae_result_queue.put(None)

            self.shutdown()

            for cb in self._failure_callbacks:
                try:
                    cb()
                except Exception:
                    logger.exception("failure_callback raised")

        t = threading.Thread(target=_monitor, daemon=True, name="diffusion-worker-monitor")
        t.start()

    def register_failure_callback(
        self,
        callback: Callable[[], None],
    ) -> None:
        """Register a callback invoked when a worker process dies."""
        self._failure_callbacks.append(callback)

    def add_req(self, request: OmniDiffusionRequest) -> DiffusionOutput:
        self._ensure_open()
        rpc_request = {
            "type": "rpc",
            "method": "generate",
            "args": (request,),
            "kwargs": {},
            "output_rank": 0,
            "exec_all_ranks": True,
        }

        try:
            self._broadcast_mq.enqueue(rpc_request)
            response = self._result_mq.dequeue()

            try:
                unpack_diffusion_output_shm(response)
            except Exception as e:
                logger.warning("SHM unpack failed (data may already be inline): %s", e)

            if isinstance(response, dict) and response.get("status") == "error":
                raise RuntimeError(
                    f"Worker failed with error '{response.get('error')}', "
                    "please check the stack trace above for the root cause"
                )
            if not isinstance(response, DiffusionOutput):
                raise RuntimeError(f"Unexpected response type for generate: {type(response)!r}")
            return response
        except Exception as e:
            logger.error(f"Generate call failed: {e}")
            raise

    def execute_request(self, scheduler_output: DiffusionSchedulerOutput) -> BaseRunnerOutput:
        """Adapt request-mode scheduler output to worker execute_model RPC."""
        from vllm_omni.diffusion.worker.utils import RunnerOutput

        self._ensure_open()
        if scheduler_output.num_scheduled_reqs != 1:
            raise ValueError(
                f"Request mode currently supports batch_size=1, "
                f"but got {scheduler_output.num_scheduled_reqs} scheduled requests."
            )

        new_req = scheduler_output.scheduled_new_reqs[0]
        result = self.collective_rpc(
            "execute_model",
            args=(new_req.req, self.od_config),
            unique_reply_rank=0,
            exec_all_ranks=True,
        )
        if not isinstance(result, DiffusionOutput):
            raise RuntimeError(f"Unexpected response type for execute_request: {type(result)!r}")

        return RunnerOutput(
            req_id=new_req.sched_req_id,
            step_index=None,
            finished=True,
            result=result,
        )

    def execute_step(self, scheduler_output: DiffusionSchedulerOutput) -> BaseRunnerOutput:
        """Forward step-mode scheduler output to worker execute_stepwise RPC."""
        return self.execute_group_step(0, scheduler_output)

    def execute_group_step(self, group_id: int, scheduler_output: DiffusionSchedulerOutput) -> BaseRunnerOutput:
        """Only the owning replica may update a cached denoising state."""
        from vllm_omni.diffusion.worker.utils import BaseRunnerOutput, BatchRunnerOutput, RunnerOutput

        self._ensure_open()
        if getattr(self, "dit_group_count", 1) == 1:
            result = self.collective_rpc(
                "execute_stepwise", args=(scheduler_output,), unique_reply_rank=0, exec_all_ranks=True
            )
        else:
            result = self._group_rpc(
                group_id,
                {
                    "type": "rpc",
                    "method": "execute_stepwise",
                    "args": (scheduler_output,),
                    "output_rank": 0,
                    "exec_all_ranks": True,
                },
                None,
            )

        if isinstance(result, BaseRunnerOutput):
            return result
        if isinstance(result, DiffusionOutput):
            if result.error and scheduler_output.num_scheduled_reqs > 1:
                return BatchRunnerOutput.from_list(
                    [
                        RunnerOutput(req_id=rid, finished=True, result=DiffusionOutput(error=result.error))
                        for rid in scheduler_output.scheduled_req_ids
                    ]
                )
            req_id = scheduler_output.scheduled_req_ids[0] if scheduler_output.scheduled_req_ids else ""
            return RunnerOutput(
                req_id=req_id,
                step_index=None,
                finished=True,
                result=result,
            )
        else:
            raise RuntimeError(f"Unexpected response type for execute_step: {type(result)!r}")

    def collective_rpc(
        self,
        method: str,
        timeout: float | None = None,
        args: tuple = (),
        kwargs: dict | None = None,
        unique_reply_rank: int | None = None,
        exec_all_ranks: bool = False,
    ) -> Any:
        self._ensure_open()

        deadline = None if timeout is None else time.monotonic() + timeout
        kwargs = kwargs or {}

        # Prepare RPC request message
        # When unique_reply_rank is None, all workers must execute the RPC
        # but only rank 0 can reply (it's the only one with a result_mq).
        rpc_request = {
            "type": "rpc",
            "method": method,
            "args": args,
            "kwargs": kwargs,
            "output_rank": unique_reply_rank if unique_reply_rank is not None else 0,
            "exec_all_ranks": unique_reply_rank is None or exec_all_ranks,
        }

        if getattr(self, "dit_group_count", 1) > 1:
            if unique_reply_rank not in (None, 0):
                raise ValueError("Only group leaders can reply to a DiT RPC.")
            replies = [self._group_rpc(i, rpc_request, deadline) for i in range(self.dit_group_count)]
            return replies[0] if unique_reply_rank is not None else replies

        try:
            # Broadcast RPC request to all workers via unified message queue
            self._broadcast_mq.enqueue(rpc_request)

            # Only rank 0 has a result_mq, so we always expect exactly 1 response
            num_responses = 1

            responses = []
            for _ in range(num_responses):
                response = self._dequeue_one_with_failure_polling(deadline, method)

                try:
                    unpack_diffusion_output_shm(response)
                except Exception as e:
                    logger.warning("SHM unpack failed (data may already be inline): %s", e)

                # Check if response indicates an error
                if isinstance(response, dict) and response.get("status") == "error":
                    raise RuntimeError(
                        f"Worker failed with error '{response.get('error')}', "
                        "please check the stack trace above for the root cause"
                    )

                responses.append(response)

            return responses[0] if unique_reply_rank is not None else responses
        except Exception as e:
            logger.error(f"RPC call failed: {e}")
            raise

    def _group_rpc(self, group_id: int, message: dict, deadline: float | None) -> Any:
        channel = self._dit_channels[group_id]
        timeout = -1 if deadline is None else max(0, deadline - time.monotonic())
        if not channel.lock.acquire(timeout=timeout):
            raise TimeoutError(f"DiT group {group_id} is busy.")
        try:
            self._ensure_open()
            channel.broadcast.enqueue(message)
            reply = self._dequeue_one_with_failure_polling(deadline, message["method"], channel.result)
            if isinstance(reply, dict) and reply.get("status") == "error":
                raise RuntimeError(f"DiT group {group_id} failed: {reply.get('error')}")
            unpack_diffusion_output_shm(reply)
            return reply
        finally:
            channel.lock.release()

    def check_health(self) -> None:
        if self.is_failed:
            raise EngineDeadError()
        self._ensure_open()
        for p in self._processes:
            if not p.is_alive():
                self.is_failed = True
                raise EngineDeadError(f"Worker process {p.name} is dead")

    @property
    def vae_disaggregation_enabled(self) -> bool:
        return getattr(self, "_vae_result_queue", None) is not None

    def get_vae_result(self, timeout: float | None = None) -> VAEDecodeResult | None:
        if self._vae_result_queue is None:
            raise RuntimeError("VAE result queue is not initialized.")
        result = self._vae_result_queue.get(timeout=timeout)
        if result is None:
            return None
        if not isinstance(result, VAEDecodeResult):
            raise RuntimeError(f"Unexpected VAE result type: {type(result)!r}")
        if result.result is not None:
            unpack_diffusion_output_shm(result.result)
        return result

    def shutdown(self) -> None:
        self._closed = True
        try:
            self._finalizer()
        finally:
            self._broadcast_mq = None
            self._result_mq = None
            self._vae_task_queue = None
            self._vae_result_queue = None
            self._vae_process = None
            self._dit_channels = []
            self.resources = None
            self._processes = []
