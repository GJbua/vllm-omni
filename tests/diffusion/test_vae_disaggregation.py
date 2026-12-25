# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for independent denoisers and shared Qwen VAE batching."""

import asyncio
import json
import queue
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_omni.diffusion import diffusion_engine as engine_module
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.diffusion_engine import DiffusionEngine
from vllm_omni.diffusion.executor.multiproc_executor import MultiprocDiffusionExecutor, _DiTChannel
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.sched import StepScheduler
from vllm_omni.diffusion.sched.dit_groups import DiTGroupRouter
from vllm_omni.diffusion.worker import vae_worker as vae_module
from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker, WorkerWrapperBase
from vllm_omni.diffusion.worker.utils import RunnerOutput
from vllm_omni.diffusion.worker.vae_worker import VAEDecodeTask, VAEWorkerProc
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = pytest.mark.cpu


def _request(rid):
    return OmniDiffusionRequest(
        prompts=["cup"], request_ids=[rid], sampling_params=OmniDiffusionSamplingParams(num_inference_steps=2)
    )


def _task(rid, value, rows=1, **kwargs):
    return VAEDecodeTask(rid, torch.full((rows, 4, 4), float(value)), 32, 32, **kwargs)


@pytest.fixture
def worker(monkeypatch):
    monkeypatch.setattr(vae_module.current_omni_platform, "synchronize", lambda: None)
    vae = object.__new__(VAEWorkerProc)
    vae.task_queue = queue.Queue()
    vae.result_queue = queue.Queue()
    vae.od_config = SimpleNamespace(vae_batch_size=2, vae_max_wait_ms=10)
    vae.device = torch.device("cpu")
    vae.vae_scale_factor = 8
    vae.vae = SimpleNamespace(
        config=SimpleNamespace(z_dim=1, latents_mean=[0], latents_std=[1]),
        dtype=torch.float32,
        decode=Mock(side_effect=lambda x, **kwargs: (x * 2,)),
    )
    return vae


def test_full_batch_single_decode_split_by_rows(worker):
    for task in (_task("b", 7, 2, dit_group=1), _task("a", 3), None):
        worker.task_queue.put(task)
    worker.busy_loop()
    assert worker.vae.decode.call_count == 1
    assert worker.vae.decode.call_args.args[0].shape == (3, 1, 1, 4, 4)
    for rid, group, rows, value in [("b", 1, 2, 14), ("a", 0, 1, 6)]:
        reply = worker.result_queue.get_nowait()
        assert reply.req_id == rid and reply.error is None
        torch.testing.assert_close(reply.result.output, torch.full((rows, 1, 4, 4), float(value)))
        assert reply.result.custom_output == dict(dit_group=group, vae_batch_id=1, vae_batch_size=2, vae_batch_trigger="full")
    assert worker.result_queue.empty()


def test_batch_trace_is_one_record_per_decode(worker, monkeypatch, tmp_path):
    monkeypatch.setenv("DIT_VAE_METRICS_DIR", str(tmp_path))
    for i in range(3):
        task = _task(str(i), i, dit_group=i % 2)
        task.stage_for_queue()
        worker.task_queue.put(task)
    worker.task_queue.put(None)
    worker.busy_loop()
    path, = tmp_path.glob("worker-*.jsonl")
    batches = [json.loads(line) for line in path.read_text().splitlines()]
    assert [b["request_ids"] for b in batches] == [["0", "1"], ["2"]]
    assert [b["batch_size"] for b in batches] == [2, 1]
    assert [b["vae_batch_id"] for b in batches] == [1, 2]
    assert worker.vae.decode.call_count == len(batches)
    for b in batches:
        assert b["batch_end_time"] - b["batch_start_time"] == pytest.approx(b["decode_duration_ms"] * 1e6)
        assert len(b["input_copy_ms"]) == len(b["queue_wait_time_ms"]) == b["batch_size"]
        assert b["latent_transport"] == "cpu"
        assert len(b["source_cpu_pack_ms"]) == len(b["submit_to_receive_ms"]) == b["batch_size"]
        assert all(t >= 0 for t in b["source_cpu_pack_ms"])
        assert all(0 <= t <= q for t, q in zip(b["submit_to_receive_ms"], b["queue_wait_time_ms"], strict=True))


def test_deadline_includes_queue_age_and_never_resets(worker, monkeypatch):
    worker.od_config.vae_batch_size = 3
    # First task entered the queue at 1ms. At 4ms and 9ms, 7ms and 2ms remain.
    clock = iter([4, 4, 9, 9])
    monkeypatch.setattr(vae_module, "time", SimpleNamespace(monotonic_ns=lambda: next(clock) * 1_000_000))
    worker.task_queue = Mock()
    worker.task_queue.get.side_effect = [
        _task("a", 1, submitted_ns=1_000_000),
        _task("b", 2, submitted_ns=8_000_000),
        queue.Empty,
    ]
    tasks, trigger = worker._collect_batch()
    assert trigger == "timeout" and [t.req_id for t in tasks] == ["a", "b"]
    assert [c.kwargs.get("timeout") for c in worker.task_queue.get.call_args_list] == [None, 0.007, 0.002]


def test_zero_wait_and_expired_budget_do_not_block(worker):
    worker.task_queue.put(_task("a", 1, submitted_ns=1))
    tasks, reason = worker._collect_batch()
    assert reason == "timeout" and [t.req_id for t in tasks] == ["a"]
    worker.od_config.vae_max_wait_ms = 0
    worker.task_queue.put(_task("b", 2))
    worker.task_queue.put(_task("c", 3))
    tasks, reason = worker._collect_batch()
    assert reason == "full" and [t.req_id for t in tasks] == ["b", "c"]


def test_shutdown_flushes_partial_batch(worker):
    worker.task_queue.put(_task("a", 1))
    worker.task_queue.put(None)
    worker.busy_loop()
    result = worker.result_queue.get_nowait().result
    assert result.custom_output["vae_batch_trigger"] == "shutdown"
    assert result.custom_output["vae_batch_size"] == 1


def test_bad_input_isolated_and_decode_errors_fan_out(worker):
    bad = _task("bad", 1)
    bad.latents = None
    worker._process_batch([bad, _task("good", 2)], "full")
    assert "neither latents" in worker.result_queue.get_nowait().error
    assert worker.result_queue.get_nowait().result.custom_output["vae_batch_size"] == 1
    worker.vae.decode.side_effect = RuntimeError("batch failed")
    worker._process_batch([_task("a", 1), _task("b", 2)], "full")
    replies = [worker.result_queue.get_nowait() for _ in range(2)]
    assert [(r.req_id, r.error) for r in replies] == [("a", "batch failed"), ("b", "batch failed")]


def test_different_aspect_ratios_are_never_combined(worker):
    a, b = _task("a", 1), _task("b", 2)
    b.height, b.width = 16, 64
    worker._process_batch([a, b], "full")
    assert worker.vae.decode.call_count == 2
    assert worker.result_queue.get_nowait().result.output.shape[-2:] == (4, 4)
    assert worker.result_queue.get_nowait().result.output.shape[-2:] == (2, 8)


def test_config_from_kwargs_and_tp_device_mapping(monkeypatch):
    config = OmniDiffusionConfig.from_kwargs(
        model_class_name="QwenImagePipeline", step_execution=True, enable_vae_disaggregation=True,
        parallel_config={"tensor_parallel_size": 2}, dit_group_count=2, vae_device=4,
        vae_batch_size=3, vae_max_wait_ms=2.5,
    )
    assert (config.dit_group_count, config.vae_batch_size, config.vae_max_wait_ms) == (2, 3, 2.5)
    assert config.num_gpus == 2
    executor = object.__new__(MultiprocDiffusionExecutor)
    executor.od_config = config
    monkeypatch.setattr(vae_module.current_omni_platform, "get_device_count", lambda: 5)
    executor._validate_vae_disaggregation_config()
    for rank in [0, 1]:
        wrapper = WorkerWrapperBase(gpu_id=rank, group_id=1, od_config=config, base_worker_class=SimpleNamespace)
        assert (wrapper.worker.rank, wrapper.worker.local_rank) == (rank, 2 + rank)
    for name, value in [("vae_device", 3), ("dit_group_count", 0), ("vae_batch_size", True),
                        ("vae_max_wait_ms", -1), ("vae_max_wait_ms", float("nan"))]:
        original = getattr(config, name)
        setattr(config, name, value)
        with pytest.raises(ValueError, match=name):
            executor._validate_vae_disaggregation_config()
        setattr(config, name, original)


def test_group_affinity_survives_preempt_and_deferred_first_dispatch():
    scheduler = StepScheduler()
    scheduler.initialize(SimpleNamespace(max_num_seqs=2))
    router = DiTGroupRouter(2, 1)
    for rid in ["a", "b"]:
        scheduler.add_request(_request(rid))
    assert router.select(scheduler.schedule(), 1).scheduled_new_reqs[0].sched_req_id == "b"
    assert router.select(scheduler.schedule(), 0).scheduled_new_reqs[0].sched_req_id == "a"
    assert scheduler.preempt_request("b")
    assert router.select(scheduler.schedule(), 1).scheduled_cached_reqs.sched_req_ids == ["b"]
    assert router.select(scheduler.schedule(), 0).scheduled_cached_reqs.sched_req_ids == ["a"]
    router.release("b")
    assert router.owners == {"a": 0} and not router.pending


@pytest.mark.asyncio
async def test_two_groups_progress_independently_and_share_one_vae(monkeypatch, worker):
    """Run real scheduler, group RPC, rank-zero submission, VAE loop and collector on CPU."""
    config = SimpleNamespace(
        dit_group_count=2, num_gpus=1, max_num_seqs=1, step_execution=True, enable_vae_disaggregation=True
    )
    worker.od_config.vae_max_wait_ms = 2000
    executor = object.__new__(MultiprocDiffusionExecutor)
    executor._closed = executor.is_failed = False
    executor.dit_group_count = 2
    executor._vae_result_queue = worker.result_queue
    executor._dit_channels = []
    executor.shutdown = lambda: (worker.task_queue.put(None), vae_thread.join(5), worker.result_queue.put(None))
    fast_done = threading.Event()
    steps = {}

    def channel(group):
        replies = queue.Queue()
        dit = object.__new__(DiffusionWorker)
        dit.od_config = config
        dit.rank, dit.local_rank, dit.lora_manager = 0, group, None
        dit.vae_task_queue = worker.task_queue

        def step(output):
            rid, = output.scheduled_req_ids
            assert rid == ("a", "b")[group]
            steps[rid] = steps.get(rid, 0) + 1
            assert bool(output.scheduled_new_reqs) == (steps[rid] == 1)
            if group == 0:
                # With a step barrier this cannot succeed.
                assert fast_done.wait(3)
            elif steps[rid] == 2:
                fast_done.set()
            done = steps[rid] == 2
            return RunnerOutput(req_id=rid, step_index=steps[rid], denoise_completed=done,
                                vae_task=_task(rid, group + 1) if done else None)

        dit.model_runner = SimpleNamespace(execute_stepwise=step)
        broadcast = SimpleNamespace(enqueue=lambda msg: replies.put(dit.execute_stepwise(*msg["args"])))
        return _DiTChannel(broadcast, SimpleNamespace(dequeue=replies.get))

    executor._dit_channels = [channel(0), channel(1)]
    executor._result_mq = executor._dit_channels[0].result
    monkeypatch.setattr(engine_module.DiffusionExecutor, "get_class", lambda _: lambda config: executor)
    monkeypatch.setattr(engine_module, "get_diffusion_post_process_func", lambda _: None)
    monkeypatch.setattr(engine_module, "get_diffusion_pre_process_func", lambda _: None)
    monkeypatch.setattr(DiffusionEngine, "_dummy_run", lambda *args: None)
    vae_thread = threading.Thread(target=worker.busy_loop, daemon=True)
    vae_thread.start()
    engine = DiffusionEngine(config)
    try:
        await engine._check_and_start_background_loop()
        results = await asyncio.wait_for(
            asyncio.gather(*(engine.async_add_req_and_wait_for_response(_request(rid)) for rid in ["a", "b"])), 8
        )
        assert [r.error for r in results] == [None, None]
        assert [r.custom_output["dit_group"] for r in results] == [0, 1]
        assert [r.output[0, 0, 0, 0].item() for r in results] == [2, 4]
        assert worker.vae.decode.call_count == 1
        assert not engine._out_queue and not engine._pending_vae_results and not engine.scheduler.get_decoding_req_ids()
        assert not engine._dit_router.owners and not engine._dit_router.pending
    finally:
        engine.close()
    assert not vae_thread.is_alive()
