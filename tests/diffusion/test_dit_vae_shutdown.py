# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise the actual executor with lightweight spawn workers, without vLLM or a device."""

import importlib.util
import logging
import multiprocessing
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


def _dit(rank, config, writer, messages, wake, extension, args, tasks, group):
    with writer:
        if group == config.fail:
            writer.send({"status": "error", "error": "mock OOM"})
            return
        writer.send({"status": "ready", "result_handle": "test"})
    assert messages.get(timeout=15) == {"type": "shutdown"}
    assert not wake.is_set()


def _vae(config, tasks, results, writer):
    with writer:
        if config.fail == "vae":
            writer.send({"status": "error", "error": "mock VAE failure"})
            return
        writer.send({"status": "ready"})
    assert tasks.get(timeout=15) is None
    results.put(None)


@pytest.fixture
def executor(monkeypatch):
    root = Path(__file__).resolve().parents[2] / "vllm_omni/diffusion"

    def module(name, filename):
        spec = importlib.util.spec_from_file_location(name, root / filename)
        obj = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, obj)
        spec.loader.exec_module(obj)
        return obj

    deps = {
        "vllm.distributed.device_communicators.shm_broadcast": dict(MessageQueue=Mock()),
        "vllm.logger": dict(init_logger=logging.getLogger),
        "vllm.v1.engine.exceptions": dict(EngineDeadError=RuntimeError),
        "vllm_omni.diffusion.data": dict(SHUTDOWN_MESSAGE={"type": "shutdown"}, DiffusionOutput=object),
        "vllm_omni.diffusion.executor.abstract": dict(DiffusionExecutor=object),
        "vllm_omni.diffusion.ipc": dict(unpack_diffusion_output_shm=Mock()),
        "vllm_omni.diffusion.request": dict(OmniDiffusionRequest=object),
        "vllm_omni.diffusion.worker": dict(WorkerProc=SimpleNamespace(worker_main=_dit)),
        "vllm_omni.diffusion.worker.vae_worker": dict(
            VAEDecodeResult=object, VAEWorkerProc=SimpleNamespace(worker_main=_vae)
        ),
        "vllm_omni.platforms": dict(current_omni_platform=Mock()),
    }
    for name, attrs in deps.items():
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(**attrs))
    module("vllm_omni.diffusion.process_lifecycle", "process_lifecycle.py")
    mod = module("_cpu_executor", "executor/multiproc_executor.py")
    ctx = multiprocessing.get_context("spawn")
    children = []
    queues = []

    def process(**kwargs):
        p = ctx.Process(**kwargs)
        children.append(p)
        return p

    def broadcast(count):
        messages = ctx.Queue()
        queues.append(messages)
        return SimpleNamespace(export_handle=lambda: messages, enqueue=messages.put)

    mod.mp = SimpleNamespace(set_start_method=Mock(), Event=ctx.Event, Pipe=ctx.Pipe, Queue=ctx.Queue, Process=process)
    instance = mod.MultiprocDiffusionExecutor()
    instance.od_config = SimpleNamespace(
        num_gpus=1,
        dit_group_count=2,
        vae_device=2,
        enable_vae_disaggregation=True,
        worker_extension_cls=None,
        master_port=20000,
        settle_port=int,
        fail=None,
    )
    instance._init_broadcast_queue = broadcast
    instance._validate_vae_disaggregation_config = Mock()
    instance._init_result_queue = Mock(return_value=object())
    try:
        yield instance, children
    finally:
        for p in children:
            if p.pid is not None and p.is_alive():
                p.kill()
                p.join(timeout=3)
        for q in queues:
            q.cancel_join_thread()
            q.close()


def test_concurrent_shutdown_never_wakes(executor):
    instance, children = executor
    instance._init_executor()
    threads = [threading.Thread(target=instance.shutdown) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=12)
        assert not thread.is_alive()
    instance.shutdown()
    assert all(not event.is_set() for event in instance.wake_events)
    assert not instance._finalizer.alive and not instance.is_failed
    assert len(children) == 3 and all(p.exitcode == 0 for p in children)


@pytest.mark.parametrize(("fail", "count"), [("vae", 1), (0, 2), (1, 3)])
def test_partial_startup(executor, fail, count):
    instance, children = executor
    instance.od_config.fail = fail
    with pytest.raises(RuntimeError, match="mock"):
        instance._init_executor()
    assert len(children) == count and all(p.exitcode == 0 for p in children)
    assert not instance._finalizer.alive


def test_monitor_reaps_siblings(executor):
    instance, children = executor
    instance._init_executor()
    failed = threading.Event()
    instance.register_failure_callback(failed.set)
    children[0].kill()
    assert failed.wait(timeout=12)
    assert instance.is_failed and all(not p.is_alive() for p in children)
    instance.shutdown()


def test_cleanup_failure_can_be_retried(executor):
    instance, children = executor
    instance._init_executor()
    resources = instance.resources
    instance.resources = Mock(side_effect=RuntimeError("cleanup failed"))
    with pytest.raises(RuntimeError, match="cleanup failed"):
        instance.shutdown()
    assert instance._finalizer.alive and instance._processes == children
    instance.resources = resources
    instance.shutdown()
    assert not instance._finalizer.alive and all(p.exitcode == 0 for p in children)
