# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU transfer contract, runnable without vLLM, TorchNPU or device hardware."""

import multiprocessing as mp
import time
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.cpu


@pytest.fixture
def transport(monkeypatch):
    # Import the standalone transport without executing vllm_omni/__init__.py.
    # spawn inherits sys.path, so the child sees the same picklable module.
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "vllm_omni" / "diffusion" / "worker"))
    import vae_ipc

    return vae_ipc


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_cpu_snapshot_preserves_bits_and_metadata(transport, dtype):
    source = torch.randn(2, 64, 16, dtype=dtype).transpose(1, 2).requires_grad_()
    expected = source.detach().contiguous().clone()
    task = transport.VAEDecodeTask("check", source, 64, 64, dit_group=3, stage_durations={"denoise": 1.0})
    before = time.monotonic_ns()
    task.stage_for_queue()
    assert before <= task.submitted_ns <= time.monotonic_ns()
    assert task.latents is None and task.cpu_latents is not None
    assert len(task.cpu_latents.data) == expected.numel() * expected.element_size()
    source.detach().zero_()
    restored = task.to_device(torch.device("cpu"), dtype)
    assert not restored.requires_grad
    assert torch.equal(restored.view(torch.uint8), expected.view(torch.uint8))
    assert task.stage_durations["denoise"] == 1.0 and task.stage_durations["vae_cpu_pack"] >= 0
    assert task.dit_group == 3 and task.req_id == "check"
    with pytest.raises(ValueError, match="unsubmitted"):
        task.stage_for_queue()


def test_preserves_bf16_special_values_without_conversion(transport):
    bits = torch.tensor([0, -32768, 0x7F80, 0x7FC1], dtype=torch.int16).reshape(1, 1, 4)
    packed = transport.CPULatents.pack(bits.view(torch.bfloat16))
    assert torch.equal(packed.tensor().view(torch.int16), bits)


def test_destination_dtype(transport):
    x = torch.randn(1, 4, 4, dtype=torch.float32)
    task = transport.VAEDecodeTask("cast", x, 32, 32)
    task.stage_for_queue()
    assert torch.equal(task.to_device(torch.device("cpu"), torch.bfloat16), x.bfloat16())


@pytest.mark.parametrize("x", [None, torch.empty(0, 4, 4), torch.ones(3, 4), torch.ones(1, 4, 4, dtype=torch.int64)])
def test_bad_producer_input(transport, x):
    task = transport.VAEDecodeTask("invalid", x, 32, 32)
    with pytest.raises(ValueError):
        task.stage_for_queue()
    assert task.submitted_ns == 0


@pytest.mark.parametrize("field, value", [("dtype", "bad"), ("shape", (1, -1, 4)), ("data", bytearray(3))])
def test_bad_cpu_payload(transport, field, value):
    packed = transport.CPULatents.pack(torch.ones(1, 4, 4))
    setattr(packed, field, value)
    with pytest.raises(ValueError):
        packed.tensor()


def _submit(tasks, group):
    import vae_ipc

    # Full 1024 x 1024 packed BF16 input. Mutate the original before the
    # feeder is guaranteed to have serialized the message.
    x = torch.full((1, 4096, 64), group + 1.0, dtype=torch.bfloat16)
    task = vae_ipc.VAEDecodeTask(f"req-{group}", x, 1024, 1024, dit_group=group)
    task.stage_for_queue()
    tasks.put(task)
    x.zero_()


def test_spawn_two_producers_one_queue(transport):
    ctx = mp.get_context("spawn")
    tasks = ctx.Queue()
    children = [ctx.Process(target=_submit, args=(tasks, g)) for g in range(2)]
    try:
        for child in children:
            child.start()
        # Drain the queue before joining. A 512 KiB payload exceeds pipe capacity.
        received = [tasks.get(timeout=60) for _ in children]
        for child in children:
            child.join(30)
            assert child.exitcode == 0
        assert {t.dit_group for t in received} == {0, 1}
        for task in received:
            assert isinstance(task, transport.VAEDecodeTask)
            assert task.latents is None and task.req_id == f"req-{task.dit_group}"
            assert len(task.cpu_latents.data) == 524288
            actual = task.to_device(torch.device("cpu"), torch.bfloat16)
            assert torch.equal(actual, torch.full((1, 4096, 64), task.dit_group + 1.0, dtype=torch.bfloat16))
    finally:
        for child in children:
            if child.is_alive():
                child.terminate()
                child.join(10)
        tasks.close()
        tasks.join_thread()
