# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only contracts. All fixtures live in memory or pytest temporary directories."""

import csv
import importlib.util
import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from benchmarks.dit_vae import benchmark_vae_batch as micro
from benchmarks.dit_vae.benchmark import metrics
from benchmarks.dit_vae.common import jsonl, load, save, write_rows
from benchmarks.dit_vae.memory import Monitor, parse_smi, summarize_memory
from benchmarks.dit_vae.run_experiments import arguments, next_attempt, plan, run_trial
from benchmarks.dit_vae.summarize_results import aggregate, summarize
from benchmarks.dit_vae.traces import batch_summary, measured_traces, validate_models

pytestmark = [pytest.mark.cpu, pytest.mark.benchmark]


def args(*extra):
    return arguments(["--model", "local-model", "--devices", "0,1,2,3,4,5,6,7", *extra])


def test_plan_compact_and_matched(tmp_path):
    spec = plan(args("--dry-run", "--output-dir", str(tmp_path / "nonexistent")))
    assert not (tmp_path / "nonexistent").exists()
    assert spec["online_trials"] == 28 and spec["online_requests"] == 1792
    b7, b8, split, single = spec["deployments"]
    assert [len(d["trials"]) for d in spec["deployments"]] == [8, 8, 8, 4]
    assert list(b7["roles"]) == list(range(7))
    assert b8["stage"]["runtime"]["num_replicas"] == 8
    assert split["roles"][7] == "vae" and len(split["roles"]) == 8
    engine = split["stage"]["engine_args"]
    assert engine["vae_device"] == engine["dit_group_count"] == 7
    assert single["stage"]["engine_args"] == dict(engine, vae_batch_size=1, vae_max_wait_ms=0)
    for d in spec["deployments"]:
        transport = "cpu" if d is split or d is single else "inline"
        assert all(trial["latent_transport"] == transport for trial in d["trials"])
        cfg = d["stage"]["engine_args"]
        assert cfg["quantization_config"] == "int8"
        assert cfg["dtype"] == "bfloat16" and not cfg["vae_use_slicing"]
    assert spec["args"]["steps"] == 30 and spec["args"]["seed"] == 42


def test_select_experiments():
    assert plan(args("--experiment", "memory"))["online_trials"] == 6
    assert plan(args("--experiment", "ablation"))["online_trials"] == 8
    assert plan(args("--experiment", "micro"))["online_trials"] == 0
    (d,) = plan(args("--experiment", "e2e", "--tp", "2", "--modes", "Disaggregated-3D1V-NoBatch"))["deployments"]
    assert d["roles"][6] == "vae" and len(d["roles"]) == 7
    with pytest.raises(ValueError):
        plan(args("--tp", "2"))
    with pytest.raises(ValueError):
        plan(args("--requests", "16"))


def test_device_guard():
    model = dict(
        event="model",
        visible="3,7",
        local_device=0,
        role="dit",
        worker_id=1,
        vae_dtype=None,
        int8_tensors=1,
        slicing=False,
        tiling=False,
    )
    vae = dict(model, local_device=1, role="vae", worker_id=2, vae_dtype="torch.bfloat16", int8_tensors=0)
    roles = {3: "dit", 7: "vae"}
    assert validate_models([model, vae], roles, "int8", "bfloat16") == {3: 1, 7: 2}
    for bad in [dict(vae, slicing=True), dict(vae, local_device=0), dict(vae, vae_dtype="torch.float32")]:
        with pytest.raises(ValueError):
            validate_models([model, bad], roles, "int8", "bfloat16")
    with pytest.raises(ValueError):
        validate_models([dict(model, int8_tensors=0), vae], roles, "int8", "bfloat16")


def test_latency_and_success_denominator():
    rows = [dict(success=True, latency_s=i) for i in [1, 3]]
    rows.append(dict(success=False, latency_s=10))
    result = metrics(rows, total_duration_s=12)
    assert result["throughput_images_per_minute"] == 10
    assert result["mean_latency_s"] == result["p50_latency_s"] == 2
    assert result["failed_requests"] == 1
    assert metrics(rows[-1:], total_duration_s=10)["mean_latency_s"] is None


def test_smi_parsing_and_joint_peak():
    text = """
    | Chip Device | Bus-Id | AICore(%) Memory-Usage(MB) HBM-Usage(MB) |
    | 3 910 B4 | OK | 1 32 0 / 0 |
    | 0 3 | 0000:01:00.0 | 10 5/10 9 / 100 |
    | 7 910B | OK | 1 32 0 / 0 |
    | 0 | 0000:02:00.0 | 10 5/10 1 / 100 |
    """
    assert parse_smi(text) == {3: (9, 100), 7: (1, 100)}
    with pytest.raises(ValueError):
        parse_smi(text.replace("HBM-Usage", "Memory-Usage"))
    rows = [
        dict(phase=phase, timestamp=t, device_id=device, memory_used_mib=used)
        for phase in ("idle", "benchmark")
        for t, values in enumerate([(9, 1), (2, 9)])
        for device, used in zip([3, 7], values, strict=True)
    ]
    s = summarize_memory(rows, {3: "dit", 7: "vae"})
    system = next(r for r in s if r["device_id"] == "system" and r["phase"] == "benchmark")
    assert system["peak_memory_used_mib"] == 11 and system["mean_memory_used_mib"] == 10.5
    with pytest.raises(ValueError):
        summarize_memory(rows[:4], {3: "dit", 7: "vae"})


def test_sampling_boundaries(tmp_path):
    monitor = Monitor(tmp_path / "memory.log", {0: "dit"}, 1)
    monitor.rows = [dict(phase="benchmark", timestamp=i, sample_end=i + 2) for i in range(5)]
    assert monitor.in_window(dict(measurement_start=1, measurement_end=4)) == monitor.rows[1:3]


def batch(i, ids):
    return dict(
        event="batch",
        worker_id=17,
        vae_batch_id=i,
        request_ids=ids,
        batch_size=len(ids),
        decode_duration_ms=i,
        batch_formation_wait_ms=1,
        queue_wait_time_ms=[i] * len(ids),
    )


def test_batches_and_request_weighting():
    requests = [dict(request_id=rid) for rid in "abc"]
    records = [dict(**r, event="assignment", worker_id=i) for i, r in enumerate(requests)]
    records.extend([batch(0, ["warm"]), batch(1, ["a", "b"]), batch(1, ["a", "b"]), batch(2, ["c"])])
    _, selected = measured_traces(records, requests, True, 4)
    m = metrics([dict(success=True, latency_s=1)] * 3, 3)
    result = batch_summary(selected, m)
    assert result["total_vae_batches"] == 2
    assert result["average_actual_batch_size"] == result["mean_vae_decode_time_ms"] == 1.5
    assert result["multi_request_batch_ratio"] == 0.5
    assert result["batched_request_ratio"] == pytest.approx(2 / 3)
    assert result["mean_vae_queue_wait_ms"] == pytest.approx(4 / 3)
    for bad in (records[:-1], records + [batch(3, ["warm", "a"])], records + [batch(2, ["a"])]):
        with pytest.raises(ValueError):
            measured_traces(bad, requests, True, 4)


def test_multiple_images_do_not_count_as_cross_request_batch():
    r = dict(request_id="r", n=2, success=True, latency_s=1)
    records = [dict(event="assignment", request_id="r", worker_id=1), dict(batch(1, ["r"]), batch_size=2)]
    _, selected = measured_traces(records, [r], True, 1)
    result = batch_summary(selected, metrics([r], total_duration_s=1))
    assert result["total_decoded_images"] == result["throughput_images_per_second"] == 2
    assert result["multi_request_batch_ratio"] == result["batched_request_ratio"] == 0


def test_micro_summary_and_oom():
    raw = [
        dict(batch_size=2, execution_mode=mode, total_decode_time_ms=value, status="ok", peak_memory_mib=1)
        for mode, value in [("serial", 3), ("serial", 5), ("batched", 2)]
    ]
    one, two = micro.summarize(raw)
    assert one["speedup"] == two["speedup"] == 2
    assert one["serial_throughput"] == 500 and two["batched_throughput"] == 1000
    raw[-1].update(status="oom", total_decode_time_ms=None, peak_memory_mib=None)
    assert micro.summarize(raw)[1]["speedup"] is None


def test_decode_calls_and_order():
    torch = pytest.importorskip("torch")
    calls = []

    def decode(x):
        calls.append(len(x))
        return x

    x = torch.arange(24).reshape(2, 3, 2, 2).float()
    a = SimpleNamespace(height=2, width=2, atol=0, rtol=0)
    worker = SimpleNamespace(decode_prepared=decode)
    micro.decode(worker, x.split(1))
    micro.decode(worker, (x,))
    assert calls == [1, 1, 2]
    assert micro.verify(torch, worker, x, a) == [0, 0]
    decoder = torch.nn.Identity()
    worker.vae = SimpleNamespace(decoder=decoder)
    worker.decode_prepared = decoder
    assert micro.verify_decoder(torch, worker, x, a)["decoder_batch_sizes"] == [1, 1, 2]
    worker.decode_prepared = lambda x: torch.cat([decoder(t) for t in x.split(1)])
    with pytest.raises(ValueError, match="decoder batch dimensions"):
        micro.verify_decoder(torch, worker, x, a)
    worker.decode_prepared = lambda x: x.flip(0)
    with pytest.raises(AssertionError):
        micro.verify(torch, worker, x, a)
    with pytest.raises(ValueError):
        micro.verify(torch, worker, x * float("nan"), a)


def test_resume_and_repeats(tmp_path):
    base = tmp_path / "run_01"
    identity = {"seed": 42}
    assert next_attempt(base, identity) == base
    base.mkdir()
    save(base / "identity.json", identity)
    save(base / "status.json", {"status": "failed"})
    assert next_attempt(base, identity).name.endswith("attempt02")
    save(base / "status.json", {"status": "ok"})
    assert next_attempt(base, identity) is None
    with pytest.raises(ValueError):
        next_attempt(base, {"seed": 7})
    rows = [dict(repeat_id=i, mode=1, status=s, rate=r) for i, s, r in [(1, "failed", 0), (1, "ok", 1), (2, "ok", 3)]]
    (result,) = aggregate(rows, ["mode"], ["rate"])
    assert result["rate_mean"] == 2 and result["rate_std"] == pytest.approx(2**0.5)
    assert result["unsuccessful_attempts"] == 1


def test_rotating_dispatch():
    # Load the dependency-free router without importing the optional vLLM runtime.
    path = Path(__file__).parents[2] / "vllm_omni/diffusion/sched/dit_groups.py"
    spec = importlib.util.spec_from_file_location("groups", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    router = module.DiTGroupRouter(3, 1)

    @dataclass
    class Cached:
        sched_req_ids: list

    @dataclass
    class Decision:
        scheduled_new_reqs: list
        scheduled_cached_reqs: Cached
        finished_req_ids: set
        num_running_reqs: int

        @property
        def scheduled_req_ids(self):
            return [r.sched_req_id for r in self.scheduled_new_reqs] + self.scheduled_cached_reqs.sched_req_ids

    for i in range(6):
        request = SimpleNamespace(sched_req_id=str(i))
        output = Decision([request], Cached([]), set(), 1)
        assert router.select(output, i % 3).scheduled_new_reqs == [request]
        router.release(str(i))


def test_one_trial_and_summary(tmp_path, monkeypatch):
    a = args(
        "--experiment",
        "ablation",
        "--modes",
        "1d1v",
        "--no-memory",
        "--concurrency",
        "2",
        "--requests",
        "2",
        "--warmup",
        "1",
        "--repeats",
        "1",
    )
    (deployment,) = plan(a)["deployments"]
    (context,) = deployment["trials"]
    server = tmp_path / "server"
    server.mkdir()
    (server / "server.log").touch()
    records = [
        dict(event="model", visible="0,1", local_device=0, worker_id=1, role="dit", int8_tensors=1),
        dict(
            event="model",
            visible="0,1",
            local_device=1,
            worker_id=17,
            role="vae",
            vae_dtype="torch.bfloat16",
            slicing=False,
            tiling=False,
        ),
    ]
    prompts = []

    def serve(request):
        rid = str(len(prompts))
        prompts.append(json.loads(request.content))
        records.extend([dict(event="assignment", worker_id=1, request_id=rid), batch(int(rid), [rid])])
        write_rows(server / "worker-1.jsonl", records)
        return httpx.Response(200, headers={"X-Dit-Vae-Request-Id": rid}, json={"data": [{"b64_json": "aW1hZ2U="}]})

    client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(serve), **kw))
    run = tmp_path / "1d1v" / "c2" / "run_01"
    run_trial(a, deployment, context, run, {}, server, "http://local")
    summarize(tmp_path)
    assert load(run / "status.json")["status"] == "ok"
    assert len(prompts) == 3 and prompts[0] == prompts[1]
    assert [r["request_id"] for r in jsonl(run / "requests.jsonl")] == ["1", "2"]
    assert {r["dit_device_id"] for r in jsonl(run / "requests.jsonl")} == {0}
    assert load(run / "metrics.json")["successful_requests"] == 2
    with (tmp_path / "summary" / "ablation_summary.csv").open(encoding="utf-8-sig") as file:
        (summary,) = csv.DictReader(file)
    assert summary["total_decoded_images"] == "2" and summary["average_actual_batch_size"] == "1.0"
