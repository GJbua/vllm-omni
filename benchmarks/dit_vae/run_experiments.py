# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-host Ascend experiments. Dry runs require only httpx and PyYAML."""

import argparse
import asyncio
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import shutil
import signal
import socket
import subprocess
import sys
import time
import traceback
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import httpx

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "benchmarks.dit_vae"

from .benchmark import trial, validate, workload
from .benchmark_vae_batch import micro_options, validate_micro
from .common import jsonl, load, save, timestamp, write_rows
from .config import build_config, deployment_arguments, normalize_layout
from .memory import Monitor, summarize_memory
from .summarize_results import summarize
from .traces import events, measured_traces, validate_models

HERE = Path(__file__).resolve().parent
MODES = ["baseline-7", "baseline-8", "7d1v", "7d1v-nobatch"]


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    workload(parser)
    deployment_arguments(parser)
    micro_options(parser)
    parser.add_argument("--experiment", choices=["all", "e2e", "memory", "ablation", "micro"], default="all")
    parser.add_argument("--modes", type=normalize_layout, nargs="+")
    parser.add_argument("--concurrency", type=int, nargs="+")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--devices", default=os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7"))
    parser.add_argument("--sample-interval", type=float, default=1)
    parser.add_argument("--no-memory", action="store_true")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)))
    parser.add_argument("--ready-timeout", type=int, default=2400)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    a = parser.parse_args(argv)
    if a.dry_run and not a.model:
        a.model = "<MODEL>"
    try:
        validate(a)
        validate_micro(a)
        if a.repeats < 1 or a.ready_timeout < 1 or not 1 <= a.port <= 65535:
            raise ValueError("invalid repeats, ready timeout or port")
        if not math.isfinite(a.sample_interval) or a.sample_interval <= 0:
            raise ValueError("invalid sampling interval")
        if a.experiment == "memory" and a.no_memory:
            raise ValueError("memory experiment requires monitoring")
        if a.resume and not a.output_dir:
            raise ValueError("--resume needs --output-dir")
        if a.experiment == "micro" and (a.modes or a.concurrency):
            raise ValueError("--modes and --concurrency select online trials only")
        if a.modes and len(a.modes) != len(set(a.modes)):
            raise ValueError("duplicate layouts")
        ids = [int(x) for x in a.devices.split(",")]
        if min(ids) < 0 or len(set(ids)) != len(ids) or a.device >= len(ids):
            raise ValueError("invalid visible devices or microbenchmark device index")
        a.devices = ",".join(map(str, ids))
        a.output_dir = (a.output_dir or HERE / "results" / timestamp().replace(":", "")).resolve()
    except ValueError as exc:
        parser.error(str(exc))
    return a


def plan(a):
    modes = {"all": MODES, "e2e": MODES[:3], "memory": MODES[:3], "ablation": MODES[2:], "micro": []}
    deployments = []
    for mode in a.modes or modes[a.experiment]:
        ablation = mode.endswith("-nobatch") or a.experiment == "ablation"
        levels = a.concurrency or ([16] if a.experiment == "memory" else [16, 32] if ablation else [4, 8, 16, 32])
        if len(set(levels)) != len(levels) or not 1 <= min(levels) <= max(levels) <= a.requests:
            raise ValueError("use distinct concurrency levels between 1 and --requests")
        stage = build_config(
            mode, a.tp, a.quantization, a.vae_batch_size, a.vae_max_wait_ms, a.devices, a.dtype, a.max_num_seqs
        )["stage_args"][0]
        engine = stage["engine_args"]
        split = engine["enable_vae_disaggregation"]
        n = engine["dit_group_count"] if split else stage["runtime"]["num_replicas"]
        ids = [int(x) for x in a.devices.split(",")][: n * a.tp + int(split)]
        roles = dict.fromkeys(ids, "dit" if split else "coupled")
        if split:
            roles[ids[-1]] = "vae"
        command = [
            "bash",
            str(HERE / "start_server.sh"),
            mode,
            "--tp",
            str(a.tp),
            "--dtype",
            a.dtype,
            "--max-num-seqs",
            str(a.max_num_seqs),
            "--quantization",
            a.quantization,
            "--vae-batch-size",
            str(engine.get("vae_batch_size", a.vae_batch_size)),
            "--vae-max-wait-ms",
            str(engine.get("vae_max_wait_ms", a.vae_max_wait_ms)),
        ]
        trials = []
        for c in levels:
            for i in range(1, a.repeats + 1):
                ctx = dict(
                    deployment_mode=mode,
                    concurrency=c,
                    repeat_id=i,
                    num_dit_workers=n,
                    num_vae_workers=int(split),
                    latent_transport="cpu" if split else "inline",
                    num_devices=len(ids),
                    images_per_request=a.images_per_request,
                    tp=a.tp,
                    quantization=a.quantization,
                    dtype=a.dtype,
                    vae_batch_limit=engine.get("vae_batch_size"),
                    vae_max_wait_ms=engine.get("vae_max_wait_ms"),
                    steps=a.steps,
                    width=a.width,
                    height=a.height,
                    seed=a.seed,
                )
                trials.append(ctx)
        deployments.append(dict(mode=mode, command=command, stage=stage, roles=roles, trials=trials))
    micro = None
    if a.experiment in ("all", "micro"):
        micro = [
            sys.executable,
            str(HERE / "benchmark_vae_batch.py"),
            "--model",
            a.model,
            "--dtype",
            a.dtype,
            "--device",
            str(a.device),
            "--seed",
            str(a.seed),
            "--width",
            str(a.width),
            "--height",
            str(a.height),
            "--batch-sizes",
            *map(str, a.batch_sizes),
            "--micro-warmup",
            str(a.micro_warmup),
            "--iterations",
            str(a.iterations),
            "--atol",
            str(a.atol),
            "--rtol",
            str(a.rtol),
            "--output-dir",
            str(a.output_dir / "vae-microbenchmark"),
        ]
    count = sum(len(d["trials"]) for d in deployments)
    return dict(
        deployments=deployments,
        micro=micro,
        online_trials=count,
        online_requests=count * (a.warmup + a.requests),
        args=vars(a),
    )


def capture(*cmd):
    try:
        return subprocess.run(
            cmd, capture_output=True, timeout=30, text=True, errors="replace", cwd=HERE.parents[1]
        ).stdout.strip()
    except (OSError, subprocess.TimeoutExpired) as exc:
        return str(exc)


def metadata(a, spec, directory):
    directory.mkdir(parents=True)
    versions = {}
    for package in ("torch", "torch-npu", "vllm", "vllm-ascend", "vllm-omni", "diffusers", "transformers", "httpx"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    # A Git SHA alone cannot identify uncommitted changes on an experiment host.
    code = [
        *HERE.glob("*.py"),
        HERE / "start_server.sh",
        *(
            HERE.parents[1] / "vllm_omni" / name
            for name in (
                "diffusion/worker/vae_worker.py",
                "diffusion/worker/diffusion_worker.py",
                "diffusion/worker/dit_vae_metrics.py",
                "diffusion/worker/vae_ipc.py",
                "diffusion/worker/diffusion_model_runner.py",
                "diffusion/sched/dit_groups.py",
                "diffusion/models/qwen_image/pipeline_qwen_image.py",
                "entrypoints/openai/api_server.py",
                "diffusion/diffusion_engine.py",
                "diffusion/executor/multiproc_executor.py",
            )
        ),
    ]
    runtime = dict(
        code_sha256={str(p.relative_to(HERE.parents[1])): hashlib.sha256(p.read_bytes()).hexdigest() for p in code},
        timestamp=timestamp(),
        python=sys.version,
        host=platform.node(),
        versions=versions,
        git_commit=capture("git", "rev-parse", "HEAD"),
        git_status=capture("git", "status", "--short"),
        visible=a.devices,
        start_method="spawn",
        env={
            k: os.getenv(k)
            for k in (
                "ASCEND_HOME_PATH",
                "HCCL_EXEC_TIMEOUT",
                "STAGE_INIT_TIMEOUT",
                "INIT_TIMEOUT",
                "PYTORCH_NPU_ALLOC_CONF",
                "ASCEND_LAUNCH_BLOCKING",
            )
        },
    )
    save(directory / "plan.json", spec)
    save(directory / "environment.json", runtime)
    (directory / "npu-smi.log").write_text(capture("npu-smi", "info"), encoding="utf-8")
    return runtime


def stop_server(proc):
    # The launcher execs vllm. Give its shutdown handler a chance to drain IPC
    # before signalling only the process group we created.
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=90)
        except subprocess.TimeoutExpired:
            pass
    for sig, timeout in ((signal.SIGTERM, 15), (signal.SIGKILL, 10)):
        try:
            os.killpg(proc.pid, sig)
            until = time.monotonic() + timeout
            while time.monotonic() < until:
                proc.poll()
                os.killpg(proc.pid, 0)
                time.sleep(0.25)
        except ProcessLookupError:
            proc.wait()
            return
    raise RuntimeError(f"server process group {proc.pid} still exists, stopping the experiment")


@contextmanager
def serve(a, deployment, directory, env):
    directory.mkdir()
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", a.port))
    endpoint = f"http://127.0.0.1:{a.port}"
    env = dict(env, MODEL=a.model, HOST="127.0.0.1", PORT=str(a.port), DIT_VAE_METRICS_DIR=str(directory))
    with (directory / "server.log").open("wb") as file:
        proc = subprocess.Popen(
            deployment["command"], env=env, stdout=file, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            until = time.monotonic() + a.ready_timeout
            with httpx.Client(timeout=5, trust_env=False) as client:
                while True:
                    if proc.poll() is not None:
                        raise RuntimeError(f"server exited with {proc.returncode}, see {directory / 'server.log'}")
                    if time.monotonic() > until:
                        raise TimeoutError(f"server readiness timeout, see {directory / 'server.log'}")
                    try:
                        if client.get(endpoint + "/health").status_code == 200:
                            break
                    except httpx.HTTPError:
                        pass
                    time.sleep(2)
            models = validate_models(events(directory), deployment["roles"], a.quantization, a.dtype)
            save(directory / "workers.json", models)
            yield endpoint
        finally:
            stop_server(proc)
            (directory / "after-stop.log").write_text(capture("npu-smi", "info"), encoding="utf-8")


def next_attempt(base, identity):
    for i in range(1, 10000):
        path = base if i == 1 else base.with_name(f"{base.name}_attempt{i:02}")
        if not path.exists():
            return path
        if not (path / "identity.json").exists() or load(path / "identity.json") != identity:
            raise ValueError(f"{path} has different parameters or revision, use a new --output-dir")
        if (path / "status.json").exists() and load(path / "status.json")["status"] == "ok":
            return None
    raise RuntimeError("too many attempts")


def run_trial(a, d, ctx, path, identity, directory, url):
    print(f"Running {path}", flush=True)
    path.mkdir(parents=True)
    save(path / "identity.json", identity)
    save(
        path / "config.json",
        dict(
            args=vars(a),
            context=ctx,
            stage=d["stage"],
            roles=d["roles"],
            ablation_concurrency=a.concurrency or [16, 32],
            server_dir=str(directory),
            command=d["command"],
        ),
    )
    log = directory / "server.log"
    offset = log.stat().st_size
    status = {"status": "interrupted"}
    try:
        monitor = None if a.no_memory else Monitor(path / "memory.log", d["roles"], a.sample_interval)
        result = asyncio.run(trial(a, path, url, ctx["concurrency"], ctx, monitor))
        errors = []
        if monitor:
            samples = monitor.in_window(result)
            write_rows(path / "memory.jsonl", samples)
            errors.extend(monitor.errors)
            try:
                write_rows(path / "memory_summary.jsonl", summarize_memory(samples, d["roles"]))
            except ValueError as exc:
                errors.append(str(exc))
        if result["failed_requests"]:
            errors.append(f"{result['failed_requests']} failed requests")
        else:
            engine = d["stage"]["engine_args"]
            requests = jsonl(path / "requests.jsonl")
            records = events(directory)
            assignments, batches = measured_traces(
                records, requests, ctx["num_vae_workers"], engine.get("vae_batch_size", 1)
            )
            device_map = validate_models(records, d["roles"], a.quantization, a.dtype)
            workers = {pid: device for device, pid in device_map.items()}
            for r in requests:
                r["dit_worker_id"] = assignments[r["request_id"]]
                r["dit_device_id"] = workers[r["dit_worker_id"]]
                if d["roles"][r["dit_device_id"]] == "vae":
                    raise ValueError("VAE PID incorrectly admitted a DiT request")
            write_rows(path / "requests.jsonl", requests)
            counts = Counter(assignments.values())
            save(path / "worker_counts.json", counts)
            if len(counts) != ctx["num_dit_workers"] and len(requests) >= ctx["num_dit_workers"]:
                errors.append(f"not all DiT groups active {counts}")
            if not ctx["num_vae_workers"] and (max(counts.values()) - min(counts.values()) > 1):
                errors.append(f"unexpected replica imbalance {counts}")
            if batches:
                if any(d["roles"][workers[b["worker_id"]]] != "vae" for b in batches):
                    raise ValueError("decode from an unexpected worker")
                write_rows(path / "vae_batches.jsonl", batches)
        if errors:
            raise RuntimeError(", ".join(errors))
        status = {"status": "ok"}
    except Exception as exc:
        status = {"status": "failed", "error": str(exc)}
        (path / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        with log.open("rb") as source, (path / "server.log").open("wb") as dest:
            source.seek(offset)
            shutil.copyfileobj(source, dest)
        save(path / "status.json", status)


def execute(a, spec, session):
    runtime = metadata(a, spec, session)
    env = dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=a.devices, VLLM_WORKER_MULTIPROC_METHOD="spawn")
    env.pop("DIT_VAE_METRICS_DIR", None)
    env["PYTHONPATH"] = str(HERE.parents[1]) + os.pathsep + env.get("PYTHONPATH", "")
    common = dict(
        commit=runtime["git_commit"],
        code_sha256=runtime["code_sha256"],
        versions=runtime["versions"],
        model=a.model,
        devices=a.devices,
        width=a.width,
        height=a.height,
        seed=a.seed,
        dtype=a.dtype,
    )
    signature = dict(
        common,
        tp=a.tp,
        quantization=a.quantization,
        max_num_seqs=a.max_num_seqs,
        steps=a.steps,
        images_per_request=a.images_per_request,
        requests=a.requests,
        warmup=a.warmup,
        vae_batch_size=a.vae_batch_size,
        vae_max_wait_ms=a.vae_max_wait_ms,
        sample_interval=None if a.no_memory else a.sample_interval,
    )
    if spec["deployments"]:
        manifest = a.output_dir / "online_settings.json"
        if manifest.exists() and load(manifest) != signature:
            raise ValueError("online settings or code changed, use a new --output-dir")
        save(manifest, signature)
    for d in spec["deployments"]:
        work = []
        for ctx in d["trials"]:
            identity = dict(
                common,
                stage=d["stage"],
                context=ctx,
                requests=a.requests,
                warmup=a.warmup,
                steps=a.steps,
                sample_interval=None if a.no_memory else a.sample_interval,
            )
            base = a.output_dir / d["mode"] / f"c{ctx['concurrency']}" / f"run_{ctx['repeat_id']:02}"
            path = next_attempt(base, identity)
            if path:
                work.append((ctx, path, identity))
        if work:
            directory = session / d["mode"]
            with serve(a, d, directory, env) as url:
                for ctx, path, identity in work:
                    run_trial(a, d, ctx, path, identity, directory, url)
    if spec["micro"]:
        command = spec["micro"].copy()
        identity = dict(common, command=command[:-1])
        path = next_attempt(Path(command[-1]), identity)
        if path:
            command[-1] = str(path)
            log = session / "micro.log"
            status = "failed"
            try:
                with log.open("wb") as file:
                    subprocess.run(command, env=env, stdout=file, stderr=subprocess.STDOUT, check=True)
                status = "ok"
            finally:
                if path.exists():
                    save(path / "identity.json", identity)
                    save(path / "status.json", {"status": status})


def main(argv=None):
    a = arguments(argv)
    spec = plan(a)
    if a.dry_run:
        print(json.dumps(spec, indent=2, default=str))
        return
    if sys.platform != "linux":
        raise SystemExit("real runs require a Linux Ascend host")
    import fcntl

    root = a.output_dir
    root.mkdir(exist_ok=a.resume, parents=True)
    session = root / "metadata" / timestamp().replace(":", "")

    def interrupted(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupted)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            execute(a, spec, session)
        except BaseException:
            if session.exists():
                (session / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
            raise
        finally:
            summarize(root)


if __name__ == "__main__":
    main()
