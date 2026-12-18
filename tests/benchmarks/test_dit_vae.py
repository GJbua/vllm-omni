# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import yaml

SCRIPTS = Path(__file__).resolve().parents[2] / "benchmarks" / "dit_vae"
pytestmark = [pytest.mark.cpu, pytest.mark.benchmark]


def render(*args, devices="0,1,2,3,4,5,6,7"):
    return subprocess.run(
        [sys.executable, str(SCRIPTS / "config.py"), *args],
        env={**os.environ, "ASCEND_RT_VISIBLE_DEVICES": devices},
        capture_output=True,
        text=True,
        timeout=30,
    )


@pytest.mark.parametrize("groups", range(1, 8))
def test_shared_vae(groups):
    result = render(f"{groups}d1v", "--vae-batch-size", "2", "--vae-max-wait-ms", "1.5")
    assert result.returncode == 0, result.stderr
    (stage,) = yaml.safe_load(result.stdout)["stage_args"]
    assert stage["runtime"]["devices"] == ",".join(map(str, range(groups + 1)))
    assert stage["runtime"]["num_replicas"] == 1
    engine = stage["engine_args"]
    assert engine["step_execution"] and engine["enable_vae_disaggregation"]
    assert engine["dit_group_count"] == engine["vae_device"] == groups
    assert engine["quantization_config"] == "int8"
    assert engine["vae_batch_size"] == 2 and engine["vae_max_wait_ms"] == 1.5


def test_coupled_replicas():
    result = render("baseline-8")
    assert result.returncode == 0, result.stderr
    (stage,) = yaml.safe_load(result.stdout)["stage_args"]
    assert stage["runtime"]["num_replicas"] == 8
    engine = stage["engine_args"]
    assert not engine["enable_vae_disaggregation"]
    assert engine["dit_group_count"] == 1 and "vae_device" not in engine
    assert engine["step_execution"] and engine["quantization_config"] == "int8"


def test_tp_with_noncontiguous_mask():
    result = render("2d1v", "--tp", "2", "--quantization", "none", devices="0,2,4,5,7")
    assert result.returncode == 0, result.stderr
    (stage,) = yaml.safe_load(result.stdout)["stage_args"]
    assert stage["runtime"]["devices"] == "0,1,2,3,4"
    assert stage["engine_args"]["vae_device"] == 4
    assert stage["engine_args"]["parallel_config"]["tensor_parallel_size"] == 2
    assert "quantization_config" not in stage["engine_args"]


@pytest.mark.parametrize("args", [("0d1v",), ("2d1v", "--tp", "2"), ("1d1v", "--vae-max-wait-ms", "nan")])
def test_bad_layout(args):
    assert render(*args, devices="0,1,2").returncode == 2


@pytest.mark.parametrize("fail_last", [False, True])
def test_benchmark(tmp_path, fail_last):
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append((self.path, body))
            if fail_last and body["prompt"].startswith("Random prompt 2 "):
                self.send_error(503)
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"data":[{"b64_json":"aW1hZ2U="}]}')

    out = tmp_path / "run"
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            result = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS / "benchmark.py"),
                    "--model",
                    "test-model",
                    "--base-url",
                    f"http://127.0.0.1:{server.server_port}",
                    "--requests",
                    "3",
                    "--warmup",
                    "1",
                    "--concurrency",
                    "2",
                    "--steps",
                    "5",
                    "--output-dir",
                    str(out),
                ],
                capture_output=True,
                text=True,
                timeout=60,
            )
        finally:
            server.shutdown()
            thread.join()

    assert result.returncode == int(fail_last), result.stderr
    assert len(calls) == 4
    for path, body in calls:
        assert path == "/v1/images/generations"
        assert body["model"] == "test-model" and body["num_inference_steps"] == 5
    rows = [json.loads(line) for line in (out / "requests.jsonl").read_text().splitlines()]
    assert len(rows) == 3 and all(row["latency_s"] >= 0 for row in rows)
    assert rows[-1]["success"] is not fail_last
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["completed_requests"] == 3 - int(fail_last)
    assert metrics["failed_requests"] == int(fail_last)
