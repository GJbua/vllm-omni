# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run one fixed-concurrency, closed-loop /v1/images/generations trial."""

import argparse
import asyncio
import math
import os
import statistics
import sys
import time
import uuid
from pathlib import Path

import httpx

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "benchmarks.dit_vae"

from .common import percentile, save, timestamp, write_rows


def workload(parser):
    parser.add_argument("--model", default=os.environ.get("MODEL"))
    parser.add_argument("--requests", type=int, default=56)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--images-per-request", type=int, choices=range(1, 11), default=1)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=float, default=1800, help="HTTP timeout in seconds")
    parser.add_argument("--output-dir", type=Path)


def validate(args):
    if not args.model:
        raise ValueError("set MODEL or pass --model")
    if min(args.requests, args.steps, args.width, args.height) < 1 or args.warmup < 0:
        raise ValueError("counts and dimensions must be positive, warmup may be zero")
    if args.width % 16 or args.height % 16:
        raise ValueError("width and height must be multiples of 16")
    if not math.isfinite(args.timeout) or args.timeout <= 0 or not 0 <= args.seed < 2**32:
        raise ValueError("invalid timeout or seed")


def payload(args, index):
    return dict(
        model=args.model,
        prompt=f"Random prompt {index} for benchmarking diffusion models",
        n=args.images_per_request,
        size=f"{args.width}x{args.height}",
        num_inference_steps=args.steps,
        seed=args.seed,
        response_format="b64_json",
    )


async def phase(client, args, count, concurrency, monitor=None):
    pending = iter(range(count))
    rows = []

    async def stream():
        for i in pending:
            body = payload(args, i)
            rid = uuid.uuid4().hex
            start_time = timestamp()
            start = time.perf_counter()
            error = ""
            try:
                response = await client.post("/v1/images/generations", json=body)
                rid = response.headers.get("X-Dit-Vae-Request-Id", rid)
                if response.status_code != 200:
                    raise ValueError(f"HTTP {response.status_code} {response.text[:512]}")
                data = response.json()["data"]
                if len(data) != body["n"] or any(not item.get("b64_json") for item in data):
                    raise ValueError(f"expected {body['n']} base64 images")
                del response, data
            except Exception as exc:
                error = f"{type(exc).__name__} {exc}"
            end = time.perf_counter()
            rows.append(
                dict(
                    request_id=rid,
                    request_index=i,
                    request_start_time=start_time,
                    request_end_time=timestamp(),
                    latency_s=end - start,
                    success=not error,
                    error_message=error,
                    **body,
                )
            )

    start_time = timestamp()
    start = time.perf_counter()
    if monitor:
        monitor.start()
    await asyncio.gather(*(stream() for _ in range(min(count, concurrency))))
    duration = time.perf_counter() - start
    end_time = timestamp()
    return sorted(rows, key=lambda x: x["request_index"]), dict(
        measurement_start=start_time, measurement_end=end_time, total_duration_s=duration
    )


def metrics(rows, total_duration_s, **context):
    good = [r["latency_s"] for r in rows if r["success"]]
    images = sum(r.get("n", 1) for r in rows if r["success"])
    rate = images / total_duration_s
    return dict(
        **context,
        total_requests=len(rows),
        successful_requests=len(good),
        successful_images=images,
        completed_requests=len(good),
        failed_requests=len(rows) - len(good),
        total_duration_s=total_duration_s,
        throughput_images_per_second=rate,
        throughput_images_per_minute=60 * rate,
        mean_latency_s=statistics.fmean(good) if good else None,
        p50_latency_s=percentile(good, 0.5),
        p95_latency_s=percentile(good, 0.95),
        p99_latency_s=percentile(good, 0.99),
        max_latency_s=max(good, default=None),
    )


async def trial(args, out, base_url, concurrency, context, monitor=None):
    if not 1 <= concurrency <= args.requests:
        raise ValueError("require 1 <= concurrency <= requests")
    capacity = max(concurrency, args.warmup)
    limits = httpx.Limits(max_connections=capacity, max_keepalive_connections=capacity)
    async with httpx.AsyncClient(
        base_url=base_url.rstrip("/"), timeout=args.timeout, limits=limits, trust_env=False
    ) as client:
        warm, _ = await phase(client, args, args.warmup, capacity)
        write_rows(out / "warmup.jsonl", warm)
        if any(not r["success"] for r in warm):
            raise RuntimeError("warmup failed, see warmup.jsonl")
        if monitor:
            monitor.idle()
        try:
            rows, window = await phase(client, args, args.requests, concurrency, monitor)
        finally:
            if monitor:
                monitor.stop()
    write_rows(out / "requests.jsonl", rows)
    result = metrics(rows, **{**context, "concurrency": concurrency}, **window)
    save(out / "metrics.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    workload(parser)
    parser.add_argument("--base-url", default="http://127.0.0.1:" + os.getenv("PORT", "8000"))
    parser.add_argument("--concurrency", type=int, default=8)
    args = parser.parse_args()
    try:
        validate(args)
        if not 1 <= args.concurrency <= args.requests:
            raise ValueError("require 1 <= concurrency <= requests")
    except ValueError as exc:
        parser.error(str(exc))
    out = args.output_dir or Path("results") / timestamp().replace(":", "")
    out.mkdir(parents=True)
    save(out / "command.json", [sys.executable, *sys.argv])
    save(out / "config.json", vars(args))
    print(f"Saving run to {out}", flush=True)
    result = asyncio.run(trial(args, out, args.base_url, args.concurrency, {}))
    if result["failed_requests"]:
        sys.exit(f"Incomplete run. Check {out / 'requests.jsonl'} before using these metrics.")


if __name__ == "__main__":
    main()
