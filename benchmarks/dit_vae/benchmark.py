# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run the repository's diffusion serving benchmark with matched T2I settings."""

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

DRIVER = Path(__file__).resolve().parents[1] / "diffusion" / "diffusion_benchmark_serving.py"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.environ.get("MODEL"), help="Same name/path used by the server")
    parser.add_argument("--base-url", default="http://127.0.0.1:" + os.getenv("PORT", "8000"))
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--requests", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, help="New directory for one run")
    args = parser.parse_args()
    if not args.model:
        parser.error("set MODEL or pass --model")
    if min(args.requests, args.concurrency, args.steps, args.width, args.height) < 1 or args.warmup < 0:
        parser.error("counts and dimensions must be positive, warmup may be zero")
    if args.width % 16 or args.height % 16:
        parser.error("width and height must be multiples of 16")

    out = args.output_dir or Path("results") / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    if out.exists():
        parser.error(f"{out} already exists, choose a new run directory")
    out.mkdir(parents=True)
    metrics = out / "metrics.json"
    command = [
        sys.executable,
        str(DRIVER),
        "--backend",
        "openai",
        "--task",
        "t2i",
        "--dataset",
        "random",
        "--base-url",
        args.base_url.rstrip("/"),
        "--model",
        args.model,
        "--max-concurrency",
        str(args.concurrency),
        "--num-prompts",
        str(args.requests),
        "--warmup-requests",
        str(args.warmup),
        "--warmup-concurrency",
        str(args.concurrency),
        "--warmup-num-inference-steps",
        str(args.steps),
        "--num-inference-steps",
        str(args.steps),
        "--width",
        str(args.width),
        "--height",
        str(args.height),
        "--seed",
        str(args.seed),
        "--output-file",
        str(metrics),
        "--request-log",
        str(out / "requests.jsonl"),
    ]
    (out / "command.json").write_text(json.dumps(command, indent=2) + "\n", encoding="utf-8")
    print(f"Saving run to {out}", flush=True)
    subprocess.run(command, check=True)
    result = json.loads(metrics.read_text(encoding="utf-8"))
    if result["failed_requests"] or result["completed_requests"] != args.requests:
        sys.exit(f"Incomplete run. Check {out / 'requests.jsonl'} before using these metrics.")


if __name__ == "__main__":
    main()
