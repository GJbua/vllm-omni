# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Rebuild tables using saved JSON only. No imports from the inference framework."""

import argparse
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "benchmarks.dit_vae"

from .common import jsonl, load, table
from .traces import batch_summary


def aggregate(rows, dimensions, fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in dimensions)].append(row)
    result = []
    for key, group in groups.items():
        valid = [r for r in group if r["status"] == "ok"]
        if len({r["repeat_id"] for r in valid}) != len(valid):
            raise ValueError(f"duplicate successful repeats for {key}")
        out = dict(zip(dimensions, key, strict=True))
        out.update(successful_repeats=len(valid), unsuccessful_attempts=len(group) - len(valid))
        for field in fields:
            values = [r[field] for r in valid if r.get(field) is not None]
            out[field + "_mean"] = statistics.fmean(values) if values else None
            out[field + "_std"] = statistics.stdev(values) if len(values) > 1 else None
        result.append(out)
    return result


def summarize(root):
    out = root / "summary"
    out.mkdir(exist_ok=True)
    tables = defaultdict(list)
    for config in sorted(root.glob("*/c*/run_*/config.json")):
        path = config.parent
        cfg = load(config)
        state = load(path / "status.json") if (path / "status.json").exists() else {"status": "interrupted"}
        keys = {**cfg["context"], **state, "attempt": str(path.relative_to(root))}
        metrics = load(path / "metrics.json") if (path / "metrics.json").exists() else {}
        tables["e2e_summary"].append({**keys, **metrics})
        for name, filename in (
            ("e2e_requests", "requests"),
            ("memory_raw", "memory"),
            ("memory_summary", "memory_summary"),
            ("vae_batches_raw", "vae_batches"),
        ):
            file = path / (filename + ".jsonl")
            if file.exists():
                tables[name].extend({**keys, **row} for row in jsonl(file))
        if not keys["num_vae_workers"]:
            continue
        row = dict(keys)
        if (path / "vae_batches.jsonl").exists() and metrics and not metrics["failed_requests"]:
            row.update(batch_summary(jsonl(path / "vae_batches.jsonl"), metrics))
        tables["vae_batches_summary"].append(row)
        if keys["concurrency"] in cfg["ablation_concurrency"] or keys["deployment_mode"].endswith("-nobatch"):
            tables["ablation_summary"].append(row)
    for name, rows in list(tables.items()):
        table(out / (name + ".csv"), rows)
    dimensions = ["deployment_mode", "concurrency"]
    for name, extra, fields in (
        (
            "e2e",
            [],
            [
                "throughput_images_per_second",
                "throughput_images_per_minute",
                "mean_latency_s",
                "p50_latency_s",
                "p95_latency_s",
                "p99_latency_s",
                "max_latency_s",
                "total_duration_s",
            ],
        ),
        ("memory", ["phase", "device_id", "worker_role"], ["mean_memory_used_mib", "peak_memory_used_mib"]),
        (
            "vae_batches",
            [],
            [
                "total_vae_batches",
                "average_actual_batch_size",
                "multi_request_batch_ratio",
                "batched_request_ratio",
                "mean_vae_decode_time_ms",
                "mean_vae_queue_wait_ms",
                "mean_batch_formation_wait_ms",
                "end_to_end_throughput",
                "mean_latency_s",
                "p99_latency_s",
            ],
        ),
    ):
        table(out / (name + "_repeats.csv"), aggregate(tables[name + "_summary"], dimensions + extra, fields))

    for name in ("vae_batch_raw", "vae_batch_summary"):
        rows = []
        for path in sorted(root.glob(f"vae-microbenchmark*/{name}.csv")):
            status = path.parent / "status.json"
            trial_status = load(status)["status"] if status.exists() else "interrupted"
            with path.open(encoding="utf-8-sig", newline="") as file:
                rows.extend(
                    dict(attempt=path.parent.name, trial_status=trial_status, **r) for r in csv.DictReader(file)
                )
        table(out / (name + ".csv"), rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    summarize(parser.parse_args().root)
