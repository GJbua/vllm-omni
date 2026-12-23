# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Attach worker observations to measured HTTP requests by server-assigned IDs."""

import statistics
from collections import Counter

from .common import jsonl


def events(directory):
    return [row for path in sorted(directory.glob("worker-*.jsonl")) for row in jsonl(path)]


def validate_models(records, roles, quantization, dtype):
    devices = {}
    for row in records:
        if row["event"] != "model":
            continue
        mask = row["visible"]
        local = row["local_device"]
        physical = int(mask.split(",")[local]) if mask else local
        if physical in devices or roles.get(physical) != row["role"]:
            raise ValueError(f"duplicate or unexpected device binding {row}")
        if row["role"] != "vae" and (row["int8_tensors"] > 0) != (quantization == "int8"):
            raise ValueError(f"actual DiT INT8 weights do not match --quantization {row}")
        if row["role"] != "dit" and (row["vae_dtype"] != f"torch.{dtype}" or row["slicing"] or row["tiling"]):
            raise ValueError(f"unexpected VAE dtype, slicing or tiling {row}")
        devices[physical] = row["worker_id"]
    if devices.keys() != roles.keys() or len(set(devices.values())) != len(roles):
        raise ValueError(f"expected workers on {roles}, observed {devices}")
    return devices


def measured_traces(records, requests, split, limit):
    sizes = {r["request_id"]: r.get("n", 1) for r in requests}
    wanted = set(sizes)
    if len(wanted) != len(requests):
        raise ValueError("duplicate request IDs")
    assignments = {}
    batches = {}
    for row in records:
        if row["event"] == "assignment" and row["request_id"] in wanted:
            rid = row["request_id"]
            if rid in assignments:
                raise ValueError(f"multiple DiT admissions for {rid}")
            assignments[rid] = row["worker_id"]
        if row["event"] != "batch" or wanted.isdisjoint(row["request_ids"]):
            continue
        if not wanted.issuperset(row["request_ids"]):
            raise ValueError("mixed measured and non-measured requests in one batch")
        if not 1 <= len(row["request_ids"]) <= limit or row["batch_size"] != sum(sizes[i] for i in row["request_ids"]):
            raise ValueError("unexpected batch size or number of requests")
        key = row["worker_id"], row["vae_batch_id"]
        if key in batches and batches[key] != row:
            raise ValueError("conflicting duplicate batch")
        batches[key] = row
    if assignments.keys() != wanted:
        raise ValueError(f"missing DiT admissions for {wanted - assignments.keys()}")
    decoded = Counter(rid for b in batches.values() for rid in b["request_ids"])
    if decoded != Counter(wanted if split else []):
        raise ValueError("measured VAE batches do not cover the expected requests exactly once")
    return assignments, list(batches.values())


def batch_summary(batches, metrics):
    counts = Counter(b["batch_size"] for b in batches)
    calls = len(batches)
    images = sum(k * v for k, v in counts.items())
    singleton = sum(len(b["request_ids"]) == 1 for b in batches)
    if not calls or images != metrics["successful_images"]:
        raise ValueError("no complete VAE trace")
    return dict(
        total_vae_batches=calls,
        total_decoded_images=images,
        average_actual_batch_size=images / calls,
        **{f"batch_size_{i}_count": counts[i] for i in range(1, max(4, max(counts)) + 1)},
        multi_request_batch_ratio=1 - singleton / calls,
        batched_request_ratio=1 - singleton / metrics["successful_requests"],
        mean_vae_decode_time_ms=statistics.fmean(b["decode_duration_ms"] for b in batches),
        mean_vae_queue_wait_ms=statistics.fmean(x for b in batches for x in b["queue_wait_time_ms"]),
        mean_batch_formation_wait_ms=statistics.fmean(b["batch_formation_wait_ms"] for b in batches),
        end_to_end_throughput=metrics["throughput_images_per_second"],
        throughput_images_per_second=metrics["throughput_images_per_second"],
        throughput_images_per_minute=metrics["throughput_images_per_minute"],
        mean_latency_s=metrics["mean_latency_s"],
        p99_latency_s=metrics["p99_latency_s"],
    )
