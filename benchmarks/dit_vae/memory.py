# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ascend 910B device HBM accounting, one npu-smi snapshot per sample."""

import re
import statistics
import subprocess
import threading
import time
from collections import defaultdict

from .common import timestamp


def parse_smi(text):
    """Read the last used/total pair only when identified as the HBM column."""
    result = {}
    pending = None
    hbm = False
    for line in text.splitlines():
        if "|" not in line:
            continue
        if "Process id" in line or "Process ID" in line:
            break
        if "HBM-Usage" in line:
            hbm = bool(re.search(r"HBM-Usage\s*\(Mi?B\)\s*\|\s*$", line, re.I))
            continue
        fields = [s.strip() for s in line.strip().strip("|").split("|")]
        if not hbm or len(fields) < 3:
            continue
        device = re.match(r"^(\d+)\s+\S+", fields[0])
        if pending is None and device:
            pending = int(device[1])
            continue
        if pending is None or not re.fullmatch(r"\d+(?:\s+\d+)?", fields[0]):
            continue
        values = re.findall(r"(\d+)\s*/\s*(\d+)", fields[-1])
        if not values:
            raise ValueError(f"unreadable HBM usage for NPU {pending}")
        used, total = map(int, values[-1])
        if not 0 <= used <= total or total == 0 or pending in result:
            raise ValueError(f"invalid or ambiguous NPU {pending} HBM")
        result[pending] = used, total
        pending = None
    if not result:
        raise ValueError("unsupported npu-smi info format, check memory.log for HBM-Usage(MB)")
    return result


class Monitor:
    def __init__(self, path, roles, interval):
        self.path = path
        self.roles = roles
        self.interval = interval
        self.rows = []
        self.errors = []
        self.done = threading.Event()
        self.thread = threading.Thread(target=self._loop)

    def sample(self, phase):
        start = timestamp()
        try:
            proc = subprocess.run(["npu-smi", "info"], capture_output=True, timeout=30, text=True, errors="replace")
            end = timestamp()
            with self.path.open("a", encoding="utf-8") as file:
                file.write(f"=== {phase} {start} {end} rc={proc.returncode} ===\n{proc.stdout}\n{proc.stderr}\n")
            proc.check_returncode()
            readings = parse_smi(proc.stdout)
            missing = self.roles.keys() - readings.keys()
            if missing:
                raise ValueError(f"missing NPU IDs {missing}")
            for device, role in self.roles.items():
                used, total = readings[device]
                self.rows.append(
                    dict(
                        timestamp=start,
                        sample_end=end,
                        device_id=device,
                        worker_role=role,
                        phase=phase,
                        memory_used_mib=used,
                        memory_total_mib=total,
                    )
                )
        except Exception as exc:
            self.errors.append(f"{start} {exc}")

    def _loop(self):
        while not self.done.is_set():
            start = time.monotonic()
            self.sample("benchmark")
            self.done.wait(max(0, self.interval - (time.monotonic() - start)))

    def idle(self):
        self.sample("idle")
        if self.errors:
            raise RuntimeError(self.errors[0])

    def start(self):
        self.thread.start()

    def stop(self):
        self.done.set()
        if self.thread.ident is not None:
            self.thread.join()

    def in_window(self, metrics):
        return [
            r
            for r in self.rows
            if r["phase"] == "idle"
            or metrics["measurement_start"] <= r["timestamp"] <= r["sample_end"] <= metrics["measurement_end"]
        ]


def summarize_memory(rows, roles):
    """Never use a partial snapshot for system totals, or sum per-card peaks."""
    groups = defaultdict(dict)
    for r in rows:
        key = r["phase"], r["timestamp"]
        device = r["device_id"]
        if device in groups[key]:
            raise ValueError("duplicate memory sample")
        groups[key][device] = r["memory_used_mib"]
    summaries = []
    for phase in ("idle", "benchmark"):
        samples = [v for (p, _), v in groups.items() if p == phase and v.keys() == roles.keys()]
        if not samples:
            raise ValueError(f"no complete {phase} HBM snapshot inside the time window")

        def emit(device, role, values):
            summaries.append(
                dict(
                    phase=phase,
                    device_id=device,
                    worker_role=role,
                    samples=len(samples),
                    mean_memory_used_mib=statistics.fmean(values),
                    peak_memory_used_mib=max(values),
                )
            )

        for device, role in roles.items():
            emit(device, role, [s[device] for s in samples])
        front = [d for d, role in roles.items() if role != "vae"]
        emit("dit_mean", "dit_mean", [statistics.fmean(s[d] for d in front) for s in samples])
        emit("system", "system", [sum(s.values()) for s in samples])
    return summaries
