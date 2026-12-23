# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Route a scheduler decision to independent DiT replicas under the engine lock."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm_omni.diffusion.sched.interface import DiffusionSchedulerOutput, NewRequestData


class DiTGroupRouter:
    """Keep request state on its original group, including across preemption.

    The scheduler sends a new request only once. Another group's thread may
    observe it first, so retain the payload until its own group picks it up.
    """

    def __init__(self, group_count: int, group_capacity: int):
        self.group_count = group_count
        self.group_capacity = group_capacity
        self.owners: dict[str, int] = {}
        self.pending: dict[str, NewRequestData] = {}
        self._next_group = 0
        self._cleanup: list[set[str]] = [set() for _ in range(group_count)]

    def release(self, req_id: str, *, cleanup: bool = True) -> None:
        group = self.owners.pop(req_id, None)
        unsent = self.pending.pop(req_id, None)
        if cleanup and group is not None and unsent is None:
            self._cleanup[group].add(req_id)

    def select(self, output: DiffusionSchedulerOutput, group: int) -> DiffusionSchedulerOutput:
        for rid in output.finished_req_ids:
            self.release(rid)
        loads = [0] * self.group_count
        for rid in output.scheduled_cached_reqs.sched_req_ids:
            loads[self.owners[rid]] += 1
        for request in output.scheduled_new_reqs:
            # At concurrency below the group count a fixed tie-breaker keeps
            # selecting the lowest IDs. Rotate only among equally idle groups.
            owner = min(
                range(self.group_count),
                key=lambda g: (loads[g], (g - self._next_group) % self.group_count),
            )
            self._next_group = (owner + 1) % self.group_count
            loads[owner] += 1
            self.owners[request.sched_req_id] = owner
            self.pending[request.sched_req_id] = request

        # A resumed request stays on its original replica even if other groups
        # are free. Respect the per-replica activation memory limit.
        ids = [rid for rid in output.scheduled_req_ids if self.owners[rid] == group][: self.group_capacity]
        cached = [rid for rid in ids if rid not in self.pending]
        new = [self.pending.pop(rid) for rid in ids if rid in self.pending]
        finished = set()
        if ids:
            finished, self._cleanup[group] = self._cleanup[group], set()
        return replace(
            output,
            scheduled_new_reqs=new,
            scheduled_cached_reqs=replace(output.scheduled_cached_reqs, sched_req_ids=cached),
            finished_req_ids=finished,
            num_running_reqs=len(ids),
        )
