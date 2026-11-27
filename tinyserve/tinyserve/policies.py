"""Scheduling policies beyond FCFS (module 10).

A policy only decides *order*: which waiting request gets the next free seat, and which
running request is preempted when the KV cache runs out. The scheduler still enforces the
token budget, `max_num_seqs` and KV memory.

    --scheduler fcfs              arrival order (scheduler.FCFSPolicy)
    --scheduler priority          lower Sequence.priority first, with aging (no starvation)
    --scheduler priority-noaging  strict priority: low-priority work can starve
    --scheduler fair              per-tenant fair share of computed tokens (Sequence.tenant)

Priority comes from the `X-Priority` header (or a `priority` field in the body), tenant from
`X-Tenant`. Lower priority number = more important, like Unix nice values and vLLM's
priority scheduling.
"""

from __future__ import annotations

import os
import time
from collections import defaultdict

from .scheduler import Policy, register_policy
from .sequence import Sequence


class PriorityPolicy(Policy):
    """Strict priority + aging.

    effective_priority = priority - aging_per_s * seconds_waited

    With aging, a request with priority 2 that has waited 4 s (at the default 0.5/s) competes
    like a fresh priority-0 request, so it can't wait forever. With aging_per_s = 0 a steady
    stream of priority-0 requests starves everything else.
    Override the rate with the env var TINYSERVE_PRIORITY_AGING (priority levels per second).
    """

    name = "priority"
    aging_per_s = float(os.environ.get("TINYSERVE_PRIORITY_AGING", "0.5"))

    def __init__(self, aging_per_s: float | None = None, clock=time.monotonic):
        if aging_per_s is not None:
            self.aging_per_s = aging_per_s
        self.clock = clock

    def effective(self, seq: Sequence, now: float) -> float:
        return seq.priority - self.aging_per_s * (now - seq.arrival_time)

    def pick_next(self, waiting: list[Sequence]) -> int:
        now = self.clock()
        # min effective priority; ties broken by arrival (FCFS within a class)
        return min(range(len(waiting)), key=lambda i: (self.effective(waiting[i], now), waiting[i].arrival_time))

    def pick_victim(self, candidates: list[Sequence]) -> int:
        # Preempt the least important (highest effective priority), newest first among equals.
        now = self.clock()
        return max(range(len(candidates)), key=lambda i: (self.effective(candidates[i], now), candidates[i].arrival_time))


class StrictPriorityPolicy(PriorityPolicy):
    name = "priority-noaging"
    aging_per_s = 0.0


class FairSharePolicy(Policy):
    """Per-tenant fair share, in the spirit of start-time fair queuing / deficit round robin.

    We count the tokens computed for each tenant (prefill + decode, via `on_scheduled`).
    The next seat goes to the waiting tenant that has been served the *least*; within a
    tenant, FCFS. A tenant that was idle doesn't get unlimited credit: its count is pulled
    up to within `max_lag_tokens` of the busiest active tenant, so a newcomer gets
    priority for a while, not forever.

    Preemption picks a running request from the most-served tenant.
    """

    name = "fair"
    max_lag_tokens = 4096

    def __init__(self, max_lag_tokens: int | None = None):
        if max_lag_tokens is not None:
            self.max_lag_tokens = max_lag_tokens
        self.served: dict[str, float] = defaultdict(float)

    def _clamp(self, tenants: set[str]) -> None:
        if not self.served:
            return
        top = max(self.served.values())
        for t in tenants:
            self.served[t] = max(self.served[t], top - self.max_lag_tokens)

    def pick_next(self, waiting: list[Sequence]) -> int:
        tenants = {s.tenant for s in waiting}
        self._clamp(tenants)
        best_tenant = min(tenants, key=lambda t: self.served[t])
        for i, s in enumerate(waiting):  # waiting is in arrival order (preempted ones at the front)
            if s.tenant == best_tenant:
                return i
        return 0  # unreachable

    def pick_victim(self, candidates: list[Sequence]) -> int:
        return max(range(len(candidates)), key=lambda i: (self.served[candidates[i].tenant], candidates[i].arrival_time))

    def on_scheduled(self, seq: Sequence, num_tokens: int) -> None:
        self.served[seq.tenant] += num_tokens


register_policy("priority", PriorityPolicy)
register_policy("priority-noaging", StrictPriorityPolicy)
register_policy("fair", FairSharePolicy)
