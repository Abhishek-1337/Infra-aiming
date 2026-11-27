"""The iteration-level scheduler: decides, every step, which sequences run and how many tokens each.

One step has a token budget (`max_num_batched_tokens`). We fill it in two passes:

1. RUNNING sequences first. A decoding sequence needs 1 token; one still in prefill
   (chunked prefill) takes as many prompt tokens as the budget allows. If the KV cache
   is out of space, we *preempt* a running sequence (free its KV, send it back to the
   waiting queue to be recomputed later) until the allocation succeeds.
2. WAITING sequences, picked by the policy, while there is budget, a free seat
   (`max_num_seqs`) and KV space. A long prompt that doesn't fit the remaining budget
   gets a partial chunk and continues next step.

Because finished sequences leave and new ones join at every step, this is
*continuous batching* (Orca, OSDI '22). The policy object decides the order; module 10
adds priority and fair-share policies via `register_policy`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from .kv_cache import KVCache
from .sequence import Sequence, SequenceStatus


# ----------------------------------------------------------------------------- policies


class Policy:
    """Strategy for ordering. Override any of the three methods."""

    name = "base"

    def pick_next(self, waiting: list[Sequence]) -> int:
        """Index of the waiting sequence to admit next."""
        return 0

    def pick_victim(self, candidates: list[Sequence]) -> int:
        """Index (into candidates) of the running sequence to preempt when KV runs out."""
        return len(candidates) - 1

    def on_scheduled(self, seq: Sequence, num_tokens: int) -> None:
        """Accounting hook, e.g. for per-tenant fair share."""


class FCFSPolicy(Policy):
    """First come, first served: admit in arrival order, preempt the newest."""

    name = "fcfs"


POLICIES: dict[str, type[Policy]] = {"fcfs": FCFSPolicy}


def register_policy(name: str, cls: type[Policy]) -> None:
    POLICIES[name] = cls


# ----------------------------------------------------------------------------- admission control


class AdmissionRejected(Exception):
    """Raised when the waiting queue is full. The server turns it into HTTP 429 + Retry-After.

    Rejecting early is *backpressure*: a fast "no, try again in 2 s" is better for everyone than
    accepting the request and letting it sit in a queue that only grows (module 10)."""

    def __init__(self, num_waiting: int, limit: int, retry_after: float):
        super().__init__(f"server overloaded: {num_waiting} requests waiting (limit {limit}); retry in ~{retry_after:.0f}s")
        self.num_waiting = num_waiting
        self.limit = limit
        self.retry_after = retry_after


# ----------------------------------------------------------------------------- output


@dataclass
class ScheduledSeq:
    seq: Sequence
    num_new_tokens: int


@dataclass
class SchedulerOutput:
    scheduled: list[ScheduledSeq] = field(default_factory=list)
    preempted: list[Sequence] = field(default_factory=list)

    @property
    def prefills(self) -> list[ScheduledSeq]:
        return [s for s in self.scheduled if s.num_new_tokens > 1 or s.seq.num_computed_tokens < s.seq.num_prompt_tokens]

    @property
    def decodes(self) -> list[ScheduledSeq]:
        return [s for s in self.scheduled if s not in self.prefills]

    @property
    def num_batched_tokens(self) -> int:
        return sum(s.num_new_tokens for s in self.scheduled)

    @property
    def is_empty(self) -> bool:
        return not self.scheduled


# ----------------------------------------------------------------------------- scheduler


class Scheduler:
    def __init__(
        self,
        kv_cache: KVCache,
        max_num_seqs: int = 16,
        max_num_batched_tokens: int = 512,
        policy: str | Policy = "fcfs",
        max_num_waiting: int = 0,
    ):
        self.kv = kv_cache
        self.max_num_seqs = max_num_seqs
        self.max_num_batched_tokens = max_num_batched_tokens
        self.policy = POLICIES[policy]() if isinstance(policy, str) else policy
        self.waiting: list[Sequence] = []
        self.running: list[Sequence] = []
        self.num_preemptions = 0
        self.max_num_waiting = max_num_waiting  # 0 = unbounded queue (no admission control)
        self.num_rejected = 0

    # ------------------------------------------------------------------ admission control
    def check_admission(self, extra_pending: int = 0) -> None:
        """Called from the HTTP thread *before* a request is queued. `extra_pending` counts
        requests accepted but not yet handed to the engine thread. Raises AdmissionRejected."""
        if not self.max_num_waiting:
            return
        n = len(self.waiting) + extra_pending
        if n >= self.max_num_waiting:
            self.num_rejected += 1
            # Rough hint: assume the queue drains at about one seat-worth per second per running seq.
            retry_after = max(1.0, n / max(len(self.running), 1))
            raise AdmissionRejected(n, self.max_num_waiting, retry_after)

    # ------------------------------------------------------------------ queue management
    def add(self, seq: Sequence) -> None:
        seq.status = SequenceStatus.WAITING
        self.waiting.append(seq)

    def finish(self, seq: Sequence, reason: str) -> None:
        seq.status = SequenceStatus.FINISHED
        seq.finish_reason = reason
        if seq in self.running:
            self.running.remove(seq)
        if seq in self.waiting:
            self.waiting.remove(seq)
        self.kv.free(seq)

    def abort(self, seq_id: str) -> Sequence | None:
        for q in (self.running, self.waiting):
            for s in q:
                if s.seq_id == seq_id:
                    self.finish(s, "abort")
                    return s
        return None

    def has_unfinished(self) -> bool:
        return bool(self.waiting or self.running)

    def _preempt(self, seq: Sequence) -> None:
        """Recompute-style preemption: throw away its KV; it re-prefills prompt + outputs later."""
        self.kv.free(seq)
        seq.num_computed_tokens = 0
        seq.status = SequenceStatus.WAITING
        seq.num_preemptions += 1
        self.num_preemptions += 1

    # ------------------------------------------------------------------ the core
    def schedule(self) -> SchedulerOutput:
        out = SchedulerOutput()
        budget = self.max_num_batched_tokens

        # 1) running sequences (decodes + unfinished chunked prefills)
        i = 0
        while i < len(self.running) and budget > 0:
            seq = self.running[i]
            n = min(seq.num_tokens - seq.num_computed_tokens, budget)
            scheduled = True
            while not self.kv.allocate(seq, n):
                candidates = self.running[i:]  # never preempt someone already scheduled this step
                victim = candidates[self.policy.pick_victim(candidates)]
                self.running.remove(victim)
                self._preempt(victim)
                out.preempted.append(victim)
                if victim is seq:
                    scheduled = False
                    break
            if not scheduled:
                continue
            out.scheduled.append(ScheduledSeq(seq, n))
            self.policy.on_scheduled(seq, n)
            budget -= n
            i += 1
        # Preempted sequences go to the front of the queue, in their original order.
        self.waiting[:0] = list(reversed(out.preempted))

        # 2) waiting sequences (skip if we just had to preempt: memory is tight)
        while not out.preempted and self.waiting and budget > 0 and len(self.running) < self.max_num_seqs:
            j = self.policy.pick_next(self.waiting)
            seq = self.waiting[j]
            if seq.num_computed_tokens == 0:
                seq.num_computed_tokens = self.kv.match_prefix(seq)  # prefix cache hit: skip those tokens
            n = min(seq.num_tokens - seq.num_computed_tokens, budget)
            if not self.kv.allocate(seq, n):
                if seq.num_computed_tokens:  # give back prefix blocks we just grabbed
                    self.kv.free(seq)
                    seq.num_computed_tokens = 0
                break  # head-of-line: wait for memory to free up
            self.waiting.pop(j)
            seq.status = SequenceStatus.RUNNING
            if seq.first_scheduled_time is None:
                seq.first_scheduled_time = time.monotonic()
            self.running.append(seq)
            out.scheduled.append(ScheduledSeq(seq, n))
            self.policy.on_scheduled(seq, n)
            budget -= n
        return out


# Register the extra policies (priority, fair, ...) so `--scheduler <name>` can find them.
from . import policies as _policies  # noqa: E402,F401  (import for its side effect)
