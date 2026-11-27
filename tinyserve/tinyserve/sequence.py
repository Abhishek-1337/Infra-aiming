"""Per-request state that the scheduler, KV cache and engine share."""

from __future__ import annotations

import enum
import time
from dataclasses import dataclass, field

import torch

from .sampling import SamplingParams


class SequenceStatus(enum.Enum):
    WAITING = "waiting"  # queued, or preempted and waiting to be recomputed
    RUNNING = "running"
    FINISHED = "finished"


@dataclass
class Sequence:
    seq_id: str
    prompt_token_ids: list[int]
    params: SamplingParams = field(default_factory=SamplingParams)
    output_token_ids: list[int] = field(default_factory=list)
    status: SequenceStatus = SequenceStatus.WAITING
    # How many tokens (prompt + output) already have K/V in the cache. The engine feeds
    # tokens[num_computed_tokens:] next step. After a token is sampled, num_tokens grows by
    # one and the gap of 1 is the next decode step.
    num_computed_tokens: int = 0
    # Paged mode: physical block ids, one per `block_size` tokens. Contiguous mode: unused.
    block_table: list[int] = field(default_factory=list)
    block_hashes: list[int] = field(default_factory=list)  # prefix caching: hash of each full block
    slot_base: int | None = None  # contiguous mode: start of this sequence's reserved region
    # Scheduling hints for pluggable policies (module 10).
    priority: int = 0  # lower = more important
    tenant: str = "default"
    # Timing (seconds, time.monotonic()).
    arrival_time: float = field(default_factory=time.monotonic)
    first_scheduled_time: float | None = None
    first_token_time: float | None = None
    last_token_time: float | None = None
    finish_reason: str | None = None  # "stop" | "length" | "abort"
    num_preemptions: int = 0
    generator: torch.Generator | None = None

    def __post_init__(self):
        if self.params.seed is not None:
            self.generator = torch.Generator().manual_seed(self.params.seed)

    @property
    def all_token_ids(self) -> list[int]:
        return self.prompt_token_ids + self.output_token_ids

    @property
    def num_tokens(self) -> int:
        return len(self.prompt_token_ids) + len(self.output_token_ids)

    @property
    def num_prompt_tokens(self) -> int:
        return len(self.prompt_token_ids)

    @property
    def is_prefill(self) -> bool:
        """True until the whole prompt (plus any outputs being recomputed) is in the cache."""
        return self.num_tokens - self.num_computed_tokens > 1

    @property
    def is_finished(self) -> bool:
        return self.status == SequenceStatus.FINISHED
