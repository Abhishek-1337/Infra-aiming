"""KV cache storage.

Both caches store K and V as one big *slot pool* per layer: a tensor of shape
[num_slots, num_kv_heads, head_dim]. A token's K/V lives in exactly one slot.
The only difference between the two designs is how slots are handed out:

* ContiguousKVCache (module 07): each running sequence reserves one region of
  `max_model_len` slots up front. Simple, but memory is reserved for tokens that
  may never be generated, so few sequences fit.
* PagedKVCache (module 08): slots are grouped into blocks of `block_size`; a
  BlockManager hands blocks out on demand. Memory follows actual usage.

The model never sees the difference: it receives slot indices (see AttnMeta).
"""

from __future__ import annotations

import torch

from .block_manager import BlockManager
from .config import ModelConfig
from .sequence import Sequence


class KVCache:
    """Common storage + interface used by the scheduler and engine."""

    def __init__(self, cfg: ModelConfig, num_slots: int, device: torch.device, dtype: torch.dtype):
        shape = (num_slots, cfg.num_kv_heads, cfg.head_dim)
        self.k = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(cfg.num_layers)]
        self.v = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(cfg.num_layers)]
        self.num_slots = num_slots
        self.bytes = 2 * cfg.num_layers * num_slots * cfg.num_kv_heads * cfg.head_dim * self.k[0].element_size()

    # --- interface ---------------------------------------------------------------------
    def slots(self, seq: Sequence, start: int, end: int) -> list[int]:
        """Slot indices for token positions [start, end) of seq."""
        raise NotImplementedError

    def can_allocate(self, seq: Sequence, num_new_tokens: int) -> bool:
        raise NotImplementedError

    def allocate(self, seq: Sequence, num_new_tokens: int) -> bool:
        """Ensure storage for seq.num_computed_tokens + num_new_tokens tokens."""
        raise NotImplementedError

    def free(self, seq: Sequence) -> None:
        raise NotImplementedError

    def match_prefix(self, seq: Sequence) -> int:
        """Prefix caching hook: number of leading tokens already cached (0 if unsupported)."""
        return 0

    def on_computed(self, seq: Sequence) -> None:
        """Called after a step that advanced seq.num_computed_tokens."""

    def usage(self) -> float:
        raise NotImplementedError


class ContiguousKVCache(KVCache):
    def __init__(self, cfg, max_num_seqs: int, max_model_len: int, device, dtype):
        super().__init__(cfg, max_num_seqs * max_model_len, device, dtype)
        self.max_model_len = max_model_len
        self.free_regions = list(range(max_num_seqs))
        self.num_regions = max_num_seqs

    def slots(self, seq, start, end):
        base = seq.slot_base * self.max_model_len
        return list(range(base + start, base + end))

    def can_allocate(self, seq, num_new_tokens):
        if seq.num_computed_tokens + num_new_tokens > self.max_model_len:
            return False
        return seq.slot_base is not None or bool(self.free_regions)

    def allocate(self, seq, num_new_tokens):
        if not self.can_allocate(seq, num_new_tokens):
            return False
        if seq.slot_base is None:
            seq.slot_base = self.free_regions.pop()
        return True

    def free(self, seq):
        if seq.slot_base is not None:
            self.free_regions.append(seq.slot_base)
            seq.slot_base = None

    def usage(self):
        return 1.0 - len(self.free_regions) / self.num_regions


class PagedKVCache(KVCache):
    def __init__(self, cfg, num_blocks: int, block_size: int, device, dtype, enable_prefix_caching=False):
        super().__init__(cfg, num_blocks * block_size, device, dtype)
        self.block_size = block_size
        self.bm = BlockManager(num_blocks, block_size, enable_prefix_caching)

    def slots(self, seq, start, end):
        bs, table = self.block_size, seq.block_table
        return [table[p // bs] * bs + p % bs for p in range(start, end)]

    def can_allocate(self, seq, num_new_tokens):
        return self.bm.can_allocate(seq, num_new_tokens)

    def allocate(self, seq, num_new_tokens):
        return self.bm.allocate(seq, num_new_tokens)

    def free(self, seq):
        self.bm.free_seq(seq)

    def match_prefix(self, seq):
        return self.bm.match_prefix(seq)

    def on_computed(self, seq):
        self.bm.cache_full_blocks(seq)

    def usage(self):
        return self.bm.usage()
