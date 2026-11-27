"""PagedAttention-style block manager (module 08).

GPU (or CPU) memory for K/V is split into `num_blocks` fixed-size blocks of
`block_size` tokens. Each sequence owns a *block table*: a list of physical block
ids, one per `block_size` logical tokens. Blocks are allocated on demand as the
sequence grows, so nobody reserves memory for tokens they may never generate.

Prefix caching: when a block is completely full, it gets a hash of (previous
block's hash, its tokens). A later sequence whose prompt starts with the same
tokens finds those hashes and reuses the blocks (ref_count += 1) instead of
recomputing them. Freed blocks keep their hash and stay reusable until the
allocator needs the space (LRU eviction).
"""

from __future__ import annotations

from collections import OrderedDict

from .sequence import Sequence


def block_hash(prev_hash: int | None, tokens: tuple[int, ...]) -> int:
    return hash((prev_hash, tokens))


class BlockManager:
    def __init__(self, num_blocks: int, block_size: int, enable_prefix_caching: bool = False):
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.enable_prefix_caching = enable_prefix_caching
        self.ref_count = [0] * num_blocks
        # Free blocks in LRU order (oldest first). Values unused; OrderedDict gives O(1) remove.
        self.free: OrderedDict[int, None] = OrderedDict((b, None) for b in range(num_blocks))
        self.hash_of: dict[int, int] = {}  # block id -> hash (only full, cached blocks)
        self.cached: dict[int, int] = {}  # hash -> block id
        # stats
        self.prefix_hits = 0
        self.prefix_queries = 0

    # ------------------------------------------------------------------ queries
    @property
    def num_free_blocks(self) -> int:
        return len(self.free)

    def usage(self) -> float:
        return 1.0 - self.num_free_blocks / self.num_blocks

    def blocks_needed(self, seq: Sequence, num_new_tokens: int) -> int:
        total = seq.num_computed_tokens + num_new_tokens
        need = -(-total // self.block_size)  # ceil
        return max(0, need - len(seq.block_table))

    def can_allocate(self, seq: Sequence, num_new_tokens: int) -> bool:
        return self.blocks_needed(seq, num_new_tokens) <= self.num_free_blocks

    # ------------------------------------------------------------------ allocation
    def _take_free_block(self) -> int:
        block, _ = self.free.popitem(last=False)  # least recently freed
        h = self.hash_of.pop(block, None)
        if h is not None and self.cached.get(h) == block:
            del self.cached[h]  # evict: its content is about to be overwritten
        self.ref_count[block] = 1
        return block

    def allocate(self, seq: Sequence, num_new_tokens: int) -> bool:
        """Make sure seq's block table covers num_computed_tokens + num_new_tokens. False if out of blocks."""
        n = self.blocks_needed(seq, num_new_tokens)
        if n > self.num_free_blocks:
            return False
        for _ in range(n):
            seq.block_table.append(self._take_free_block())
        return True

    def free_seq(self, seq: Sequence) -> None:
        # Free in reverse so a sequence's tail blocks are evicted before its (more shareable) head.
        for b in reversed(seq.block_table):
            self.ref_count[b] -= 1
            assert self.ref_count[b] >= 0, "double free"
            if self.ref_count[b] == 0:
                self.free[b] = None
        seq.block_table = []
        seq.block_hashes = []

    # ------------------------------------------------------------------ prefix caching
    def match_prefix(self, seq: Sequence) -> int:
        """Called once, before a sequence's first prefill. Reuses cached full blocks for the
        longest matching prefix. Returns the number of tokens whose K/V is already there."""
        if not self.enable_prefix_caching or seq.block_table:
            return 0
        tokens = seq.all_token_ids
        bs = self.block_size
        # Always leave at least one token to compute, so the step produces logits.
        max_blocks = (len(tokens) - 1) // bs
        prev: int | None = None
        hits: list[tuple[int, int]] = []
        for i in range(max_blocks):
            h = block_hash(prev, tuple(tokens[i * bs : (i + 1) * bs]))
            b = self.cached.get(h)
            if b is None:
                break
            hits.append((b, h))
            prev = h
        self.prefix_queries += max_blocks
        self.prefix_hits += len(hits)
        for b, h in hits:
            if self.ref_count[b] == 0:
                del self.free[b]  # was free but still cached: revive it
            self.ref_count[b] += 1
            seq.block_table.append(b)
            seq.block_hashes.append(h)
        return len(hits) * bs

    def cache_full_blocks(self, seq: Sequence) -> None:
        """After a step: register every block that is now completely computed."""
        if not self.enable_prefix_caching:
            return
        bs = self.block_size
        full = seq.num_computed_tokens // bs
        tokens = seq.all_token_ids
        while len(seq.block_hashes) < full:
            i = len(seq.block_hashes)
            prev = seq.block_hashes[-1] if seq.block_hashes else None
            h = block_hash(prev, tuple(tokens[i * bs : (i + 1) * bs]))
            seq.block_hashes.append(h)
            b = seq.block_table[i]
            if h not in self.cached:  # first writer wins; duplicates just stay private
                self.cached[h] = b
                self.hash_of[b] = h
