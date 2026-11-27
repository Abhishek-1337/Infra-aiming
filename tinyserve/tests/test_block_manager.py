from tinyserve.block_manager import BlockManager
from tinyserve.sequence import Sequence


def seq(tokens, sid="s"):
    return Sequence(seq_id=sid, prompt_token_ids=list(tokens))


def test_allocates_on_demand_and_frees():
    bm = BlockManager(num_blocks=8, block_size=4)
    s = seq(range(10))
    assert bm.allocate(s, 10)  # ceil(10/4) = 3 blocks
    assert len(s.block_table) == 3 and bm.num_free_blocks == 5
    s.num_computed_tokens = 10
    assert bm.allocate(s, 2)  # 12 tokens still fit in 3 blocks
    assert len(s.block_table) == 3
    assert bm.allocate(s, 3)  # 13 tokens -> 4th block
    assert len(s.block_table) == 4
    bm.free_seq(s)
    assert bm.num_free_blocks == 8 and s.block_table == []


def test_out_of_blocks():
    bm = BlockManager(num_blocks=2, block_size=4)
    s = seq(range(12))
    assert not bm.allocate(s, 12)
    assert s.block_table == [] and bm.num_free_blocks == 2


def test_prefix_sharing_and_ref_counts():
    bm = BlockManager(num_blocks=8, block_size=4, enable_prefix_caching=True)
    a = seq([1, 2, 3, 4, 5, 6, 7, 8, 9], "a")
    assert bm.match_prefix(a) == 0
    bm.allocate(a, 9)
    a.num_computed_tokens = 9
    bm.cache_full_blocks(a)  # blocks 0 and 1 full -> cached
    b = seq([1, 2, 3, 4, 5, 6, 7, 8, 42, 43], "b")
    assert bm.match_prefix(b) == 8
    assert b.block_table == a.block_table[:2]
    assert bm.ref_count[a.block_table[0]] == 2
    bm.free_seq(a)
    assert bm.ref_count[b.block_table[0]] == 1  # still used by b


def test_freed_cached_blocks_are_revived_then_evicted():
    bm = BlockManager(num_blocks=3, block_size=2, enable_prefix_caching=True)
    a = seq([1, 2, 3, 4, 5], "a")
    bm.allocate(a, 5)
    a.num_computed_tokens = 5
    bm.cache_full_blocks(a)
    bm.free_seq(a)
    assert bm.num_free_blocks == 3
    b = seq([1, 2, 3, 4, 9], "b")
    assert bm.match_prefix(b) == 4  # revived from the free list
    assert bm.num_free_blocks == 1
    bm.free_seq(b)
    c = seq([7, 7, 7, 7, 7, 7], "c")  # needs all 3 blocks: evicts the cached ones
    assert bm.allocate(c, 6)
    d = seq([1, 2, 3, 4, 9], "d")
    assert bm.match_prefix(d) == 0


def test_never_matches_whole_prompt():
    bm = BlockManager(num_blocks=4, block_size=2, enable_prefix_caching=True)
    a = seq([1, 2, 3, 4], "a")
    bm.allocate(a, 4)
    a.num_computed_tokens = 4
    bm.cache_full_blocks(a)
    b = seq([1, 2, 3, 4], "b")
    assert bm.match_prefix(b) == 2  # leaves the last block so the step produces logits
