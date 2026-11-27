"""Scheduling policies (module 10): ordering, starvation, fairness, admission control.
Output must stay identical to HF under every policy: policies change *when*, never *what*."""

import pytest

from tinyserve.engine import EngineConfig, LLMEngine
from tinyserve.policies import FairSharePolicy, PriorityPolicy, StrictPriorityPolicy
from tinyserve.sampling import SamplingParams
from tinyserve.scheduler import POLICIES, AdmissionRejected, Scheduler
from tinyserve.sequence import Sequence

from .conftest import MODEL, PROMPTS


def seq(i, priority=0, tenant="default", arrival=0.0):
    s = Sequence(seq_id=f"s{i}", prompt_token_ids=[1, 2, 3], priority=priority, tenant=tenant)
    s.arrival_time = arrival
    return s


def test_registered():
    assert {"fcfs", "priority", "priority-noaging", "fair"} <= set(POLICIES)


def test_priority_orders_by_priority_then_arrival():
    p = PriorityPolicy(aging_per_s=0.0, clock=lambda: 10.0)
    w = [seq(0, priority=5, arrival=0), seq(1, priority=0, arrival=2), seq(2, priority=0, arrival=1)]
    assert w[p.pick_next(w)].seq_id == "s2"  # priority 0, earliest
    # victim: least important, newest
    assert w[p.pick_victim(w)].seq_id == "s0"


def test_aging_prevents_starvation():
    now = 100.0
    old_low = seq(0, priority=5, arrival=0.0)  # waited 100 s
    fresh_high = seq(1, priority=0, arrival=99.0)
    strict = StrictPriorityPolicy(clock=lambda: now)
    aging = PriorityPolicy(aging_per_s=0.1, clock=lambda: now)
    w = [old_low, fresh_high]
    assert w[strict.pick_next(w)] is fresh_high  # starves forever
    assert w[aging.pick_next(w)] is old_low  # 5 - 10 = -5 beats 0 - 0.1


def test_fair_share_picks_least_served_tenant():
    f = FairSharePolicy()
    f.on_scheduled(seq(0, tenant="flood"), 1000)
    w = [seq(1, tenant="flood", arrival=0), seq(2, tenant="flood", arrival=1), seq(3, tenant="quiet", arrival=2)]
    assert w[f.pick_next(w)].tenant == "quiet"
    running = [seq(4, tenant="quiet"), seq(5, tenant="flood")]
    assert running[f.pick_victim(running)].tenant == "flood"


def test_fair_share_bounded_credit():
    f = FairSharePolicy(max_lag_tokens=100)
    f.on_scheduled(seq(0, tenant="a"), 10_000)
    w = [seq(1, tenant="b")]
    f.pick_next(w)
    assert f.served["b"] == 10_000 - 100  # an idle newcomer doesn't get 10k tokens of credit


def test_admission_control():
    s = Scheduler(kv_cache=None, max_num_waiting=2)
    s.check_admission()
    s.waiting = [seq(0), seq(1)]
    with pytest.raises(AdmissionRejected) as e:
        s.check_admission()
    assert e.value.retry_after >= 1 and s.num_rejected == 1
    s.waiting = [seq(0)]
    with pytest.raises(AdmissionRejected):
        s.check_admission(extra_pending=1)  # counts requests not yet handed to the engine
    Scheduler(kv_cache=None).check_admission(extra_pending=10_000)  # 0 = unbounded


def make_engine(loaded, **kw):
    model, _, _, tok = loaded
    return LLMEngine(EngineConfig(model=MODEL, num_kv_blocks=256, **kw), model=model, tokenizer=tok)


@pytest.mark.parametrize("policy", ["priority", "fair"])
def test_policies_keep_outputs_identical(loaded, reference, policy):
    e = make_engine(loaded, scheduler=policy, max_num_seqs=2)
    tok = loaded[3]
    seqs = [
        e.add_request(tok(p)["input_ids"], SamplingParams(max_tokens=32, temperature=0), priority=i % 3, tenant=f"t{i % 2}")
        for i, p in enumerate(PROMPTS)
    ]
    while e.has_unfinished():
        e.step()
    assert {p: s.output_token_ids for p, s in zip(PROMPTS, seqs)} == reference


def test_priority_runs_important_first(loaded):
    e = make_engine(loaded, scheduler="priority", max_num_seqs=1)
    tok = loaded[3]
    ids = tok("Hello")["input_ids"]
    low = [e.add_request(ids, SamplingParams(max_tokens=3, ignore_eos=True), priority=5) for _ in range(3)]
    high = e.add_request(ids, SamplingParams(max_tokens=3, ignore_eos=True), priority=0)
    order = []
    while e.has_unfinished():
        for out in e.step():
            if out.finished:
                order.append(out.seq)
    assert order[0] is high and {s.seq_id for s in order[1:]} == {s.seq_id for s in low}
