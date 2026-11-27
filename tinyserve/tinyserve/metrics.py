"""Prometheus metrics for tinyserve (module 15).

The server calls `create_metrics(engine)` at startup (see server.attach_metrics). The object
returned is an EngineObserver: the engine thread calls its on_* hooks, and the HTTP thread
calls `render()` for GET /metrics. A lock keeps the two threads from tearing a histogram.

Metric names mirror vLLM's (`vllm:...` -> `tinyserve:...`) so the same PromQL and Grafana
panels work against both engines:

    gauges      tinyserve:num_requests_running, tinyserve:num_requests_waiting,
                tinyserve:kv_cache_usage_perc
    counters    tinyserve:num_preemptions_total, tinyserve:prompt_tokens_total,
                tinyserve:generation_tokens_total,
                tinyserve:request_success_total{finished_reason=...}
    histograms  tinyserve:time_to_first_token_seconds,
                tinyserve:inter_token_latency_seconds,
                tinyserve:e2e_request_latency_seconds

Hand-rolled (no prometheus_client dependency) so you can read exactly what the text
exposition format looks like.
"""

from __future__ import annotations

import math
import threading
import time
from bisect import bisect_left

from .engine import EngineObserver, LLMEngine
from .sequence import Sequence

# Bucket upper bounds in seconds, close to vLLM's defaults.
TTFT_BUCKETS = [0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.25, 0.5, 0.75, 1.0, 2.5, 5.0, 7.5, 10.0, 20.0, 40.0, 80.0]
ITL_BUCKETS = [0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 2.5, 5.0, 7.5, 10.0, 20.0, 40.0, 80.0]
E2E_BUCKETS = [0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 2.5, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0, 60.0, 120.0, 240.0, 480.0]


class Histogram:
    """Cumulative-bucket histogram, the shape Prometheus expects."""

    def __init__(self, name: str, help_: str, buckets: list[float]):
        self.name, self.help, self.buckets = name, help_, list(buckets)
        self.counts = [0] * (len(buckets) + 1)  # last slot = +Inf
        self.sum = 0.0
        self.count = 0

    def observe(self, v: float) -> None:
        self.counts[bisect_left(self.buckets, v)] += 1
        self.sum += v
        self.count += 1

    def render(self, labels: str) -> list[str]:
        out = [f"# HELP {self.name} {self.help}", f"# TYPE {self.name} histogram"]
        cum = 0
        for le, c in zip(self.buckets + [math.inf], self.counts):
            cum += c
            le_s = "+Inf" if le == math.inf else repr(float(le))
            out.append(f'{self.name}_bucket{{{labels},le="{le_s}"}} {cum}')
        out.append(f"{self.name}_sum{{{labels}}} {self.sum}")
        out.append(f"{self.name}_count{{{labels}}} {self.count}")
        return out


class TinyServeMetrics(EngineObserver):
    def __init__(self, engine: LLMEngine, model_name: str | None = None):
        self.engine = engine
        self.model_name = model_name or engine.config.model
        self._lock = threading.Lock()
        self._last_token: dict[str, float] = {}
        self.preemptions = 0
        self.prompt_tokens = 0
        self.generation_tokens = 0
        self.finished: dict[str, int] = {}
        self.ttft = Histogram("tinyserve:time_to_first_token_seconds", "Time from arrival to first generated token.", TTFT_BUCKETS)
        self.itl = Histogram("tinyserve:inter_token_latency_seconds", "Time between consecutive generated tokens.", ITL_BUCKETS)
        self.e2e = Histogram("tinyserve:e2e_request_latency_seconds", "Time from arrival to the request finishing.", E2E_BUCKETS)

    # ---- engine thread hooks ----------------------------------------------------------
    def on_first_token(self, seq: Sequence) -> None:
        with self._lock:
            self.ttft.observe(seq.first_token_time - seq.arrival_time)
            self.prompt_tokens += seq.num_prompt_tokens

    def on_token(self, seq: Sequence, token_id: int) -> None:
        now = seq.last_token_time or time.monotonic()
        with self._lock:
            prev = self._last_token.get(seq.seq_id)
            if prev is not None:
                self.itl.observe(now - prev)
            self._last_token[seq.seq_id] = now
            self.generation_tokens += 1

    def on_request_finished(self, seq: Sequence) -> None:
        with self._lock:
            self._last_token.pop(seq.seq_id, None)
            self.e2e.observe(time.monotonic() - seq.arrival_time)
            reason = seq.finish_reason or "abort"
            self.finished[reason] = self.finished.get(reason, 0) + 1

    def on_preempted(self, seq: Sequence) -> None:
        with self._lock:
            # A recomputed sequence will produce its "next" token again after a gap; don't
            # count that gap as an inter-token latency of the decode loop... but users DO see
            # it. vLLM counts it, so we do too: keep the last-token time.
            self.preemptions += 1

    # ---- HTTP thread ------------------------------------------------------------------
    def render(self) -> str:
        s = self.engine.stats()
        lbl = f'model_name="{self.model_name}"'
        lines: list[str] = []

        def gauge(name: str, help_: str, value: float) -> None:
            lines.extend([f"# HELP {name} {help_}", f"# TYPE {name} gauge", f"{name}{{{lbl}}} {value}"])

        def counter(name: str, help_: str, value: float) -> None:
            lines.extend([f"# HELP {name} {help_}", f"# TYPE {name} counter", f"{name}{{{lbl}}} {value}"])

        gauge("tinyserve:num_requests_running", "Sequences in the running batch.", s["num_running"])
        gauge("tinyserve:num_requests_waiting", "Sequences queued (including preempted ones).", s["num_waiting"])
        gauge("tinyserve:kv_cache_usage_perc", "Fraction of KV cache in use (0-1).", round(s["kv_cache_usage"], 6))
        with self._lock:
            counter("tinyserve:num_preemptions_total", "Sequences preempted because the KV cache was full.", self.preemptions)
            counter("tinyserve:prompt_tokens_total", "Prompt tokens prefilled.", self.prompt_tokens)
            counter("tinyserve:generation_tokens_total", "Tokens generated.", self.generation_tokens)
            lines += ["# HELP tinyserve:request_success_total Finished requests by reason.", "# TYPE tinyserve:request_success_total counter"]
            for reason, n in sorted(self.finished.items()):
                lines.append(f'tinyserve:request_success_total{{{lbl},finished_reason="{reason}"}} {n}')
            for h in (self.ttft, self.itl, self.e2e):
                lines += h.render(lbl)
        return "\n".join(lines) + "\n"


def create_metrics(engine: LLMEngine, model_name: str | None = None) -> TinyServeMetrics:
    return TinyServeMetrics(engine, model_name)
