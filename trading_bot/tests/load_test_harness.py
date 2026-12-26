"""Load-test harness: replays 200 ticking symbols + 50 pipeline updates and verifies latency/CPU/memory budgets."""

from __future__ import annotations

import os
import statistics
import sys
import time
import tracemalloc
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.event_bus import EventBus
from core.utils import now_ist
from execution.pipeline import PipelineItem, PipelineManager
from market_data.incremental_engine import IncrementalMarketEngine


def run_load_test(num_symbols: int = 200, num_rounds: int = 10, pipeline_items: int = 50) -> dict:
    tracemalloc.start()
    bus = EventBus(max_events=5000)
    inc = IncrementalMarketEngine(max_bars=300)
    pipe = PipelineManager(bus, kite_api_key="load_test")

    base_ts = now_ist()
    symbols = [f"SYM{i:03d}" for i in range(num_symbols)]

    # Seed 50 pipeline items
    for i in range(pipeline_items):
        sym = symbols[i]
        pipe.upsert(
            PipelineItem(
                id=f"{sym}-s1_orb-BUY",
                symbol=sym,
                strategy="s1_orb",
                side="BUY",
                product="MIS",
                stage="ACTION",
                reason="Load test item",
                next_step="Open in Kite",
                created_epoch=time.time(),
                updated_epoch=time.time(),
                created_ist="10:00:00",
                updated_ist="10:00:00",
                entry_price=150.0,
                current_price=150.0,
            )
        )

    frame_times_ms = []
    tick_latencies_ms = []
    cpu_start = time.process_time()

    for r in range(num_rounds):
        ts = base_ts + timedelta(seconds=r)
        t_frame0 = time.perf_counter()
        for idx, sym in enumerate(symbols):
            t_t0 = time.perf_counter()
            price = 150.0 + (r * 0.15) + (idx % 7) * 0.05
            inc.on_tick(sym, price, 10_000 + r * 250, ts)
            if idx < pipeline_items:
                pipe.update_live_price(sym, price)
            tick_latencies_ms.append((time.perf_counter() - t_t0) * 1000.0)
        frame_times_ms.append((time.perf_counter() - t_frame0) * 1000.0)

    cpu_sec = time.process_time() - cpu_start
    cur_mem, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    tick_latencies_ms.sort()
    p95_idx = min(len(tick_latencies_ms) - 1, int(0.95 * len(tick_latencies_ms)))
    return {
        "symbols": num_symbols,
        "pipeline_items": pipeline_items,
        "rounds": num_rounds,
        "max_frame_ms": round(max(frame_times_ms), 3),
        "avg_frame_ms": round(statistics.mean(frame_times_ms), 3),
        "p95_tick_latency_ms": round(tick_latencies_ms[p95_idx], 4),
        "cpu_seconds": round(cpu_sec, 4),
        "peak_memory_mb": round(peak_mem / (1024 * 1024), 3),
        "budget_frame_under_50ms": max(frame_times_ms) < 50.0,
        "budget_p95_under_250ms": tick_latencies_ms[p95_idx] < 250.0,
    }


if __name__ == "__main__":
    import json

    print(json.dumps(run_load_test(), indent=2))
