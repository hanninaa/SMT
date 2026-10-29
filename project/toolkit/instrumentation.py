"""Lightweight, thread-safe timing for tool calls (W3 computational-overhead study).

The API provider billing log covers only the controller LLM calls; it does NOT cover
tool inference (SAM2 / BiomedParse / gates), which run on separate services.
This module times each tool `.call()` locally so the overhead table can report
per-tool latency alongside the LLM token/cost numbers from the billing export.

Usage:
    from toolkit.instrumentation import install_tool_timing, reset_tool_timings, get_tool_timings
    install_tool_timing()            # once, after tools are registered (idempotent)
    reset_tool_timings()             # at the start of each sample
    final_messages = run_sample(...)
    timings = get_tool_timings()     # [{"tool": "SAM2", "elapsed_s": 1.23}, ...]

Timings are stored per-thread, so this is safe under the ThreadPoolExecutor
workers in run_controller_batch.py (each worker runs its tools synchronously).
"""
from __future__ import annotations

import threading
import time
from typing import Any

_local = threading.local()
_PATCHED = False
_PATCH_LOCK = threading.Lock()


def _store() -> list[dict[str, Any]]:
    store = getattr(_local, "tool_timings", None)
    if store is None:
        store = []
        _local.tool_timings = store
    return store


def reset_tool_timings() -> None:
    """Clear the current thread's timing buffer (call at the start of a sample)."""
    _local.tool_timings = []


def get_tool_timings() -> list[dict[str, Any]]:
    """Return a copy of the current thread's recorded tool timings, in call order."""
    return list(getattr(_local, "tool_timings", []))


def install_tool_timing() -> None:
    """Monkey-patch every registered tool's `call` to record its wall-clock time.

    Each tool subclass overrides `call`, so we wrap per-class rather than the
    BaseTool base method. Idempotent and safe to call repeatedly.
    """
    global _PATCHED
    with _PATCH_LOCK:
        from qwen_agent.tools import TOOL_REGISTRY

        for name, cls in list(TOOL_REGISTRY.items()):
            if getattr(cls, "_timing_wrapped", False):
                continue
            orig_call = cls.call

            def _make_timed(orig: Any, tool_name: str):
                def timed_call(self, params, **kwargs):
                    t0 = time.perf_counter()
                    try:
                        return orig(self, params, **kwargs)
                    finally:
                        _store().append({
                            "tool": getattr(self, "name", None) or tool_name,
                            "elapsed_s": round(time.perf_counter() - t0, 4),
                        })
                return timed_call

            cls.call = _make_timed(orig_call, name)
            cls._timing_wrapped = True
        _PATCHED = True
