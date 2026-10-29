"""Shared harness for controller-strategy baselines (ReAct / Reflexion / MedAgents).

Every controller holds tools + LLM + data + evaluation FIXED and varies only the
control scaffold. Each controller produces the SAME agent_runs JSONL record shape
as the notebook run (assistant_final_text / tool_trace / final_messages), so its
output plugs straight into evaluate_measurement_comparison.py as another agent.

The record-building helpers (_extract_assistant_text / _extract_tool_trace) and the
per-sample message format are copied verbatim from the archived exploratory
notebook (`archive/notebooks/think_with_images image demo.ipynb`) so runs remain comparable with
the existing Tool_agent_outputs.
"""
from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path
from typing import Any, Iterable, Optional

# New main protocol keeps only the raw candidate/segmentation/measurement tools.
# The old validators/gates are intentionally excluded until quality_gate_v2 is
# redesigned and calibrated; legacy runs that need the old full tool set should
# pass tool_names explicitly.
DEFAULT_TOOLS = [
    "SAM2",
    "measurement",
    "biomedparse",
]

LEGACY_FULL_TOOLS = [
    "SAM2",
    "measurement",
    "biomedparse",
    "zoom_for_measurement",
    "pixel_spacing_validator",
    "roi_plausibility_gate",
    "mask_quality_gate",
]


def _is_openai_format(model: str) -> bool:
    """Non-Qwen VLMs (gpt*, gemini*, claude*, …) need the native OpenAI tools API.

    Qwen models work with qwen-agent's default (Nous text-format) function calling;
    GPT/Gemini do NOT reliably emit tool calls under it (they narrate a "Thought"
    and stop). The `qwenvl_oai_toolfix` + use_raw_api path fixes this — verified in
    test_gpt.ipynb.
    """
    return not model.lower().startswith("qwen")


def default_llm_cfg() -> dict:
    """Model-aware LLM config (remote OpenAI-compatible API).

    Override via env: AGENT_MODEL, AGENT_MODEL_SERVER, AGENT_API_KEY.
    For non-Qwen models, switch to the qwenvl_oai_toolfix adapter + raw OpenAI
    tools API so function calling and multimodal input both work.
    """
    model = os.getenv("AGENT_MODEL", "qwen2.5-vl-7b-instruct")
    cfg = {
        "model": model,
        "model_server": os.getenv("AGENT_MODEL_SERVER", "https://api.openai.com/v1"),
        "api_key": os.getenv("AGENT_API_KEY", ""),
    }
    if _is_openai_format(model):
        cfg["model_type"] = "qwenvl_oai_toolfix"
        gen = {"temperature": 1.0, "use_raw_api": True}
        # GPT uses reasoning_effort (none/low/medium/high/xhigh). Set
        # AGENT_REASONING_EFFORT=default to send NOTHING (model default, e.g.
        # the paper's GPT run). Any explicit value (incl. 'none') is sent as-is.
        eff = os.getenv("AGENT_REASONING_EFFORT", "low")
        if eff and eff.lower() not in {"default", "unset", ""}:
            gen["reasoning_effort"] = eff
        # Gemini uses thinking_config instead (THINKING_LEVEL=minimal).
        tl = os.getenv("THINKING_LEVEL")
        if tl:
            gen.pop("reasoning_effort", None)
            gen["extra_body"] = {"thinking_config": {"thinking_level": tl, "include_thoughts": False}}
        cfg["generate_cfg"] = gen
    else:
        gen = {"max_input_tokens": 128000}
        # DISABLE_THINKING=1 turns off Qwen3 reasoning (to match a paper main run
        # that was evaluated with thinking off, e.g. Qwen3.5-397B).
        if os.getenv("DISABLE_THINKING", "0").lower() in {"1", "true", "yes"}:
            gen["extra_body"] = {"enable_thinking": False}
        cfg["generate_cfg"] = gen
    return cfg


def build_agent(llm_cfg: dict, function_list, system_message: str):
    """Pick the right Assistant class for the model family.

    OpenAI-format models use OAIVisionAssistant (injects tool images as user turns
    and serializes via the toolfix adapter); Qwen uses the plain Assistant.
    """
    from qwen_agent.agents import Assistant
    from toolkit.qwen_agent_bridge import OAIVisionAssistant

    cls = OAIVisionAssistant if llm_cfg.get("model_type") == "qwenvl_oai_toolfix" else Assistant
    return cls(llm=llm_cfg, function_list=function_list, system_message=system_message)


# --- record extraction (verbatim behaviour from the notebook) -----------------

def extract_assistant_text(final_messages: Any) -> str:
    if not isinstance(final_messages, list):
        return ""
    for msg in reversed(final_messages):
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        content = msg.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = [it["text"] for it in content
                     if isinstance(it, dict) and isinstance(it.get("text"), str)]
            if parts:
                return "\n".join(parts)
    return ""


def extract_tool_trace(final_messages: Any) -> list[dict]:
    if not isinstance(final_messages, list):
        return []
    trace: list[dict] = []
    step = 0
    for msg in final_messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role", ""))
        name = msg.get("name")
        is_tool_msg = role in {"function", "tool"} or (
            role == "assistant" and isinstance(name, str) and name)
        if not is_tool_msg:
            continue
        tool_name = str(name) if isinstance(name, str) else "unknown_tool"
        content = msg.get("content")
        args_summary = None
        if isinstance(content, str) and content.strip():
            try:
                payload = json.loads(content)
                if isinstance(payload, dict):
                    keys = sorted(payload.keys())
                    args_summary = {"keys": keys[:20], "num_keys": len(keys)}
                    for k in ("mask_path", "npz_path", "image_path", "pixel_spacing",
                              "bbox_xyxy", "bbox", "consensus_method"):
                        if k in payload:
                            args_summary[k] = payload[k]
                else:
                    args_summary = {"raw": str(payload)[:300]}
            except Exception:
                args_summary = {"raw": content[:300]}
        step += 1
        trace.append({"step": step, "tool": tool_name, "role": role,
                      "args_summary": args_summary})
    return trace


# --- per-sample input messages (same text template as the notebook) -----------

def build_messages_from_baseline(baseline_csv: Path) -> list[dict]:
    msgs: list[dict] = []
    with baseline_csv.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            image_path = str(row.get("png_path", "")).strip()
            if not image_path:
                continue
            try:
                row_sp = float(row.get("row_spacing_mm") or 0.0)
                col_sp = float(row.get("col_spacing_mm") or 0.0)
            except (TypeError, ValueError):
                row_sp = col_sp = 0.0
            text = (
                "Please measure the single largest pulmonary nodule in this CT slice. "
                f"Pixel spacing: row={row_sp:.6f} mm, col={col_sp:.6f} mm. "
                f"The image path is \"{image_path}\"."
            )
            msgs.append({"role": "user",
                         "content": [{"image": image_path}, {"text": text}]})
    return msgs


class BaseController:
    """Interface: run_sample(message) -> final_messages (list of qwen-agent msgs)."""

    name = "base"

    def run_sample(self, message: dict) -> list[dict]:  # noqa: D401
        raise NotImplementedError

    def make_record(self, idx: int, message: dict) -> dict:
        from toolkit.instrumentation import reset_tool_timings, get_tool_timings

        reset_tool_timings()
        t0 = time.perf_counter()
        try:
            final_messages = self.run_sample(message)
            return {
                "sample_index": idx,
                "assistant_final_text": extract_assistant_text(final_messages),
                "tool_trace": extract_tool_trace(final_messages),
                "final_messages": final_messages,
                "controller": self.name,
                "tool_timings": get_tool_timings(),
                "wall_clock_s": round(time.perf_counter() - t0, 4),
                "error": None,
            }
        except Exception as exc:  # noqa: BLE001 — one bad sample must not kill the batch
            return {
                "sample_index": idx,
                "assistant_final_text": "",
                "tool_trace": [],
                "final_messages": None,
                "controller": self.name,
                "tool_timings": get_tool_timings(),
                "wall_clock_s": round(time.perf_counter() - t0, 4),
                "error": f"{type(exc).__name__}: {exc}",
            }
