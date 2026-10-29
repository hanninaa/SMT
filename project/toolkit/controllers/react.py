"""ReAct controller baseline (Yao et al. 2022), adapted to our tool suite.

Defining mechanism: interleave Thought -> Action (one tool call) -> Observation
in a loop until a final answer, with NO planning, reflection, gate-orchestration
rules, or multi-agent structure. qwen-agent's Assistant already runs this loop
natively; the ReAct baseline is therefore MMCaliper's exact tool set + LLM under a
minimal ReAct system prompt (i.e. we strip the elaborate stopping/reasoning
scaffolding of analysis_prompt_B). Any gap vs MMCaliper is attributable to the
control scaffold, not the tools.
"""
from __future__ import annotations

import time
from typing import Iterable, Optional

from toolkit.qwen_agent_bridge import prepare_function_list
from toolkit.controllers.base import BaseController, DEFAULT_TOOLS, default_llm_cfg, build_agent

# Provider-side transient errors worth retrying (rate limit / upstream saturation).
_TRANSIENT_MARKERS = (
    "api_limit", "负载已饱和", "rate limit", "rate_limit", "429",
    "503", "overloaded", "please try again", "稍后再试", "timeout", "timed out",
)


def _is_transient(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(m.lower() in msg for m in _TRANSIENT_MARKERS)

REACT_SYSTEM_PROMPT = """You are a radiological measurement agent. Your task: measure the diameter (in millimetres) of the single largest pulmonary nodule in the given chest CT slice, using the available tools.

Follow the ReAct pattern strictly:
- Thought: briefly reason about what to do next.
- Action: take exactly one step by calling one tool.
- Observation: read the tool result.
Repeat Thought -> Action -> Observation until you can report a final answer.

You have tools for lesion localization, segmentation, and diameter measurement. Decide yourself which to call and in what order. You do not have access to any ground-truth measurement; reason only from the image and tool outputs.

When you have a reliable measurement, report the final diameter in mm (and the pixel-space value). If you cannot establish a reliable measurement, explicitly write that you decline to report a diameter rather than guessing."""


class ReActController(BaseController):
    name = "react"

    def __init__(self, llm_cfg: Optional[dict] = None,
                 tool_names: Optional[Iterable[str]] = None,
                 system_prompt: str = REACT_SYSTEM_PROMPT):
        self.llm_cfg = llm_cfg or default_llm_cfg()
        self.tool_names = list(tool_names) if tool_names is not None else list(DEFAULT_TOOLS)
        function_list = prepare_function_list(self.tool_names)
        self.agent = build_agent(self.llm_cfg, function_list, system_prompt)

    def run_sample(self, message: dict) -> list[dict]:
        final_messages: list[dict] = []
        for ret in self.agent.run([message]):
            final_messages = ret
        return final_messages
