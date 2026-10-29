from __future__ import annotations

import copy
import importlib
import ast
import json
import os
import re
from typing import Iterable, Iterator, List, Literal, Union, Dict

from qwen_agent.agents import Assistant
from qwen_agent.agents.fncall_agent import FnCallAgent
from qwen_agent.llm.base import register_llm
from qwen_agent.llm.qwenvl_oai import QwenVLChatAtOAI
from qwen_agent.llm.schema import ASSISTANT, FUNCTION, ContentItem, Message
from qwen_agent.tools import TOOL_REGISTRY
from qwen_agent.tools.base import BaseTool, register_tool

MAX_LLM_CALL_PER_RUN = 10


@register_llm("qwenvl_oai_toolfix")
class QwenVLChatAtOAIToolFix(QwenVLChatAtOAI):
    """QwenVL OAI adapter with OpenAI-native tool result serialization.

    The upstream qwen-agent converter emits tool result messages with an `id`
    field. OpenAI-compatible Chat Completions APIs require `tool_call_id`
    instead, otherwise the second LLM turn fails with:
    "messages with role 'tool' must have a 'tool_call_id'".
    """

    @staticmethod
    def _tool_content_to_text(content):
        if isinstance(content, list):
            return "".join(
                item.get("text", "") if isinstance(item, dict) else str(item)
                for item in content
            )
        return content or ""

    @staticmethod
    def _conv_qwen_agent_messages_to_oai(messages: List[Union[Message, Dict]]):
        new_messages = []
        for msg in messages:
            if msg["role"] == ASSISTANT:
                if new_messages[-1]["role"] != ASSISTANT:
                    new_messages.append({"role": ASSISTANT})
                if msg.get("content"):
                    new_messages[-1]["content"] = msg["content"]
                if msg.get("reasoning_content"):
                    new_messages[-1]["reasoning_content"] = msg["reasoning_content"]
                if msg.get("function_call"):
                    if not new_messages[-1].get("tool_calls"):
                        new_messages[-1]["tool_calls"] = []
                    new_messages[-1]["tool_calls"].append(
                        {
                            "id": msg.get("extra", {}).get("function_id", "1"),
                            "type": "function",
                            "function": {
                                "name": msg["function_call"]["name"],
                                "arguments": msg["function_call"]["arguments"],
                            },
                        }
                    )
            elif msg["role"] == FUNCTION:
                new_messages.append(
                    {
                        "role": "tool",
                        "content": QwenVLChatAtOAIToolFix._tool_content_to_text(msg.get("content")),
                        "tool_call_id": msg.get("extra", {}).get("function_id", "1"),
                    }
                )
            else:
                new_messages.append(msg)
        return new_messages

# ---------------------------------------------------------------------------
# GPT-4o image injection
# ---------------------------------------------------------------------------

_IMAGE_KEYS = ("image", "overlay_path", "zoomed_image_path", "zoomed_overlay_path", "measurement_overlay_path")


def _collect_image_paths(payload: dict) -> list[str]:
    """Recursively collect image file paths from a tool result payload."""
    paths = []
    if not isinstance(payload, dict):
        return paths
    for key in _IMAGE_KEYS:
        val = payload.get(key)
        if isinstance(val, str) and val.strip() and os.path.exists(val):
            paths.append(val)
    visualization = payload.get("visualization")
    if isinstance(visualization, dict):
        val = visualization.get("overlay_path")
        if isinstance(val, str) and val.strip() and os.path.exists(val):
            paths.append(val)
    return paths


class OAIVisionAssistant(Assistant):
    """Assistant subclass that injects tool-returned images into the message loop.

    Tool overlay images are appended as user messages between the tool result
    and the next LLM turn. Images are stored as `ContentItem(image=path)`; the
    `qwenvl_oai_toolfix` adapter converts the local path into a base64 data URL when
    serializing for the OpenAI API.
    """

    def _run(
        self,
        messages: List[Message],
        lang: Literal["en", "zh"] = "en",
        knowledge: str = "",
        **kwargs,
    ) -> Iterator[List[Message]]:
        new_messages = self._prepend_knowledge_prompt(
            messages=messages, lang=lang, knowledge=knowledge, **kwargs
        )
        return self._run_with_injection(messages=new_messages, lang=lang, **kwargs)

    def _run_with_injection(
        self,
        messages: List[Message],
        lang: Literal["en", "zh"] = "en",
        **kwargs,
    ) -> Iterator[List[Message]]:
        messages = copy.deepcopy(messages)
        num_llm_calls_available = MAX_LLM_CALL_PER_RUN
        response: List[Message] = []
        consecutive_text_turns = 0

        while num_llm_calls_available > 0:
            num_llm_calls_available -= 1

            extra_generate_cfg = {"lang": lang}
            if kwargs.get("seed") is not None:
                extra_generate_cfg["seed"] = kwargs["seed"]

            output_stream = self._call_llm(
                messages=messages,
                functions=[func.function for func in self.function_map.values()],
                extra_generate_cfg=extra_generate_cfg,
            )
            output: List[Message] = []
            for output in output_stream:
                if output:
                    yield response + output

            if not output:
                break

            response.extend(output)
            messages.extend(output)
            used_any_tool = False
            pending_image_injections: list[Message] = []
            fallback_tool_call_index = 0

            for out in output:
                use_tool, tool_name, tool_args, _ = self._detect_tool(out)
                if not use_tool:
                    continue

                tool_call_id = out.extra.get("function_id") if out.extra else None
                if not tool_call_id:
                    fallback_tool_call_index += 1
                    tool_call_id = f"call_local_{fallback_tool_call_index}"
                    out.extra = dict(out.extra or {})
                    out.extra["function_id"] = tool_call_id

                tool_result = self._call_tool(tool_name, tool_args, messages=messages, **kwargs)
                fn_msg = Message(
                    role=FUNCTION,
                    name=tool_name,
                    content=tool_result,
                    extra={"function_id": tool_call_id},
                )
                messages.append(fn_msg)
                response.append(fn_msg)
                yield response
                used_any_tool = True

                # Collect tool-returned images, but do not inject them until
                # all tool_calls from this assistant turn have matching tool
                # responses. OpenAI requires the tool response block to be
                # contiguous immediately after the assistant tool_calls.
                try:
                    payload = json.loads(tool_result) if isinstance(tool_result, str) else {}
                except Exception:
                    payload = {}
                if isinstance(payload, dict):
                    for img_path in _collect_image_paths(payload):
                        inject_msg = Message(
                            role="user",
                            content=[
                                ContentItem(image=img_path),
                                ContentItem(text=f"[Overlay image from tool: {tool_name}]"),
                            ],
                        )
                        pending_image_injections.append(inject_msg)

            for inject_msg in pending_image_injections:
                messages.append(inject_msg)
                response.append(inject_msg)
                yield response

            if not used_any_tool:
                consecutive_text_turns += 1
                if consecutive_text_turns >= 2:
                    break
            else:
                consecutive_text_turns = 0

        yield response


_MCP_TOOL_NAMES = [
    "roi_plausibility_gate",
    "pixel_spacing_validator",
    "mask_quality_gate",
    "multi_method_consensus",
    "measurement_prepare_mask",
    "measurement_extract_boundary",
    "measurement_longest_chord",
    "measurement_render_overlay",
    "measurement_run_feret",
    "pve_extract_contour",
    "pve_refine_contour",
    "pve_smooth_contour",
    "pve_max_chord",
    "pve_run_full_measurement",
]


_SIMPLE_ARITH_RE = re.compile(r"(?<![\w.])[-+]?\d+(?:\s*[+-]\s*\(?[-+]?\d+\)?)+(?![\w.])")
_FENCED_BLOCK_RE = re.compile(r"```(?:json|python)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def _eval_simple_int_expr(match: re.Match[str]) -> str:
    expr = match.group(0)
    if not re.fullmatch(r"[\d\s+\-()]+", expr):
        return expr
    try:
        value = eval(expr, {"__builtins__": {}}, {})
    except Exception:
        return expr
    if isinstance(value, int):
        return str(value)
    return expr


def _extract_balanced_json_object(text: str) -> str:
    start = text.find("{")
    if start < 0:
        return text

    in_string = False
    quote = ""
    escaped = False
    depth = 0
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == quote:
                in_string = False
            continue

        if ch in {"\"", "'"}:
            in_string = True
            quote = ch
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return text[start:]


def _json_or_python_obj_to_json_text(text: str) -> str:
    try:
        obj = json.loads(text)
    except Exception:
        obj = None
    if isinstance(obj, dict):
        return json.dumps(obj, ensure_ascii=False)

    try:
        obj = ast.literal_eval(text)
    except Exception:
        obj = None
    if isinstance(obj, dict):
        return json.dumps(obj, ensure_ascii=False)

    return text


def _repair_tool_args_text(params: str) -> str:
    text = params.strip()
    fenced = _FENCED_BLOCK_RE.search(text)
    if fenced:
        text = fenced.group(1).strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in {'"', "'"}:
        try:
            decoded = json.loads(text)
        except Exception:
            decoded = None
        if isinstance(decoded, str):
            text = decoded.strip()
    text = _extract_balanced_json_object(text)
    text = _SIMPLE_ARITH_RE.sub(_eval_simple_int_expr, text)
    text = re.sub(r",\s*([}\]])", r"\1", text)
    return _json_or_python_obj_to_json_text(text)


def _parse_tool_args_with_repair(tool: BaseTool, params: Union[str, dict]) -> dict:
    try:
        args = tool._verify_json_format_args(params)
    except Exception:
        if not isinstance(params, str):
            if isinstance(params, dict):
                args = tool._verify_json_format_args(_clean_optional_tool_args(params))
            else:
                raise
        else:
            repaired = _repair_tool_args_text(params)
            try:
                decoded = json.loads(repaired)
            except Exception:
                decoded = None
            if isinstance(decoded, dict):
                repaired = json.dumps(_clean_optional_tool_args(decoded), ensure_ascii=False)
            args = tool._verify_json_format_args(repaired)

    if isinstance(args, str):
        repaired = _repair_tool_args_text(args)
        try:
            decoded = json.loads(repaired)
        except Exception:
            decoded = None
        if isinstance(decoded, dict):
            repaired = json.dumps(_clean_optional_tool_args(decoded), ensure_ascii=False)
        args = tool._verify_json_format_args(repaired)
    if not isinstance(args, dict):
        raise ValueError("Tool parameters must decode to a JSON object.")
    return args


def _clean_optional_tool_args(args: dict) -> dict:
    cleaned = dict(args)
    for key, value in list(cleaned.items()):
        if value == [] or value == "" or value == "null":
            cleaned[key] = None
    return cleaned


def _register_measurement_toolbox_tools_internal() -> None:
    from .measurement_toolbox_mcp import MeasurementToolboxMCP

    toolbox = MeasurementToolboxMCP()

    for tool_spec in toolbox.list_tools():
        tool_name = str(tool_spec["name"])
        tool_description = str(tool_spec.get("description", ""))
        tool_parameters = tool_spec.get("parameters", {})

        TOOL_REGISTRY.pop(tool_name, None)

        def _call(self, params: str, _tool_name: str = tool_name, _toolbox: MeasurementToolboxMCP = toolbox, **kwargs):
            args = _parse_tool_args_with_repair(self, params)
            args = _clean_optional_tool_args(args)
            result = _toolbox.invoke(_tool_name, args)
            return json.dumps(result, ensure_ascii=False)

        class_name = "".join(part.title() for part in tool_name.split("_")) + "MCPTool"
        dynamic_cls = type(
            class_name,
            (BaseTool,),
            {
                "description": tool_description,
                "parameters": tool_parameters,
                "call": _call,
            },
        )
        register_tool(tool_name)(dynamic_cls)


def _register_all_tools_internal() -> None:
    for tool_name in [
        "SAM2",
        "auto_bbox_lesion",
        "vlm_bbox_lesion",
        "biomedparse",
        "measurement",
        "zoom_for_review",
        "zoom_for_measurement",
        "pve_measurement",
        "Online Search",
        *_MCP_TOOL_NAMES,
    ]:
        TOOL_REGISTRY.pop(tool_name, None)

    from . import auto_bbox_tool, biomedparse_tool, measurement_tool, online_search_tool, pve_measurement_tool, sam2_tool, vlm_bbox_tool, zoom_in_measurement_tool

    # Pop again: the imports above may have re-registered tools via @register_tool decorators
    for tool_name in [
        "SAM2",
        "auto_bbox_lesion",
        "vlm_bbox_lesion",
        "biomedparse",
        "measurement",
        "zoom_for_review",
        "zoom_for_measurement",
        "pve_measurement",
        "Online Search",
        *_MCP_TOOL_NAMES,
    ]:
        TOOL_REGISTRY.pop(tool_name, None)

    sam2_tool = importlib.reload(sam2_tool)
    auto_bbox_tool = importlib.reload(auto_bbox_tool)
    vlm_bbox_tool = importlib.reload(vlm_bbox_tool)
    biomedparse_tool = importlib.reload(biomedparse_tool)
    measurement_tool = importlib.reload(measurement_tool)
    zoom_in_measurement_tool = importlib.reload(zoom_in_measurement_tool)
    pve_measurement_tool = importlib.reload(pve_measurement_tool)
    online_search_tool = importlib.reload(online_search_tool)

    sam2_tool.register_sam2_tool()
    auto_bbox_tool.register_auto_bbox_lesion_tool()
    vlm_bbox_tool.register_vlm_bbox_lesion_tool()
    biomedparse_tool.register_biomedparse_tool()
    measurement_tool.register_measurement_tool()
    zoom_in_measurement_tool.register_zoom_in_lesion_tool()
    pve_measurement_tool.register_pve_measurement_tool()
    online_search_tool.register_online_search_tools()
    _register_measurement_toolbox_tools_internal()


_TOOL_ALIASES = {
    "online_search": "Online Search",
    "online search": "Online Search",
    "sam2": "SAM2",
    "auto_bbox_lesion": "auto_bbox_lesion",
    "auto bbox lesion": "auto_bbox_lesion",
    "auto_bbox": "auto_bbox_lesion",
    "auto bbox": "auto_bbox_lesion",
    "bbox_generator": "auto_bbox_lesion",
    "bbox generator": "auto_bbox_lesion",
    "vlm_bbox_lesion": "vlm_bbox_lesion",
    "vlm bbox lesion": "vlm_bbox_lesion",
    "vlm_bbox": "vlm_bbox_lesion",
    "vlm bbox": "vlm_bbox_lesion",
    "roi_plausibility_gate": "roi_plausibility_gate",
    "roi_plausible_gate": "roi_plausibility_gate",
    "roi_gate": "roi_plausibility_gate",
    "biomedparse": "biomedparse",
    "biomed_parse": "biomedparse",
    "biomed parse": "biomedparse",
    "zoom_for_review": "zoom_for_review",
    "zoom for review": "zoom_for_review",
    "zoom_for_measurement": "zoom_for_measurement",
    "zoom for measurement": "zoom_for_measurement",
    "measurement": "measurement",
    "pve_measurement": "pve_measurement",
    "pve measurement": "pve_measurement",
    "pixel_spacing_validator": "pixel_spacing_validator",
    "pixel spacing validator": "pixel_spacing_validator",
    "mask_quality_gate": "mask_quality_gate",
    "mask quality gate": "mask_quality_gate",
    "multi_method_consensus": "multi_method_consensus",
    "multi method consensus": "multi_method_consensus",
    "measurement_prepare_mask": "measurement_prepare_mask",
    "measurement prepare mask": "measurement_prepare_mask",
    "measurement_extract_boundary": "measurement_extract_boundary",
    "measurement extract boundary": "measurement_extract_boundary",
    "measurement_longest_chord": "measurement_longest_chord",
    "measurement longest chord": "measurement_longest_chord",
    "measurement_render_overlay": "measurement_render_overlay",
    "measurement render overlay": "measurement_render_overlay",
    "measurement_run_feret": "measurement_run_feret",
    "measurement run feret": "measurement_run_feret",
    "pve_extract_contour": "pve_extract_contour",
    "pve extract contour": "pve_extract_contour",
    "pve_refine_contour": "pve_refine_contour",
    "pve refine contour": "pve_refine_contour",
    "pve_smooth_contour": "pve_smooth_contour",
    "pve smooth contour": "pve_smooth_contour",
    "pve_max_chord": "pve_max_chord",
    "pve max chord": "pve_max_chord",
    "pve_run_full_measurement": "pve_run_full_measurement",
    "pve run full measurement": "pve_run_full_measurement",
}


def _normalize_name(name: str) -> str:
    cleaned = (name or "").strip()
    lowered = cleaned.lower()
    return _TOOL_ALIASES.get(lowered, cleaned)


def prepare_function_list(tool_names: Iterable[str]) -> list[str]:
    """Register toolkit tools and return validated function_list for Qwen-Agent.

    Example:
        tools = prepare_function_list(["SAM2", "measurement", "Online Search"])
    """
    _register_all_tools_internal()

    # Arm per-tool wall-clock timing for the overhead study (idempotent).
    from toolkit.instrumentation import install_tool_timing
    install_tool_timing()

    resolved = [_normalize_name(name) for name in tool_names]
    missing = [name for name in resolved if name not in TOOL_REGISTRY]
    if missing:
        supported = {
            "SAM2",
            "auto_bbox_lesion",
            "vlm_bbox_lesion",
            "biomedparse",
            "measurement",
            "zoom_for_review",
            "zoom_for_measurement",
            "pve_measurement",
            "Online Search",
            *_MCP_TOOL_NAMES,
        }
        raise ValueError(
            f"Unknown tools: {missing}. Available tools include: "
            f"{sorted([k for k in TOOL_REGISTRY.keys() if k in supported])}"
        )
    return resolved


def build_assistant_with_tools(
    llm_cfg: dict,
    tool_names: Iterable[str],
    system_message: str,
) -> Assistant:
    """Build Assistant after registering and validating desired tools."""
    function_list = prepare_function_list(tool_names)
    return Assistant(llm=llm_cfg, function_list=function_list, system_message=system_message)
