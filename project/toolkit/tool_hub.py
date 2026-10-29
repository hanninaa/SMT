import json
from dataclasses import dataclass
from typing import Any

from qwen_agent.tools import TOOL_REGISTRY


def _register_all_tools_internal() -> None:
    from .measurement_tool import register_measurement_tool
    from .online_search_tool import register_online_search_tools
    from .pve_measurement_tool import register_pve_measurement_tool
    from .sam2_tool import register_sam2_tool
    from .zoom_in_measurement_tool import register_zoom_in_lesion_tool

    register_sam2_tool()
    register_measurement_tool()
    register_zoom_in_lesion_tool()
    register_pve_measurement_tool()
    register_online_search_tools()


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]


class ToolHub:
    """Unified tool calling interface (Qwen-Agent style).

    Input format:
    {
        "name": "measurement",
        "arguments": {"npz_path": "sam2_outputs.npz", "pixel_spacing": [0.7, 0.7]}
    }
    """

    def __init__(self, auto_register: bool = True) -> None:
        if auto_register:
            _register_all_tools_internal()

    @staticmethod
    def list_tools() -> list[str]:
        return sorted(list(TOOL_REGISTRY.keys()))

    @staticmethod
    def call_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name not in TOOL_REGISTRY:
            return {"ok": False, "error": f"Tool not found: {name}", "available_tools": sorted(TOOL_REGISTRY.keys())}

        tool_cls = TOOL_REGISTRY[name]
        tool_obj = tool_cls()

        try:
            raw_result = tool_obj.call(json.dumps(arguments, ensure_ascii=False))
        except Exception as exc:
            return {"ok": False, "tool": name, "error": str(exc)}

        try:
            parsed = json.loads(raw_result)
            return {"ok": True, "tool": name, "result": parsed}
        except Exception:
            return {"ok": True, "tool": name, "result_text": raw_result}

    def invoke(self, tool_call: dict[str, Any] | ToolCall) -> dict[str, Any]:
        if isinstance(tool_call, ToolCall):
            name = tool_call.name
            arguments = tool_call.arguments
        else:
            name = str(tool_call.get("name", ""))
            arguments = tool_call.get("arguments", {})

        if not isinstance(arguments, dict):
            return {"ok": False, "error": "`arguments` must be a JSON object"}

        return self.call_tool(name=name, arguments=arguments)

    def invoke_many(self, tool_calls: list[dict[str, Any] | ToolCall]) -> list[dict[str, Any]]:
        results = []
        for index, item in enumerate(tool_calls):
            res = self.invoke(item)
            res["index"] = index
            results.append(res)
        return results
