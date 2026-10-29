from .sam2_tool import register_sam2_tool
from .auto_bbox_tool import register_auto_bbox_lesion_tool
from .measurement_tool import register_measurement_tool
from .zoom_in_measurement_tool import register_zoom_in_lesion_tool
from .pve_measurement_tool import register_pve_measurement_tool
from .online_search_tool import register_online_search_tools
from .vlm_bbox_tool import register_vlm_bbox_lesion_tool
from .biomedparse_tool import register_biomedparse_tool
from .tool_hub import ToolHub, ToolCall
from .qwen_agent_bridge import prepare_function_list, build_assistant_with_tools
from .measurement_toolbox_mcp import MeasurementToolboxMCP


def register_all_tools() -> None:
    register_sam2_tool()
    register_auto_bbox_lesion_tool()
    register_vlm_bbox_lesion_tool()
    register_biomedparse_tool()
    register_measurement_tool()
    register_zoom_in_lesion_tool()
    register_pve_measurement_tool()
    register_online_search_tools()
