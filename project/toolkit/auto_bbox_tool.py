"""STUB — auto_bbox_lesion tool placeholder.

The original `auto_bbox_tool.py` source file was lost (only a compiled
`.pyc` remains in `__pycache__/`). This stub exists purely so that
`toolkit/__init__.py` and `toolkit/qwen_agent_bridge.py` — which both
import from `.auto_bbox_tool` at package-load time — can load and let
the rest of the toolkit (SAM2, biomedparse, measurement, etc.) work.

The parameter schema mirrors the .pyc so the registered tool signature
is stable for future restoration, but every `call()` returns an error
asking the caller to restore the real implementation (or to avoid
selecting this tool for now).
"""
from __future__ import annotations

import json
from typing import Any

from qwen_agent.tools import TOOL_REGISTRY
from qwen_agent.tools.base import BaseTool, register_tool


_STUB_ERROR = (
    "auto_bbox_lesion is currently a stub: its source file was lost and has "
    "not been restored yet. Please use `biomedparse` (text-prompted bbox) or "
    "`vlm_bbox_lesion` (VLM-prompted bbox) to produce a bbox, then feed it "
    "directly to SAM2."
)


@register_tool("auto_bbox_lesion")
class AutoBBoxLesionTool(BaseTool):
    description = (
        "[STUB — source lost] Auto-generate and refine lesion bbox (pixel) for "
        "SAM2/zoom_in_lesion. Currently non-functional: prefer `biomedparse` or "
        "`vlm_bbox_lesion` to obtain a bbox."
    )
    parameters = {
        "type": "object",
        "properties": {
            "image_path": {"type": "string"},
            "mode": {"type": "string", "enum": ["init", "refine"]},
            "previous_bbox": {
                "type": "array",
                "items": {"type": "integer"},
                "minItems": 4,
                "maxItems": 4,
            },
            "mask_npz_path": {"type": "string"},
            "feedback": {
                "type": "string",
                "description": "e.g. too_small, too_large, shift_left/right/up/down, re_detect",
            },
            "alignment_hint": {
                "type": "string",
                "description": "Free-text visual-language alignment hint (e.g. left upper region).",
            },
            "focus_point_xy": {
                "type": "array",
                "items": {"type": "number"},
                "minItems": 2,
                "maxItems": 2,
                "description": "Optional focus point in pixel coordinates [x, y].",
            },
            "focus_point_norm": {
                "type": "array",
                "items": {"type": "number"},
                "minItems": 2,
                "maxItems": 2,
                "description": "Optional focus point in normalized coordinates [x, y] within [0,1].",
            },
            "alignment_bbox": {
                "type": "array",
                "items": {"type": "integer"},
                "minItems": 4,
                "maxItems": 4,
                "description": "Optional rough alignment bbox from model reasoning.",
            },
            "force_new_round": {
                "type": "boolean",
                "description": "Force generate a new bbox in this round instead of only shifting/scaling previous bbox.",
            },
            "quality_signal": {
                "type": "string",
                "description": "Optional quality signal from upstream tools, e.g. sam2_overlay_inaccurate / zoom_overlay_inaccurate / low_mask_quality.",
            },
            "round_index": {"type": "integer"},
            "padding": {"type": "integer"},
            "expansion_ratio": {"type": "number"},
            "max_candidates": {"type": "integer"},
            "prefer_largest": {
                "type": "boolean",
                "description": "When true, prioritize larger lesion candidates in scoring.",
            },
            "return_candidates": {
                "type": "boolean",
                "description": "When true, return all candidate bboxes with a numbered visualization image.",
            },
            "selected_candidate_index": {
                "type": "integer",
                "description": "Index of the candidate to select (from a previous return_candidates call).",
            },
            "candidates": {
                "type": "array",
                "description": "Candidate list from a previous return_candidates call.",
            },
        },
        "required": ["image_path"],
    }

    def call(self, params: str, **kwargs: Any) -> str:
        return json.dumps(
            {"ok": False, "tool": "auto_bbox_lesion", "error": _STUB_ERROR},
            ensure_ascii=False,
        )


def register_auto_bbox_lesion_tool() -> None:
    TOOL_REGISTRY.pop("auto_bbox_lesion", None)
    register_tool("auto_bbox_lesion")(AutoBBoxLesionTool)
