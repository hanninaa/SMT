"""VLM-guided lesion bbox tool — uses Qwen3-VL to semantically locate a lesion.

Outputs `alignment_bbox` (pixel coords) to feed into `auto_bbox_lesion`.
Workflow:
    vlm_bbox_lesion → auto_bbox_lesion (alignment_bbox=...) → SAM2 → measurement
"""
from __future__ import annotations

import base64
import json
import os
import re
from typing import Any

import cv2
from qwen_agent.tools import TOOL_REGISTRY
from qwen_agent.tools.base import BaseToolWithFileAccess, register_tool


_DEFAULT_VLM_ENDPOINT = os.environ.get("VLM_ENDPOINT", "http://localhost:8000/v1")
_DEFAULT_VLM_MODEL = os.environ.get("VLM_MODEL", "qwen3-vl-235b-a22b-instruct")
_DEFAULT_API_KEY = os.environ.get("OPENAI_API_KEY", "EMPTY")


def _image_to_base64(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def _parse_bbox_from_text(text: str, width: int, height: int) -> list[int] | None:
    """Parse bbox from VLM response.

    Handles three formats:
    1. JSON: {"bbox": [x1, y1, x2, y2]} — absolute pixel coords
    2. Qwen grounding format: <|box_start|>(x1,y1),(x2,y2)<|box_end|> — normalized 0-1000
    3. Plain list: [x1, y1, x2, y2]
    """
    # Format 1: JSON with "bbox" key
    json_match = re.search(r'\{[^{}]*"bbox"\s*:\s*\[([^\]]+)\][^{}]*\}', text)
    if json_match:
        try:
            vals = [float(v.strip()) for v in json_match.group(1).split(",")]
            if len(vals) == 4:
                return _coerce_bbox(vals, width, height)
        except (ValueError, TypeError):
            pass

    # Format 2: Qwen grounding <|box_start|>(x1,y1),(x2,y2)<|box_end|>
    box_match = re.search(r'<\|box_start\|>\((\d+),(\d+)\),\((\d+),(\d+)\)<\|box_end\|>', text)
    if box_match:
        try:
            nx1, ny1, nx2, ny2 = [int(box_match.group(i)) for i in range(1, 5)]
            # Qwen grounding uses 0-1000 normalized coords
            x1 = int(round(nx1 / 1000.0 * width))
            y1 = int(round(ny1 / 1000.0 * height))
            x2 = int(round(nx2 / 1000.0 * width))
            y2 = int(round(ny2 / 1000.0 * height))
            return _coerce_bbox([x1, y1, x2, y2], width, height)
        except (ValueError, TypeError):
            pass

    # Format 3: bare array [x1, y1, x2, y2]
    array_match = re.search(r'\[(\s*\d+\s*,\s*\d+\s*,\s*\d+\s*,\s*\d+\s*)\]', text)
    if array_match:
        try:
            vals = [float(v.strip()) for v in array_match.group(1).split(",")]
            if len(vals) == 4:
                return _coerce_bbox(vals, width, height)
        except (ValueError, TypeError):
            pass

    return None


def _coerce_bbox(vals: list[float], width: int, height: int) -> list[int]:
    """Convert to int pixel coords and enforce x1<x2, y1<y2."""
    x1, y1, x2, y2 = [int(round(v)) for v in vals]
    if x2 <= x1:
        x2 = min(width - 1, x1 + 1)
    if y2 <= y1:
        y2 = min(height - 1, y1 + 1)
    x1 = max(0, min(x1, width - 1))
    y1 = max(0, min(y1, height - 1))
    x2 = max(0, min(x2, width - 1))
    y2 = max(0, min(y2, height - 1))
    return [x1, y1, x2, y2]


def _call_vlm_for_bbox(
    image_path: str,
    width: int,
    height: int,
    lesion_description: str,
    vlm_endpoint: str,
    vlm_model: str,
    api_key: str,
) -> tuple[list[int] | None, str]:
    """Call VLM with the image and return (bbox, raw_response_text)."""
    try:
        from openai import OpenAI
    except ImportError:
        return None, "openai package not installed"

    try:
        ext = os.path.splitext(image_path)[1].lower()
        mime = "image/jpeg" if ext in {".jpg", ".jpeg"} else "image/png"
        b64 = _image_to_base64(image_path)
        data_url = f"data:{mime};base64,{b64}"
    except OSError as e:
        return None, f"failed to encode image: {e}"

    desc = lesion_description.strip() if lesion_description.strip() else "the lesion or nodule"
    prompt = (
        f"This is a medical image (size {width}x{height} pixels). "
        f"Locate {desc} and provide its tight bounding box in pixel coordinates. "
        f'Return exactly: {{"bbox": [x1, y1, x2, y2]}} where x1<x2, y1<y2, '
        f"and all values are integers within the image bounds. "
        f"No extra text, just the JSON."
    )

    client = OpenAI(base_url=vlm_endpoint, api_key=api_key)
    try:
        response = client.chat.completions.create(
            model=vlm_model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": data_url}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
            max_tokens=256,
            temperature=0.0,
        )
        raw_text = response.choices[0].message.content or ""
    except Exception as e:
        return None, f"VLM call failed: {e}"

    bbox = _parse_bbox_from_text(raw_text, width, height)
    return bbox, raw_text


@register_tool("vlm_bbox_lesion")
class VLMBBoxLesionTool(BaseToolWithFileAccess):
    description = (
        "Use Qwen3-VL to semantically locate a lesion in a medical image. "
        "Returns alignment_bbox (pixel coords) for use as input to auto_bbox_lesion. "
        "More accurate than pure CV detection when lesion type/location can be described."
    )
    parameters = {
        "type": "object",
        "properties": {
            "image_path": {
                "type": "string",
                "description": "Absolute path to the medical image (PNG/JPG).",
            },
            "lesion_description": {
                "type": "string",
                "description": (
                    "Text description of what to locate, e.g. "
                    "'the pulmonary nodule', 'the ground glass opacity in the right upper lobe'."
                ),
            },
            "vlm_endpoint": {
                "type": "string",
                "description": "OpenAI-compatible endpoint URL. Defaults to VLM_ENDPOINT env var or http://localhost:8000/v1.",
            },
            "vlm_model": {
                "type": "string",
                "description": "Model name to use. Defaults to VLM_MODEL env var or qwen3-vl-235b-a22b-instruct.",
            },
        },
        "required": ["image_path"],
    }

    def call(self, params: str, **kwargs: Any) -> str:
        args = self._verify_json_format_args(params)

        image_path = str(args.get("image_path", "")).strip()
        if not image_path:
            return json.dumps({"error": "`image_path` is required."}, ensure_ascii=False)
        if not os.path.isabs(image_path):
            return json.dumps({"error": f"`image_path` must be absolute: {image_path}"}, ensure_ascii=False)
        if not os.path.exists(image_path):
            return json.dumps({"error": f"image_path not found: {image_path}"}, ensure_ascii=False)

        img = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if img is None:
            return json.dumps({"error": f"failed to read image: {image_path}"}, ensure_ascii=False)
        h, w = img.shape[:2]

        lesion_description = str(args.get("lesion_description", "")).strip()
        vlm_endpoint = str(args.get("vlm_endpoint", _DEFAULT_VLM_ENDPOINT)).strip()
        vlm_model = str(args.get("vlm_model", _DEFAULT_VLM_MODEL)).strip()

        alignment_bbox, raw_response = _call_vlm_for_bbox(
            image_path=image_path,
            width=w,
            height=h,
            lesion_description=lesion_description,
            vlm_endpoint=vlm_endpoint,
            vlm_model=vlm_model,
            api_key=_DEFAULT_API_KEY,
        )

        result: dict[str, Any] = {
            "ok": alignment_bbox is not None,
            "tool": "vlm_bbox_lesion",
            "image_path": image_path,
            "image_shape": [h, w],
            "alignment_bbox": alignment_bbox,
            "vlm_raw_response": raw_response,
        }

        if alignment_bbox is not None:
            result["next_step"] = {
                "tool": "auto_bbox_lesion",
                "args": {
                    "image_path": image_path,
                    "mode": "init",
                    "alignment_bbox": alignment_bbox,
                    "lesion_description": lesion_description or None,
                },
                "note": "Pass alignment_bbox to auto_bbox_lesion to combine VLM hint with CV detection",
            }
        else:
            result["error"] = "VLM did not return a parseable bbox. Check vlm_raw_response."

        return json.dumps(result, ensure_ascii=False)


def register_vlm_bbox_lesion_tool() -> None:
    TOOL_REGISTRY.pop("vlm_bbox_lesion", None)
    register_tool("vlm_bbox_lesion")(VLMBBoxLesionTool)
