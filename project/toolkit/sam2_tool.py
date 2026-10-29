import json
import os
import re
from typing import Any

import numpy as np
import requests
from PIL import Image
from qwen_agent.tools import TOOL_REGISTRY
from qwen_agent.tools.base import BaseTool, register_tool


SAM2_BASE_URL = os.getenv("SAM2_BASE_URL", "http://127.0.0.1:6060")

_FENCED_BLOCK_RE = re.compile(r"```(?:json|python)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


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
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return text[start:]


def _repair_tool_args_text(params: str) -> str:
    text = params.strip()
    fenced = _FENCED_BLOCK_RE.search(text)
    if fenced:
        text = fenced.group(1).strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in {"'", '"'}:
        try:
            decoded = json.loads(text)
        except Exception:
            decoded = None
        if isinstance(decoded, str):
            text = decoded.strip()
    text = _extract_balanced_json_object(text)
    return re.sub(r",\s*([}\]])", r"\1", text)


def _parse_args_with_repair(tool: BaseTool, params: str) -> dict[str, Any]:
    try:
        args = tool._verify_json_format_args(params)
    except Exception:
        args = tool._verify_json_format_args(_repair_tool_args_text(params))
    if isinstance(args, str):
        args = tool._verify_json_format_args(_repair_tool_args_text(args))
    if not isinstance(args, dict):
        raise ValueError("SAM2 parameters must decode to a JSON object.")
    return args


def _safe_npz_summary(npz_path: str) -> dict[str, Any]:
    try:
        arrs = np.load(npz_path)
        return {
            key: {"shape": list(arrs[key].shape), "dtype": str(arrs[key].dtype)}
            for key in arrs.files
        }
    except Exception as exc:
        return {"parse_error": str(exc)}


def _build_mask_overlay(image_path: str, npz_path: str, overlay_path: str, alpha: float = 0.35) -> dict[str, Any]:
    arrs = np.load(npz_path)
    if "masks" not in arrs.files:
        raise ValueError("`masks` not found in npz")

    masks = arrs["masks"]
    scores = arrs["scores"] if "scores" in arrs.files else None

    if masks.ndim == 3:
        if scores is not None and len(scores) == masks.shape[0]:
            best_idx = int(np.argmax(scores))
        else:
            best_idx = 0
        mask = masks[best_idx]
    elif masks.ndim == 2:
        best_idx = 0
        mask = masks
    else:
        raise ValueError(f"Unsupported masks ndim: {masks.ndim}")

    image_np = np.array(Image.open(image_path).convert("RGB"))
    mask_bin = (mask > 0).astype(np.uint8)

    if mask_bin.shape != image_np.shape[:2]:
        mask_bin = np.array(
            Image.fromarray(mask_bin * 255).resize((image_np.shape[1], image_np.shape[0]), Image.NEAREST)
        )
        mask_bin = (mask_bin > 0).astype(np.uint8)

    overlay = image_np.copy()
    overlay[mask_bin == 1] = [255, 0, 0]
    blended = (image_np * (1 - alpha) + overlay * alpha).astype(np.uint8)
    Image.fromarray(blended).save(overlay_path)

    return {
        "overlay_path": overlay_path,
        "selected_index": int(best_idx),
        "foreground_pixels": int(mask_bin.sum()),
    }


@register_tool("SAM2")
class SAM2Tool(BaseTool):
    description = """
ROI-conditioned lesion segmenter that returns mask candidates for a provided lesion-centered bbox.
"""
    parameters = {
        "type": "object",
        "properties": {
            "image_path": {"type": "string"},
            "bbox": {
                "type": "array",
                "items": {"type": "integer"},
                "minItems": 4,
                "maxItems": 4,
            },
            "return_image": {"type": "boolean"},
            "save_npz_path": {"type": "string"},
        },
        "required": ["image_path", "bbox"],
    }

    def call(self, params: str, **kwargs: Any) -> str:
        args = _parse_args_with_repair(self, params)
        image_path = args.get("image_path")
        if not image_path:
            return json.dumps(
                {"error": "`image_path` is required and must come from user input."},
                ensure_ascii=False,
            )

        image_path = str(image_path)
        if not os.path.isabs(image_path):
            return json.dumps(
                {"error": f"`image_path` must be an absolute path: {image_path}"},
                ensure_ascii=False,
            )

        if not os.path.exists(image_path):
            return json.dumps({"error": f"image_path not found: {image_path}"}, ensure_ascii=False)

        payload = {
            "image_path": image_path,
            "bbox": args["bbox"],
            "return_image": bool(args.get("return_image", True)),
        }
        try:
            response = requests.post(f"{SAM2_BASE_URL}/segment", json=payload, timeout=60)
        except requests.RequestException as exc:
            return json.dumps(
                {
                    "ok": False,
                    "error": "SAM2 request error",
                    "base_url": SAM2_BASE_URL,
                    "detail": str(exc),
                },
                ensure_ascii=False,
            )
        if response.status_code != 200:
            return json.dumps(
                {
                    "error": "SAM2 request failed",
                    "status_code": response.status_code,
                    "text": response.text[:500],
                },
                ensure_ascii=False,
            )

        save_npz_path = args.get("save_npz_path", "sam2_outputs.npz")
        save_npz_abs = os.path.abspath(save_npz_path)
        save_npz_dir = os.path.dirname(save_npz_abs)
        if save_npz_dir:
            os.makedirs(save_npz_dir, exist_ok=True)

        with open(save_npz_path, "wb") as file_obj:
            file_obj.write(response.content)

        base_name = os.path.splitext(os.path.basename(save_npz_path))[0]
        overlay_path = os.path.abspath(os.path.join(os.path.dirname(save_npz_abs), f"{base_name}_overlay.png"))
        visualization = None
        try:
            visualization = _build_mask_overlay(image_path=image_path, npz_path=save_npz_path, overlay_path=overlay_path)
        except Exception as exc:
            visualization = {"overlay_error": str(exc)}

        return json.dumps(
            {
                "ok": True,
                "status_code": response.status_code,
                "content_type": response.headers.get("content-type"),
                "npz_path": save_npz_path,
                "arrays": _safe_npz_summary(save_npz_path),
                "visualization": visualization,
                "image": visualization.get("overlay_path") if isinstance(visualization, dict) else None,
            },
            ensure_ascii=False,
        )


def register_sam2_tool() -> None:
    TOOL_REGISTRY.pop("SAM2", None)
    register_tool("SAM2")(SAM2Tool)
