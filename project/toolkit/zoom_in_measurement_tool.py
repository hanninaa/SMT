import json
import os
import uuid
from typing import Any

import cv2
import numpy as np
from PIL import Image
from qwen_agent.tools import TOOL_REGISTRY
from qwen_agent.tools.base import BaseToolWithFileAccess, register_tool


def _load_mask(npz_path: str, mask_index: int = -1):
    arrs = np.load(npz_path)
    masks = arrs["masks"]
    scores = arrs["scores"] if "scores" in arrs.files else None

    if masks.ndim == 2:
        return masks, 0

    if mask_index < 0:
        if scores is not None and len(scores) == masks.shape[0]:
            idx = int(np.argmax(scores))
        else:
            idx = 0
    else:
        idx = mask_index
    return masks[idx], idx


def _adaptive_scale(area: int) -> float:
    if area < 50 * 50:
        return 4.0
    if area < 120 * 120:
        return 3.0
    if area < 250 * 250:
        return 2.0
    return 1.0


def _zoom_crop(image_np: np.ndarray, x1: int, y1: int, x2: int, y2: int,
               padding: int, scale: float) -> tuple:
    """Crop, pad, enforce min size, upscale. Returns (roi_up, x1, y1, x2, y2, scale)."""
    height, width = image_np.shape[:2]
    x1 = max(0, x1 - padding)
    x2 = min(width, x2 + padding)
    y1 = max(0, y1 - padding)
    y2 = min(height, y2 + padding)

    min_size = 32
    if (x2 - x1) < min_size:
        pad = (min_size - (x2 - x1)) // 2
        x1, x2 = max(0, x1 - pad), min(width, x2 + pad)
    if (y2 - y1) < min_size:
        pad = (min_size - (y2 - y1)) // 2
        y1, y2 = max(0, y1 - pad), min(height, y2 + pad)

    roi = image_np[y1:y2, x1:x2]
    roi_h, roi_w = y2 - y1, x2 - x1
    if scale <= 0:
        scale = _adaptive_scale(roi_h * roi_w)
    scale = max(1.0, min(scale, 4.0))

    roi_up = Image.fromarray(roi).resize((int(roi_w * scale), int(roi_h * scale)), Image.BICUBIC)
    return roi_up, x1, y1, x2, y2, scale


def _validate_npz(mask_npz_path: str) -> str | None:
    """Return error string if invalid, else None."""
    if not mask_npz_path.endswith(".npz"):
        return f"mask_npz_path must be a .npz file, got: {mask_npz_path!r}."
    if not os.path.exists(mask_npz_path):
        return f"mask_npz_path not found: {mask_npz_path!r}. Pass a .npz mask file, not a PNG."
    return None


def _component_count(mask_bin: np.ndarray) -> int:
    num_labels, _ = cv2.connectedComponents(mask_bin.astype(np.uint8))
    return max(0, int(num_labels) - 1)


@register_tool("zoom_for_review")
class ZoomForReviewTool(BaseToolWithFileAccess):
    description = "Local zoom tool for visual review of a candidate ROI before committing to segmentation or measurement."
    parameters = {
        "type": "object",
        "properties": {
            "image_path": {"type": "string"},
            "bbox_xyxy": {
                "type": "array",
                "items": {"type": "number"},
                "minItems": 4,
                "maxItems": 4,
                "description": "[x1, y1, x2, y2] candidate region to inspect.",
            },
            "scale": {"type": "number"},
            "padding": {"type": "integer"},
            "pixel_spacing": {
                "type": "array",
                "items": {"type": "number"},
                "minItems": 2,
                "maxItems": 2,
            },
        },
        "required": ["image_path", "bbox_xyxy", "pixel_spacing"],
    }

    def call(self, params: str, **kwargs: Any) -> str:
        args = self._verify_json_format_args(params)
        image_path = args["image_path"]
        bbox_xyxy = args["bbox_xyxy"]
        row_spacing, col_spacing = map(float, args["pixel_spacing"])
        padding = int(args.get("padding", 20))

        image_np = np.array(Image.open(image_path).convert("RGB"))
        x1, y1, x2, y2 = (int(v) for v in bbox_xyxy)
        roi_up, x1, y1, x2, y2, scale = _zoom_crop(
            image_np, x1, y1, x2, y2, padding, float(args.get("scale", 0))
        )

        work_dir = getattr(self, "work_dir", "./workdir")
        os.makedirs(work_dir, exist_ok=True)
        out_path = os.path.abspath(os.path.join(work_dir, f"{uuid.uuid4()}_review.png"))
        roi_up.save(out_path)

        roi_h, roi_w = y2 - y1, x2 - x1
        return json.dumps({
            "zoomed_image": out_path,
            "bbox_xyxy": [x1, y1, x2, y2],
            "roi_shape": [roi_h, roi_w],
            "zoomed_shape": [int(roi_h * scale), int(roi_w * scale)],
            "scale": float(scale),
            "original_pixel_spacing": [row_spacing, col_spacing],
            "image": out_path,
        }, ensure_ascii=False)


@register_tool("zoom_for_measurement")
class ZoomForMeasurementTool(BaseToolWithFileAccess):
    description = (
        "Local zoom tool for measurement refinement on an already usable lesion mask. "
        "Returns a measurement-ready zoomed mask and updated pixel spacing for the same lesion mask. "
        "It is not intended for re-segmentation or candidate relocalization."
    )
    parameters = {
        "type": "object",
        "properties": {
            "image_path": {"type": "string"},
            "mask_npz_path": {
                "type": "string",
                "description": "Segmentation mask .npz file (from SAM2 or biomedparse).",
            },
            "mask_index": {"type": "integer"},
            "scale": {"type": "number"},
            "padding": {"type": "integer"},
            "pixel_spacing": {
                "type": "array",
                "items": {"type": "number"},
                "minItems": 2,
                "maxItems": 2,
            },
        },
        "required": ["image_path", "mask_npz_path", "pixel_spacing"],
    }

    def call(self, params: str, **kwargs: Any) -> str:
        args = self._verify_json_format_args(params)
        image_path = args["image_path"]
        mask_npz_path = args["mask_npz_path"]
        row_spacing, col_spacing = map(float, args["pixel_spacing"])
        padding = int(args.get("padding", 20))
        mask_index = int(args.get("mask_index", -1))

        err = _validate_npz(mask_npz_path)
        if err:
            return json.dumps({"error": err}, ensure_ascii=False)

        image_np = np.array(Image.open(image_path).convert("RGB"))
        height, width = image_np.shape[:2]

        mask, selected_index = _load_mask(mask_npz_path, mask_index)
        mask_bin = mask > 0
        ys, xs = np.where(mask_bin)
        if len(xs) == 0:
            return json.dumps(
                {
                    "ok": False,
                    "tool": "zoom_for_measurement",
                    "error": "Mask is empty.",
                    "reason_class": "empty_mask",
                },
                ensure_ascii=False,
            )

        component_count = _component_count(mask_bin)
        if component_count != 1:
            return json.dumps(
                {
                    "ok": False,
                    "tool": "zoom_for_measurement",
                    "error": (
                        "Mask is not suitable for measurement refinement because it does not "
                        f"contain exactly one connected component (got {component_count})."
                    ),
                    "reason_class": "fragmented",
                    "component_count": component_count,
                    "note": (
                        "zoom_for_measurement is intended for same-mask boundary refinement on "
                        "an already usable single-lesion mask."
                    ),
                },
                ensure_ascii=False,
            )

        x1, x2 = int(xs.min()), int(xs.max()) + 1
        y1, y2 = int(ys.min()), int(ys.max()) + 1

        w_mm = (x2 - x1) * col_spacing
        h_mm = (y2 - y1) * row_spacing
        max_side_mm = max(w_mm, h_mm)

        if max_side_mm > 50:
            return json.dumps({
                "ok": False,
                "tool": "zoom_for_measurement",
                "error": (
                    f"Mask too large for measurement refinement: "
                    f"{w_mm:.1f}×{h_mm:.1f} mm (max side {max_side_mm:.1f} mm)."
                ),
                "reason_class": "very_large_extent",
                "note": (
                    "zoom_for_measurement is intended for boundary refinement on an otherwise "
                    "plausible mask, not for resolving large-extent or doubtful-target cases."
                ),
            }, ensure_ascii=False)

        roi_up, x1, y1, x2, y2, scale = _zoom_crop(
            image_np, x1, y1, x2, y2, padding, float(args.get("scale", 0))
        )

        roi_h, roi_w = y2 - y1, x2 - x1
        new_h, new_w = int(roi_h * scale), int(roi_w * scale)

        mask_roi = mask_bin[y1:y2, x1:x2]
        mask_up = cv2.resize(mask_roi.astype(np.uint8), (new_w, new_h), interpolation=cv2.INTER_NEAREST)

        work_dir = getattr(self, "work_dir", "./workdir")
        os.makedirs(work_dir, exist_ok=True)
        uid = uuid.uuid4()
        zoomed_mask_path = os.path.abspath(os.path.join(work_dir, f"{uid}.npz"))
        zoomed_image_path = os.path.abspath(os.path.join(work_dir, f"{uid}_image.png"))
        overlay_path = os.path.abspath(os.path.join(work_dir, f"{uid}_overlay.png"))

        zoomed_np = np.array(roi_up).copy()
        Image.fromarray(zoomed_np).save(zoomed_image_path)
        np.savez(
            zoomed_mask_path,
            masks=mask_up[None, ...],
            measurement_image_path=np.array(zoomed_image_path),
        )

        overlay_np = zoomed_np.copy()
        overlay_np[mask_up > 0] = [255, 0, 0]
        Image.fromarray((zoomed_np * 0.65 + overlay_np * 0.35).astype(np.uint8)).save(overlay_path)

        return json.dumps({
            "zoomed_image_path": zoomed_image_path,
            "zoomed_overlay_path": overlay_path,
            "zoomed_mask_path": zoomed_mask_path,
            "bbox_xyxy": [x1, y1, x2, y2],
            "roi_shape": [roi_h, roi_w],
            "zoomed_shape": [new_h, new_w],
            "measurement_mask_index": 0,
            "scale": float(scale),
            "original_pixel_spacing": [row_spacing, col_spacing],
            "new_pixel_spacing": [round(row_spacing / scale, 6), round(col_spacing / scale, 6)],
            "image": zoomed_image_path,
        }, ensure_ascii=False)


def register_zoom_in_lesion_tool() -> None:
    for name in ("zoom_in_lesion", "zoom_for_review", "zoom_for_measurement"):
        TOOL_REGISTRY.pop(name, None)
    register_tool("zoom_for_review")(ZoomForReviewTool)
    register_tool("zoom_for_measurement")(ZoomForMeasurementTool)
