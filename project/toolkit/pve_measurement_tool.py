import json
from typing import Any

import cv2
import numpy as np
from PIL import Image
from qwen_agent.tools import TOOL_REGISTRY
from qwen_agent.tools.base import BaseToolWithFileAccess, register_tool
from scipy.interpolate import splprep, splev


def _load_mask(npz_path: str, mask_index: int = -1):
    arrs = np.load(npz_path)
    masks = np.asarray(arrs["masks"])
    scores = np.asarray(arrs["scores"]).reshape(-1) if "scores" in arrs.files else None

    if masks.ndim < 2:
        raise ValueError(f"Invalid masks shape: {masks.shape}")

    if masks.ndim == 2:
        return masks

    if masks.ndim > 3:
        squeezed = np.squeeze(masks)
        if squeezed.ndim >= 2:
            masks = squeezed

    if masks.ndim == 3:
        if scores is not None and scores.size > 1:
            if scores.size == masks.shape[-1] and scores.size != masks.shape[0]:
                masks = np.moveaxis(masks, -1, 0)

    if masks.ndim < 2:
        raise ValueError(f"Invalid masks shape after normalization: {masks.shape}")

    if masks.ndim == 2:
        return masks

    num_masks = int(masks.shape[0])
    if num_masks <= 0:
        raise ValueError(f"No masks found in npz: {npz_path}")

    if mask_index < 0:
        if scores is not None and scores.size == num_masks:
            idx = int(np.argmax(scores))
        else:
            idx = 0
    else:
        idx = int(mask_index)
        if idx >= num_masks:
            if scores is not None and scores.size == num_masks:
                idx = int(np.argmax(scores))
            else:
                idx = num_masks - 1
        elif idx < 0:
            idx = 0

    idx = max(0, min(int(idx), num_masks - 1))
    return masks[idx]


def _extract_contour(mask: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise ValueError("No contour found")
    return max(contours, key=cv2.contourArea)


def _compute_gradient(image_gray: np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(image_gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(image_gray, cv2.CV_64F, 0, 1, ksize=3)
    return np.sqrt(gx**2 + gy**2)


def _refine_contour(contour: np.ndarray, grad: np.ndarray, radius: int = 2) -> np.ndarray:
    refined = []
    height, width = grad.shape
    for pt in contour[:, 0, :]:
        x, y = int(pt[0]), int(pt[1])
        best_x, best_y, best_val = x, y, grad[y, x]
        for dx in range(-radius, radius + 1):
            for dy in range(-radius, radius + 1):
                nx, ny = x + dx, y + dy
                if 0 <= nx < width and 0 <= ny < height and grad[ny, nx] > best_val:
                    best_x, best_y, best_val = nx, ny, grad[ny, nx]
        refined.append((best_x, best_y))
    return np.array(refined, dtype=np.float32)


def _smooth_contour(contour_xy: np.ndarray) -> np.ndarray:
    if len(contour_xy) < 5:
        return contour_xy
    try:
        tck, _ = splprep([contour_xy[:, 0], contour_xy[:, 1]], s=2.0, per=True)
        u_new = np.linspace(0, 1, len(contour_xy))
        x_new, y_new = splev(u_new, tck)
        return np.stack([x_new, y_new], axis=1).astype(np.float32)
    except Exception:
        return contour_xy


def _max_chord(contour_xy: np.ndarray):
    best_dist = 0.0
    p1 = p2 = contour_xy[0]
    for i in range(len(contour_xy)):
        diffs = contour_xy[i + 1 :] - contour_xy[i]
        if len(diffs) == 0:
            continue
        d2 = np.sum(diffs * diffs, axis=1)
        j_rel = int(np.argmax(d2))
        dist = float(np.sqrt(d2[j_rel]))
        if dist > best_dist:
            best_dist = dist
            p1 = contour_xy[i]
            p2 = contour_xy[i + 1 + j_rel]
    return best_dist, p1, p2


@register_tool("pve_measurement")
class PVEMeasurementTool(BaseToolWithFileAccess):
    description = "PVE-aware measurement with contour refinement and max diameter calculation."
    parameters = {
        "type": "object",
        "properties": {
            "image_path": {"type": "string"},
            "mask_npz_path": {"type": "string"},
            "mask_index": {"type": "integer"},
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
        mask_index = int(args.get("mask_index", -1))
        row_spacing, col_spacing = map(float, args["pixel_spacing"])

        image_gray = np.array(Image.open(image_path).convert("L"))
        mask = _load_mask(mask_npz_path, mask_index)

        contour = _extract_contour(mask)
        grad = _compute_gradient(image_gray)
        refined = _refine_contour(contour, grad)
        smooth = _smooth_contour(refined)

        diameter_px, p1, p2 = _max_chord(smooth)
        diameter_mm = float(np.sqrt(((p2[0] - p1[0]) * col_spacing) ** 2 + ((p2[1] - p1[1]) * row_spacing) ** 2))

        return json.dumps(
            {
                "diameter_px": float(diameter_px),
                "diameter_mm": float(diameter_mm),
                "point1": [float(p1[0]), float(p1[1])],
                "point2": [float(p2[0]), float(p2[1])],
                "num_contour_points": int(len(smooth)),
                "method": "pve_contour_gradient_spline_maxchord",
            },
            ensure_ascii=False,
        )


def register_pve_measurement_tool() -> None:
    TOOL_REGISTRY.pop("pve_measurement", None)
    register_tool("pve_measurement")(PVEMeasurementTool)
