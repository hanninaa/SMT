import json
import os
import uuid
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from qwen_agent.tools import TOOL_REGISTRY
from qwen_agent.tools.base import BaseTool, register_tool

@register_tool("measurement")
class MeasurementTool(BaseTool):
    description = """Compute 2D Feret max-chord diameter from a lesion mask npz file."""
    parameters = {
        "type": "object",
        "properties": {
            "npz_path": {"type": "string"},
            "pixel_spacing": {
                "type": "array",
                "items": {"type": "number"},
                "minItems": 2,
                "maxItems": 2,
            },
            "image_path": {"type": "string"},
            "mask_index": {
                "type": "integer",
                "description": "Explicit 0-based mask index to use. If omitted, the highest-score mask is used automatically.",
            },
            "allow_large_extent": {
                "type": "boolean",
                "description": (
                    "Override the default guard that blocks measurement on masks "
                    "with very large physical extent in this pulmonary nodule workflow."
                ),
            },
            "mask_key": {"type": "string"},
            "score_key": {"type": "string"},
        },
        "required": ["npz_path", "pixel_spacing"],
    }

    @staticmethod
    def _iter_image_candidates(obj: Any):
        if isinstance(obj, dict):
            for key in ("image", "image_path", "path", "file", "filepath"):
                value = obj.get(key)
                if isinstance(value, str) and value.strip():
                    yield value.strip()
            for value in obj.values():
                yield from MeasurementTool._iter_image_candidates(value)
            return
        if isinstance(obj, (list, tuple, set)):
            for item in obj:
                yield from MeasurementTool._iter_image_candidates(item)

    @staticmethod
    def _resolve_image_path_from_npz(npz_path: str) -> str | None:
        try:
            arrs = np.load(npz_path, allow_pickle=False)
        except Exception:
            return None

        if "measurement_image_path" not in arrs.files:
            return None

        raw_value = arrs["measurement_image_path"]
        if isinstance(raw_value, np.ndarray) and raw_value.shape == ():
            candidate = raw_value.item()
        else:
            candidate = raw_value

        if isinstance(candidate, bytes):
            candidate = candidate.decode("utf-8", errors="ignore")
        if isinstance(candidate, str) and candidate.strip() and os.path.exists(candidate):
            return os.path.abspath(candidate)
        return None

    @staticmethod
    def _resolve_image_path(args: dict[str, Any], kwargs: dict[str, Any]) -> str | None:
        npz_path = args.get("npz_path")
        if isinstance(npz_path, str) and npz_path.strip():
            embedded_path = MeasurementTool._resolve_image_path_from_npz(npz_path.strip())
            if embedded_path is not None:
                return embedded_path

        explicit_path = args.get("image_path")
        if isinstance(explicit_path, str) and explicit_path.strip():
            explicit_path = explicit_path.strip()
            if os.path.isabs(explicit_path) and os.path.exists(explicit_path):
                return explicit_path
            if os.path.exists(explicit_path):
                return os.path.abspath(explicit_path)

        for candidate in MeasurementTool._iter_image_candidates(kwargs):
            if os.path.isabs(candidate) and os.path.exists(candidate):
                return candidate
            if os.path.exists(candidate):
                return os.path.abspath(candidate)
        return None

    @staticmethod
    def _save_measurement_annotation(
        image_path: str | None,
        mask_bin: np.ndarray,
        point1: np.ndarray,
        point2: np.ndarray,
        output_path: str,
    ) -> str:
        if image_path and os.path.exists(image_path):
            image_np = np.array(Image.open(image_path).convert("RGB"))
        else:
            h, w = mask_bin.shape
            image_np = np.zeros((h, w, 3), dtype=np.uint8)

        if image_np.shape[:2] != mask_bin.shape:
            mask_uint8 = (mask_bin.astype(np.uint8) * 255)
            mask_resized = np.array(
                Image.fromarray(mask_uint8).resize((image_np.shape[1], image_np.shape[0]), Image.NEAREST)
            )
            mask_bin = mask_resized > 0

        overlay = image_np.copy()
        overlay[mask_bin] = [255, 0, 0]
        blended = (image_np * 0.65 + overlay * 0.35).astype(np.uint8)

        annotation = Image.fromarray(blended)
        drawer = ImageDraw.Draw(annotation)

        x1, y1 = float(point1[0]), float(point1[1])
        x2, y2 = float(point2[0]), float(point2[1])
        drawer.line((x1, y1, x2, y2), fill=(255, 255, 0), width=1)
        radius = 0.85
        drawer.ellipse((x1 - radius, y1 - radius, x1 + radius, y1 + radius), fill=(255, 255, 0))
        drawer.ellipse((x2 - radius, y2 - radius, x2 + radius, y2 + radius), fill=(255, 255, 0))

        annotation.save(output_path)
        return output_path


    @staticmethod
    def _load_best_mask(npz_path: str, mask_key: str = "masks", score_key: str = "scores", mask_index: int | None = None):
        arrs = np.load(npz_path)
        if mask_key not in arrs.files:
            raise ValueError(f"`{mask_key}` not found in {npz_path}")

        masks = arrs[mask_key]
        scores = arrs[score_key] if score_key in arrs.files else None

        if masks.ndim == 2:
            return np.asarray(masks), 0, 1

        if masks.ndim == 3:
            n = masks.shape[0]
            if mask_index is not None:
                if not (0 <= mask_index < n):
                    mask_index = None  # fall through to score-based selection
                else:
                    return np.asarray(masks[mask_index]), mask_index, n
            if scores is not None and len(scores) == n:
                best_idx = int(np.argmax(scores))
            else:
                best_idx = 0
            return np.asarray(masks[best_idx]), best_idx, n

        raise ValueError(f"Unsupported masks ndim: {masks.ndim}")


    @staticmethod
    def _extract_boundary_points(mask_bin: np.ndarray) -> np.ndarray:
        up = np.roll(mask_bin, -1, axis=0)
        down = np.roll(mask_bin, 1, axis=0)
        left = np.roll(mask_bin, -1, axis=1)
        right = np.roll(mask_bin, 1, axis=1)
        interior = mask_bin & up & down & left & right
        boundary = mask_bin & (~interior)

        ys, xs = np.where(boundary)
        if xs.size == 0:
            ys, xs = np.where(mask_bin)
        if xs.size == 0:
            raise ValueError("Empty mask")

        return np.stack([xs, ys], axis=1).astype(np.float32)

    @staticmethod
    def _mask_bbox(mask_bin: np.ndarray) -> list[int]:
        ys, xs = np.where(mask_bin)
        if xs.size == 0:
            raise ValueError("Empty mask")
        return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


    @staticmethod
    def _longest_pair(points_xy: np.ndarray):
        num_points = points_xy.shape[0]
        if num_points < 2:
            raise ValueError("Need at least 2 points to measure distance")

        best_i, best_j, best_d2 = 0, 1, -1.0
        for i in range(num_points - 1):
            diffs = points_xy[i + 1 :] - points_xy[i]
            d2s = np.sum(diffs * diffs, axis=1)
            j_rel = int(np.argmax(d2s))
            d2 = float(d2s[j_rel])
            if d2 > best_d2:
                best_d2 = d2
                best_i = i
                best_j = i + 1 + j_rel

        p1 = points_xy[best_i]
        p2 = points_xy[best_j]
        return p1, p2, float(np.sqrt(best_d2))


    def call(self, params: str, **kwargs: Any) -> str:
        try:
            args = self._verify_json_format_args(params)
            npz_path = args.get("npz_path", "sam2_outputs.npz")
            pixel_spacing = args.get("pixel_spacing")
            if not isinstance(pixel_spacing, list) or len(pixel_spacing) < 2:
                raise ValueError("`pixel_spacing` must be [row_spacing, col_spacing]")

            row_spacing = float(pixel_spacing[0])
            col_spacing = float(pixel_spacing[1])
            mask_key = args.get("mask_key", "masks")
            score_key = args.get("score_key", "scores")
            mask_index_arg = args.get("mask_index")
            mask_index = int(mask_index_arg) if mask_index_arg is not None else None
            allow_large_extent = bool(args.get("allow_large_extent", False))

            mask, selected_index, available_masks = self._load_best_mask(
                npz_path, mask_key=mask_key, score_key=score_key, mask_index=mask_index
            )
            mask_bin = mask > 0
            mask_bbox = self._mask_bbox(mask_bin)
            bbox_w_px = mask_bbox[2] - mask_bbox[0]
            bbox_h_px = mask_bbox[3] - mask_bbox[1]
            bbox_w_mm = bbox_w_px * col_spacing
            bbox_h_mm = bbox_h_px * row_spacing
            max_mask_bbox_side_mm = max(bbox_w_mm, bbox_h_mm)

            if max_mask_bbox_side_mm > 50 and not allow_large_extent:
                return json.dumps(
                    {
                        "ok": False,
                        "tool": "measurement",
                        "error": (
                            "Mask extent is too large for default pulmonary nodule measurement: "
                            f"{bbox_w_mm:.1f}×{bbox_h_mm:.1f} mm "
                            f"(max side {max_mask_bbox_side_mm:.1f} mm)."
                        ),
                        "reason_class": "very_large_extent",
                        "mask_bbox_xyxy": mask_bbox,
                        "mask_bbox_mm": {
                            "w_mm": round(bbox_w_mm, 2),
                            "h_mm": round(bbox_h_mm, 2),
                        },
                        "note": (
                            "This tool computes final size from a lesion mask, but this mask is "
                            "atypically large for a discrete pulmonary nodule candidate. "
                            "If this large extent is intentional, re-run with "
                            "`allow_large_extent=true`."
                        ),
                    },
                    ensure_ascii=False,
                )

            points_xy = self._extract_boundary_points(mask_bin)
            p1, p2, dist_px = self._longest_pair(points_xy)

            dx_mm = (p2[0] - p1[0]) * col_spacing
            dy_mm = (p2[1] - p1[1]) * row_spacing
            dist_mm = float(np.sqrt(dx_mm * dx_mm + dy_mm * dy_mm))

            image_path = self._resolve_image_path(args=args, kwargs=kwargs)
            output_dir = os.path.dirname(os.path.abspath(npz_path)) if npz_path else os.getcwd()
            annotation_path = os.path.abspath(os.path.join(output_dir, f"measurement_{uuid.uuid4()}.png"))
            annotation_error = None
            try:
                self._save_measurement_annotation(
                    image_path=image_path,
                    mask_bin=mask_bin,
                    point1=p1,
                    point2=p2,
                    output_path=annotation_path,
                )
            except Exception as exc:
                annotation_error = str(exc)
                annotation_path = None

            return json.dumps(
                {
                    "ok": True,
                    "selected_index": int(selected_index),
                    "selected_by": "mask_index" if mask_index is not None else "best_score",
                    "available_masks": available_masks,
                    "feret_diameter_px": round(dist_px, 4),
                    "feret_diameter_mm": round(dist_mm, 4),
                    "pixel_spacing": [row_spacing, col_spacing],
                    "mask_bbox_xyxy": mask_bbox,
                    "mask_bbox_mm": {
                        "w_mm": round(bbox_w_mm, 2),
                        "h_mm": round(bbox_h_mm, 2),
                    },
                    "max_mask_bbox_side_mm": round(max_mask_bbox_side_mm, 2),
                    "method": "feret_2d_maxchord",
                    "point1_xy": [float(p1[0]), float(p1[1])],
                    "point2_xy": [float(p2[0]), float(p2[1])],
                    "measurement_overlay_path": annotation_path,
                    "measurement_overlay_error": annotation_error,
                    "image": annotation_path,
                },
                ensure_ascii=False,
            )
        except Exception as exc:
            return json.dumps(
                {
                    "ok": False,
                    "tool": "measurement",
                    "error": f"{type(exc).__name__}: {exc}",
                },
                ensure_ascii=False,
            )


def register_measurement_tool() -> None:
    TOOL_REGISTRY.pop("measurement", None)
    register_tool("measurement")(MeasurementTool)
