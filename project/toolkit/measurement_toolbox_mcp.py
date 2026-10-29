import json
import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .measurement_tool import MeasurementTool
from .pve_measurement_tool import (
    _compute_gradient,
    _extract_contour,
    _load_mask,
    _max_chord,
    _refine_contour,
    _smooth_contour,
)


def compute_continuation_score(
    decision: str,
    prob_score: float | None = None,
    num_extra_flags: int = 0,
    num_candidates: int = 1,
) -> tuple[float, str]:
    """Programmatic continuation recommendation for a bbox gate result.

    Returns (score, action) where action is "proceed" | "uncertain" | "abstain".
    Keeps review_major edge cases out of the prompt layer.
    """
    gate_quality_map = {
        "accept": 1.0,
        "review_minor": 0.65,
        "review_major": 0.2,
        "reject": 0.0,
    }
    gate_quality = gate_quality_map.get(decision, 0.0)

    # None = unknown confidence, not zero confidence
    det = 0.5 if prob_score is None else max(0.0, min(1.0, float(prob_score)))

    flag_penalty = min(0.3, 0.1 * max(0, int(num_extra_flags)))
    candidate_penalty = 0.1 if (num_candidates > 1 and decision == "review_major") else 0.0

    score = gate_quality + 0.2 * det - flag_penalty - candidate_penalty
    score = max(0.0, min(1.0, score))

    if decision == "reject" or score < 0.4:
        action = "abstain"
    elif score < 0.75:
        action = "uncertain"
    else:
        action = "proceed"

    return round(score, 4), action


@dataclass
class ToolboxSpec:
    name: str
    description: str
    parameters: dict[str, Any]


class MeasurementToolboxMCP:
    def __init__(self, work_dir: str | None = None) -> None:
        self.work_dir = os.path.abspath(work_dir or "./toolbox_mcp_workspace")
        os.makedirs(self.work_dir, exist_ok=True)
        self._handlers: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {}
        self._specs: dict[str, ToolboxSpec] = {}
        self._register_default_tools()

    def _register_tool(self, spec: ToolboxSpec, handler: Callable[[dict[str, Any]], dict[str, Any]]) -> None:
        self._specs[spec.name] = spec
        self._handlers[spec.name] = handler

    def list_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "name": spec.name,
                "description": spec.description,
                "parameters": spec.parameters,
            }
            for spec in self._specs.values()
        ]

    def get_openai_tools(self) -> list[dict[str, Any]]:
        tools = []
        for spec in self._specs.values():
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": spec.name,
                        "description": spec.description,
                        "parameters": spec.parameters,
                    },
                }
            )
        return tools

    def invoke(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name not in self._handlers:
            return {
                "ok": False,
                "error": f"tool not found: {name}",
                "available_tools": sorted(self._handlers.keys()),
            }
        try:
            payload = self._handlers[name](arguments)
            return {"ok": True, "tool": name, "result": payload}
        except Exception as exc:
            return {"ok": False, "tool": name, "error": str(exc)}

    @staticmethod
    def _parse_spacing(pixel_spacing: Any) -> tuple[float, float]:
        if not isinstance(pixel_spacing, list) or len(pixel_spacing) < 2:
            raise ValueError("`pixel_spacing` must be [row_spacing, col_spacing]")
        return float(pixel_spacing[0]), float(pixel_spacing[1])

    @staticmethod
    def _save_json(path: str, payload: Any) -> str:
        out_path = os.path.abspath(path)
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as file_obj:
            json.dump(payload, file_obj, ensure_ascii=False, indent=2)
        return out_path

    @staticmethod
    def _save_npy(path: str, arr: np.ndarray) -> str:
        out_path = os.path.abspath(path)
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        np.save(out_path, arr)
        return out_path

    @staticmethod
    def _load_mask_array(mask_path: str) -> np.ndarray:
        mask_path = str(mask_path)
        if mask_path.endswith(".npy"):
            mask = np.load(mask_path)
            return (mask > 0).astype(np.uint8)

        if mask_path.endswith(".npz"):
            mask, _, _ = MeasurementTool._load_best_mask(mask_path, mask_key="masks", score_key="scores")
            return (mask > 0).astype(np.uint8)

        raise ValueError("`mask_path` must be .npy or .npz")

    @staticmethod
    def _mask_bbox_xyxy(mask_bin: np.ndarray) -> list[int] | None:
        """Return [x1, y1, x2, y2] exclusive (x2 = last_col + 1, y2 = last_row + 1)."""
        ys, xs = np.where(mask_bin > 0)
        if xs.size == 0:
            return None
        return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]

    @staticmethod
    def _bbox_iou_xyxy(a: list[float], b: list[float]) -> float:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b

        inter_x1 = max(ax1, bx1)
        inter_y1 = max(ay1, by1)
        inter_x2 = min(ax2, bx2)
        inter_y2 = min(ay2, by2)

        inter_w = max(0.0, inter_x2 - inter_x1)
        inter_h = max(0.0, inter_y2 - inter_y1)
        inter_area = inter_w * inter_h

        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        union = area_a + area_b - inter_area
        if union <= 0:
            return 0.0
        return float(inter_area / union)

    def _register_default_tools(self) -> None:
        self._register_tool(
            ToolboxSpec(
                name="select_best_candidate",
                description=(
                    "Sort and filter biomedparse candidates by gate decision level. "
                    "Returns the best usable candidate and a ranked list with gate results. "
                    "Only handles candidate ordering — does not call any segmentation tool."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "candidates": {
                            "type": "array",
                            "description": "candidates list from biomedparse response",
                            "items": {"type": "object"},
                        },
                        "pixel_spacing": {
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 2,
                            "maxItems": 2,
                        },
                        "image_shape": {
                            "type": "array",
                            "items": {"type": "integer"},
                            "minItems": 2,
                            "maxItems": 2,
                            "description": "[height, width] in pixels",
                        },
                        "max_decision": {
                            "type": "string",
                            "enum": ["accept", "review_minor", "review_major"],
                            "description": "Worst gate decision still considered usable (default: review_minor)",
                        },
                    },
                    "required": ["candidates", "pixel_spacing"],
                },
            ),
            self._tool_select_best_candidate,
        )

        self._register_tool(
            ToolboxSpec(
                name="roi_plausibility_gate",
                description=(
                    "Validate a single bbox: checks physical dimensions (mm), aspect ratio, and image coverage. "
                    "Returns decision: accept / review_minor / review_major / reject, plus decision_rank (0–3) "
                    "and reasons. Use select_best_candidate when you have multiple candidates to rank."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "bbox_xyxy": {
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 4,
                            "maxItems": 4,
                        },
                        "pixel_spacing": {
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 2,
                            "maxItems": 2,
                        },
                        "image_shape": {
                            "type": "array",
                            "items": {"type": "integer"},
                            "minItems": 2,
                            "maxItems": 2,
                            "description": "[height, width] in pixels",
                        },
                        "prob_score": {
                            "type": "number",
                            "description": "Detection confidence from biomedparse (0–1). Used to weight continuation_score.",
                        },
                        "num_candidates": {
                            "type": "integer",
                            "description": "Total number of candidates from biomedparse. Penalises review_major when alternatives exist.",
                        },
                    },
                    "required": ["bbox_xyxy", "pixel_spacing"],
                },
            ),
            self._tool_roi_plausibility_gate,
        )

        self._register_tool(
            ToolboxSpec(
                name="pixel_spacing_validator",
                description="Validate pixel spacing for px-to-mm conversion and flag implausible values.",
                parameters={
                    "type": "object",
                    "properties": {
                        "pixel_spacing": {
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 2,
                            "maxItems": 2,
                        },
                        "source": {"type": "string"},
                        "expected_range_mm": {
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 2,
                            "maxItems": 2,
                        },
                    },
                    "required": ["pixel_spacing"],
                },
            ),
            self._tool_pixel_spacing_validator,
        )

        self._register_tool(
            ToolboxSpec(
                name="mask_quality_gate",
                description="Assess whether a candidate lesion mask is spatially coherent and measurement-ready.",
                parameters={
                    "type": "object",
                    "properties": {
                        "mask_path": {"type": "string"},
                        "bbox_xyxy": {
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 4,
                            "maxItems": 4,
                        },
                        "min_area_px": {"type": ["number", "null"]},
                        "max_component_count": {"type": ["integer", "null"]},
                        "min_bbox_iou": {"type": ["number", "null"]},
                        "pixel_spacing": {
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 2,
                            "maxItems": 2,
                        },
                        "source_area_px": {
                            "type": ["number", "null"],
                            "description": "biomedparse candidate area_px (foreground pixels). Used to compute area_expansion_ratio.",
                        },
                        "source_bbox_xyxy": {
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 4,
                            "maxItems": 4,
                            "description": "biomedparse candidate support_bbox_xyxy (tight unpadded bbox). Used to compute bbox_growth_ratio.",
                        },
                        "source_fill_ratio": {
                            "type": ["number", "null"],
                            "description": "biomedparse candidate support_fill_ratio. Surfaced as evidence in expansion_risk_note alongside area_expansion_ratio and bbox_growth_ratio.",
                        },
                    },
                    "required": ["mask_path"],
                },
            ),
            self._tool_mask_quality_gate,
        )

        self._register_tool(
            ToolboxSpec(
                name="multi_method_consensus",
                description="Compute feret, minAreaRect major axis and ellipse major axis, then output consensus estimate and uncertainty.",
                parameters={
                    "type": "object",
                    "properties": {
                        "mask_path": {"type": "string"},
                        "pixel_spacing": {
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 2,
                            "maxItems": 2,
                        },
                        "consensus_method": {
                            "type": "string",
                            "enum": ["median", "mean"],
                        },
                    },
                    "required": ["mask_path", "pixel_spacing"],
                },
            ),
            self._tool_multi_method_consensus,
        )

        self._register_tool(
            ToolboxSpec(
                name="measurement_prepare_mask",
                description="Load SAM2 npz and choose mask for measurement, then save binary mask as .npy.",
                parameters={
                    "type": "object",
                    "properties": {
                        "npz_path": {"type": "string"},
                        "mask_key": {"type": "string"},
                        "score_key": {"type": "string"},
                        "output_mask_path": {"type": "string"},
                    },
                    "required": ["npz_path"],
                },
            ),
            self._tool_measurement_prepare_mask,
        )

        self._register_tool(
            ToolboxSpec(
                name="measurement_extract_boundary",
                description="Extract boundary points from binary mask and save points to .npy.",
                parameters={
                    "type": "object",
                    "properties": {
                        "mask_path": {"type": "string"},
                        "output_points_path": {"type": "string"},
                    },
                    "required": ["mask_path"],
                },
            ),
            self._tool_measurement_extract_boundary,
        )

        self._register_tool(
            ToolboxSpec(
                name="measurement_longest_chord",
                description="Compute longest chord from boundary points and optionally convert to mm with pixel spacing.",
                parameters={
                    "type": "object",
                    "properties": {
                        "points_path": {"type": "string"},
                        "pixel_spacing": {
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 2,
                            "maxItems": 2,
                        },
                    },
                    "required": ["points_path"],
                },
            ),
            self._tool_measurement_longest_chord,
        )

        self._register_tool(
            ToolboxSpec(
                name="measurement_render_overlay",
                description="Render measurement overlay using mask and endpoint pair.",
                parameters={
                    "type": "object",
                    "properties": {
                        "mask_path": {"type": "string"},
                        "point1_xy": {
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 2,
                            "maxItems": 2,
                        },
                        "point2_xy": {
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 2,
                            "maxItems": 2,
                        },
                        "image_path": {"type": "string"},
                        "output_image_path": {"type": "string"},
                    },
                    "required": ["mask_path", "point1_xy", "point2_xy"],
                },
            ),
            self._tool_measurement_render_overlay,
        )

        self._register_tool(
            ToolboxSpec(
                name="measurement_run_feret",
                description="Run complete Feret measurement pipeline (load mask -> boundary -> longest chord -> optional overlay).",
                parameters={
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
                        "mask_key": {"type": "string"},
                        "score_key": {"type": "string"},
                        "render_overlay": {"type": "boolean"},
                    },
                    "required": ["npz_path", "pixel_spacing"],
                },
            ),
            self._tool_measurement_run_feret,
        )

        self._register_tool(
            ToolboxSpec(
                name="pve_extract_contour",
                description="Extract largest contour from mask npz and save contour points.",
                parameters={
                    "type": "object",
                    "properties": {
                        "mask_npz_path": {"type": "string"},
                        "mask_index": {"type": "integer"},
                        "output_contour_path": {"type": "string"},
                    },
                    "required": ["mask_npz_path"],
                },
            ),
            self._tool_pve_extract_contour,
        )

        self._register_tool(
            ToolboxSpec(
                name="pve_refine_contour",
                description="Refine contour by snapping to local gradient maxima.",
                parameters={
                    "type": "object",
                    "properties": {
                        "image_path": {"type": "string"},
                        "contour_path": {"type": "string"},
                        "radius": {"type": "integer"},
                        "output_refined_contour_path": {"type": "string"},
                    },
                    "required": ["image_path", "contour_path"],
                },
            ),
            self._tool_pve_refine_contour,
        )

        self._register_tool(
            ToolboxSpec(
                name="pve_smooth_contour",
                description="Apply spline smoothing to contour points.",
                parameters={
                    "type": "object",
                    "properties": {
                        "contour_path": {"type": "string"},
                        "output_smooth_contour_path": {"type": "string"},
                    },
                    "required": ["contour_path"],
                },
            ),
            self._tool_pve_smooth_contour,
        )

        self._register_tool(
            ToolboxSpec(
                name="pve_max_chord",
                description="Compute max chord and diameter from contour points with optional mm conversion.",
                parameters={
                    "type": "object",
                    "properties": {
                        "contour_path": {"type": "string"},
                        "pixel_spacing": {
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 2,
                            "maxItems": 2,
                        },
                    },
                    "required": ["contour_path"],
                },
            ),
            self._tool_pve_max_chord,
        )

        self._register_tool(
            ToolboxSpec(
                name="pve_run_full_measurement",
                description="Run complete PVE measurement pipeline and output diameter in px/mm.",
                parameters={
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
                },
            ),
            self._tool_pve_run_full_measurement,
        )

    def _tool_measurement_prepare_mask(self, args: dict[str, Any]) -> dict[str, Any]:
        npz_path = str(args["npz_path"])
        mask_key = str(args.get("mask_key", "masks"))
        score_key = str(args.get("score_key", "scores"))
        output_mask_path = str(args.get("output_mask_path") or os.path.join(self.work_dir, f"mask_{uuid.uuid4()}.npy"))

        mask, selected_index = MeasurementTool._load_best_mask(npz_path, mask_key=mask_key, score_key=score_key)
        mask_bin = (mask > 0).astype(np.uint8)
        saved_path = self._save_npy(output_mask_path, mask_bin)

        return {
            "selected_index": int(selected_index),
            "mask_shape": list(mask_bin.shape),
            "foreground_pixels": int(mask_bin.sum()),
            "mask_path": saved_path,
        }

    def _tool_measurement_extract_boundary(self, args: dict[str, Any]) -> dict[str, Any]:
        mask_path = str(args["mask_path"])
        output_points_path = str(args.get("output_points_path") or os.path.join(self.work_dir, f"boundary_{uuid.uuid4()}.npy"))

        mask_bin = np.load(mask_path).astype(bool)
        points_xy = MeasurementTool._extract_boundary_points(mask_bin)
        saved_path = self._save_npy(output_points_path, points_xy)

        return {
            "num_points": int(points_xy.shape[0]),
            "points_path": saved_path,
        }

    def _tool_measurement_longest_chord(self, args: dict[str, Any]) -> dict[str, Any]:
        points_path = str(args["points_path"])
        points_xy = np.load(points_path)
        p1, p2, dist_px = MeasurementTool._longest_pair(points_xy)

        out = {
            "feret_diameter_px": round(float(dist_px), 4),
            "point1_xy": [float(p1[0]), float(p1[1])],
            "point2_xy": [float(p2[0]), float(p2[1])],
        }

        pixel_spacing = args.get("pixel_spacing")
        if pixel_spacing is not None:
            row_spacing, col_spacing = self._parse_spacing(pixel_spacing)
            dx_mm = (float(p2[0]) - float(p1[0])) * col_spacing
            dy_mm = (float(p2[1]) - float(p1[1])) * row_spacing
            out["feret_diameter_mm"] = round(float(np.sqrt(dx_mm * dx_mm + dy_mm * dy_mm)), 4)
            out["pixel_spacing"] = [row_spacing, col_spacing]

        return out

    def _tool_measurement_render_overlay(self, args: dict[str, Any]) -> dict[str, Any]:
        mask_path = str(args["mask_path"])
        point1_xy = args["point1_xy"]
        point2_xy = args["point2_xy"]
        image_path = args.get("image_path")
        output_image_path = str(args.get("output_image_path") or os.path.join(self.work_dir, f"overlay_{uuid.uuid4()}.png"))

        mask_bin = np.load(mask_path).astype(bool)
        p1 = np.array([float(point1_xy[0]), float(point1_xy[1])], dtype=np.float32)
        p2 = np.array([float(point2_xy[0]), float(point2_xy[1])], dtype=np.float32)

        saved_path = MeasurementTool._save_measurement_annotation(
            image_path=str(image_path) if isinstance(image_path, str) else None,
            mask_bin=mask_bin,
            point1=p1,
            point2=p2,
            output_path=output_image_path,
        )

        return {"overlay_path": saved_path, "image": saved_path}

    def _tool_measurement_run_feret(self, args: dict[str, Any]) -> dict[str, Any]:
        npz_path = str(args["npz_path"])
        row_spacing, col_spacing = self._parse_spacing(args["pixel_spacing"])
        mask_key = str(args.get("mask_key", "masks"))
        score_key = str(args.get("score_key", "scores"))
        image_path = args.get("image_path")
        render_overlay = bool(args.get("render_overlay", True))

        mask, selected_index = MeasurementTool._load_best_mask(npz_path, mask_key=mask_key, score_key=score_key)
        mask_bin = mask > 0
        points_xy = MeasurementTool._extract_boundary_points(mask_bin)
        p1, p2, dist_px = MeasurementTool._longest_pair(points_xy)

        dx_mm = (float(p2[0]) - float(p1[0])) * col_spacing
        dy_mm = (float(p2[1]) - float(p1[1])) * row_spacing
        dist_mm = float(np.sqrt(dx_mm * dx_mm + dy_mm * dy_mm))

        result = {
            "selected_index": int(selected_index),
            "feret_diameter_px": round(float(dist_px), 4),
            "feret_diameter_mm": round(float(dist_mm), 4),
            "pixel_spacing": [row_spacing, col_spacing],
            "method": "feret_2d_maxchord",
            "point1_xy": [float(p1[0]), float(p1[1])],
            "point2_xy": [float(p2[0]), float(p2[1])],
        }

        if render_overlay:
            try:
                overlay_path = os.path.join(self.work_dir, f"measurement_{uuid.uuid4()}.png")
                saved = MeasurementTool._save_measurement_annotation(
                    image_path=str(image_path) if isinstance(image_path, str) else None,
                    mask_bin=mask_bin,
                    point1=p1,
                    point2=p2,
                    output_path=overlay_path,
                )
                result["measurement_overlay_path"] = saved
                result["image"] = saved
            except Exception as exc:
                result["measurement_overlay_error"] = str(exc)

        return result

    def _tool_pve_extract_contour(self, args: dict[str, Any]) -> dict[str, Any]:
        mask_npz_path = str(args["mask_npz_path"])
        mask_index = int(args.get("mask_index", -1))
        output_contour_path = str(args.get("output_contour_path") or os.path.join(self.work_dir, f"contour_{uuid.uuid4()}.npy"))

        mask = _load_mask(mask_npz_path, mask_index)
        contour = _extract_contour(mask)
        contour_xy = contour[:, 0, :].astype(np.float32)
        saved_path = self._save_npy(output_contour_path, contour_xy)

        return {
            "num_points": int(len(contour_xy)),
            "contour_path": saved_path,
        }

    def _tool_pve_refine_contour(self, args: dict[str, Any]) -> dict[str, Any]:
        image_path = str(args["image_path"])
        contour_path = str(args["contour_path"])
        radius = int(args.get("radius", 2))
        output_refined_contour_path = str(
            args.get("output_refined_contour_path") or os.path.join(self.work_dir, f"refined_{uuid.uuid4()}.npy")
        )

        image_gray = np.array(Image.open(image_path).convert("L"))
        grad = _compute_gradient(image_gray)
        contour_xy = np.load(contour_path).astype(np.float32)
        contour_cv = contour_xy.reshape(-1, 1, 2).astype(np.int32)
        refined = _refine_contour(contour_cv, grad, radius=radius)
        saved_path = self._save_npy(output_refined_contour_path, refined)

        return {
            "num_points": int(len(refined)),
            "refined_contour_path": saved_path,
        }

    def _tool_pve_smooth_contour(self, args: dict[str, Any]) -> dict[str, Any]:
        contour_path = str(args["contour_path"])
        output_smooth_contour_path = str(
            args.get("output_smooth_contour_path") or os.path.join(self.work_dir, f"smooth_{uuid.uuid4()}.npy")
        )

        contour_xy = np.load(contour_path).astype(np.float32)
        smooth = _smooth_contour(contour_xy)
        saved_path = self._save_npy(output_smooth_contour_path, smooth)

        return {
            "num_points": int(len(smooth)),
            "smooth_contour_path": saved_path,
        }

    def _tool_pve_max_chord(self, args: dict[str, Any]) -> dict[str, Any]:
        contour_path = str(args["contour_path"])
        contour_xy = np.load(contour_path).astype(np.float32)
        diameter_px, p1, p2 = _max_chord(contour_xy)

        out = {
            "diameter_px": round(float(diameter_px), 4),
            "point1_xy": [float(p1[0]), float(p1[1])],
            "point2_xy": [float(p2[0]), float(p2[1])],
        }

        pixel_spacing = args.get("pixel_spacing")
        if pixel_spacing is not None:
            row_spacing, col_spacing = self._parse_spacing(pixel_spacing)
            diameter_mm = float(
                np.sqrt(((float(p2[0]) - float(p1[0])) * col_spacing) ** 2 + ((float(p2[1]) - float(p1[1])) * row_spacing) ** 2)
            )
            out["diameter_mm"] = round(diameter_mm, 4)
            out["pixel_spacing"] = [row_spacing, col_spacing]

        return out

    def _tool_pve_run_full_measurement(self, args: dict[str, Any]) -> dict[str, Any]:
        image_path = str(args["image_path"])
        mask_npz_path = str(args["mask_npz_path"])
        mask_index = int(args.get("mask_index", -1))
        row_spacing, col_spacing = self._parse_spacing(args["pixel_spacing"])

        image_gray = np.array(Image.open(image_path).convert("L"))
        mask = _load_mask(mask_npz_path, mask_index)

        contour = _extract_contour(mask)
        grad = _compute_gradient(image_gray)
        refined = _refine_contour(contour, grad, radius=2)
        smooth = _smooth_contour(refined)

        diameter_px, p1, p2 = _max_chord(smooth)
        diameter_mm = float(
            np.sqrt(((float(p2[0]) - float(p1[0])) * col_spacing) ** 2 + ((float(p2[1]) - float(p1[1])) * row_spacing) ** 2)
        )

        return {
            "diameter_px": round(float(diameter_px), 4),
            "diameter_mm": round(float(diameter_mm), 4),
            "point1_xy": [float(p1[0]), float(p1[1])],
            "point2_xy": [float(p2[0]), float(p2[1])],
            "num_contour_points": int(len(smooth)),
            "pixel_spacing": [row_spacing, col_spacing],
            "method": "pve_contour_gradient_spline_maxchord",
        }

    @staticmethod
    def _gate_bbox(
        bbox_xyxy: list[float],
        pixel_spacing: list[float],
        image_shape: list[int] | None = None,
        prob_score: float | None = None,
        num_candidates: int = 1,
    ) -> dict[str, Any]:
        """Core gate logic. Returns decision, continuation_score, and continuation recommendation.

        Decision levels:
          accept / review_minor / review_major / reject

        continuation_score (0–1): programmatic estimate of whether this bbox is worth
        proceeding to segmentation. Combines gate quality and detection confidence.
          >= 0.6  → proceed
          0.3–0.6 → uncertain (review_major territory)
          < 0.3   → abstain

        continuation: "proceed" | "uncertain" | "abstain"
          - "proceed"   : bbox is plausible enough to attempt segmentation
          - "uncertain" : marginal quality; better alternatives should be tried first
          - "abstain"   : not worth segmenting; skip or report localization failure
        """
        x1, y1, x2, y2 = float(bbox_xyxy[0]), float(bbox_xyxy[1]), float(bbox_xyxy[2]), float(bbox_xyxy[3])
        row_sp, col_sp = float(pixel_spacing[0]), float(pixel_spacing[1])

        bbox_w_px = x2 - x1
        bbox_h_px = y2 - y1
        bbox_w_mm = bbox_w_px * col_sp
        bbox_h_mm = bbox_h_px * row_sp
        max_side_mm = max(bbox_w_mm, bbox_h_mm)
        min_side_mm = min(bbox_w_mm, bbox_h_mm)
        aspect_ratio = max_side_mm / max(min_side_mm, 1e-6)

        bbox_area_ratio = None
        if isinstance(image_shape, list) and len(image_shape) >= 2:
            img_area = float(image_shape[0]) * float(image_shape[1])
            if img_area > 0:
                bbox_area_ratio = round((bbox_w_px * bbox_h_px) / img_area, 4)

        reasons: list[str] = []
        # Collect individual flag severity: 0=ok, 1=minor, 2=major, 3=reject
        flags: list[int] = []

        if bbox_w_px <= 0 or bbox_h_px <= 0:
            reasons.append("bbox has zero or negative dimension")
            flags.append(3)

        if max_side_mm > 50:
            reasons.append(f"bbox too large: {bbox_w_mm:.1f}×{bbox_h_mm:.1f} mm")
            flags.append(3)
        elif max_side_mm > 35:
            reasons.append(f"bbox large: {bbox_w_mm:.1f}×{bbox_h_mm:.1f} mm")
            flags.append(2)
        elif max_side_mm > 25:
            reasons.append(f"bbox moderately large: {bbox_w_mm:.1f}×{bbox_h_mm:.1f} mm")
            flags.append(1)

        if 0 < min_side_mm < 1:
            reasons.append(f"bbox extremely narrow: min side {min_side_mm:.1f} mm")
            flags.append(3)
        elif 1 <= min_side_mm < 2:
            reasons.append(f"bbox narrow: min side {min_side_mm:.1f} mm")
            flags.append(1)  # review_minor only

        if aspect_ratio > 5:
            reasons.append(f"severely elongated (aspect ratio {aspect_ratio:.1f}) — likely vessel")
            flags.append(3)
        elif aspect_ratio > 3:
            reasons.append(f"elongated (aspect ratio {aspect_ratio:.1f})")
            flags.append(2)
        elif aspect_ratio > 2:
            reasons.append(f"slightly elongated (aspect ratio {aspect_ratio:.1f})")
            flags.append(1)

        # area_ratio is auxiliary: it can upgrade an existing flag but cannot introduce a new major flag alone
        if bbox_area_ratio is not None:
            if bbox_area_ratio > 0.05:
                reasons.append(f"covers {bbox_area_ratio * 100:.1f}% of image")
                existing_worst = max(flags) if flags else 0
                flags.append(min(existing_worst + 1, 2))  # nudge up by 1, cap at review_major
            elif bbox_area_ratio > 0.02:
                reasons.append(f"covers {bbox_area_ratio * 100:.1f}% of image")
                flags.append(1)

        worst = max(flags) if flags else 0
        if worst >= 3:
            decision = "reject"
        elif worst == 2:
            decision = "review_major"
        elif worst == 1:
            decision = "review_minor"
        else:
            decision = "accept"

        _DECISION_RANK = {"accept": 0, "review_minor": 1, "review_major": 2, "reject": 3}
        decision_rank = _DECISION_RANK[decision]

        num_extra_flags = max(0, len(flags) - 1)
        continuation_score, _ = compute_continuation_score(
            decision=decision,
            prob_score=prob_score,
            num_extra_flags=num_extra_flags,
            num_candidates=num_candidates,
        )

        return {
            "decision": decision,
            "decision_rank": decision_rank,
            "continuation_score": continuation_score,
            "passed": decision != "reject",
            "bbox_w_px": round(bbox_w_px, 1),
            "bbox_h_px": round(bbox_h_px, 1),
            "bbox_w_mm": round(bbox_w_mm, 2),
            "bbox_h_mm": round(bbox_h_mm, 2),
            "max_side_mm": round(max_side_mm, 2),
            "aspect_ratio": round(aspect_ratio, 2),
            "bbox_area_ratio": bbox_area_ratio,
            "reasons": reasons,
        }

    def _tool_roi_plausibility_gate(self, args: dict[str, Any]) -> dict[str, Any]:
        return self._gate_bbox(
            bbox_xyxy=args["bbox_xyxy"],
            pixel_spacing=args["pixel_spacing"],
            image_shape=args.get("image_shape"),
            prob_score=args.get("prob_score"),
            num_candidates=int(args.get("num_candidates", 1)),
        )

    def _tool_select_best_candidate(self, args: dict[str, Any]) -> dict[str, Any]:
        """Sort/filter biomedparse candidates by gate decision; return best usable one."""
        candidates = args["candidates"]
        pixel_spacing = args["pixel_spacing"]
        image_shape = args.get("image_shape")
        max_decision = str(args.get("max_decision", "review_minor"))

        _RANK = {"accept": 0, "review_minor": 1, "review_major": 2, "reject": 3}
        max_rank = _RANK.get(max_decision, 1)

        ranked = []
        for cand in candidates:
            gate = self._gate_bbox(
                bbox_xyxy=cand["bbox"],
                pixel_spacing=pixel_spacing,
                image_shape=image_shape,
            )
            ranked.append({**cand, "gate": gate})

        ranked.sort(key=lambda c: (c["gate"]["decision_rank"], -c.get("score", 0)))

        usable = [c for c in ranked if c["gate"]["decision_rank"] <= max_rank]

        return {
            "selected": usable[0] if usable else None,
            "all_stable": len(usable) == len(ranked),
            "num_usable": len(usable),
            "ranked_candidates": ranked,
        }

    def _tool_pixel_spacing_validator(self, args: dict[str, Any]) -> dict[str, Any]:
        row_spacing, col_spacing = self._parse_spacing(args["pixel_spacing"])
        source = str(args.get("source", "unknown"))
        expected_range = args.get("expected_range_mm", [0.1, 2.0])
        if not isinstance(expected_range, list) or len(expected_range) < 2:
            expected_range = [0.1, 2.0]
        range_min = float(expected_range[0])
        range_max = float(expected_range[1])

        warnings: list[str] = []
        errors: list[str] = []

        if row_spacing <= 0 or col_spacing <= 0:
            errors.append("pixel_spacing must be positive")

        if not (range_min <= row_spacing <= range_max):
            warnings.append(f"row_spacing {row_spacing:.6f} out of expected range [{range_min}, {range_max}]")
        if not (range_min <= col_spacing <= range_max):
            warnings.append(f"col_spacing {col_spacing:.6f} out of expected range [{range_min}, {range_max}]")

        anisotropy_ratio = max(row_spacing, col_spacing) / max(min(row_spacing, col_spacing), 1e-12)
        if anisotropy_ratio > 1.2:
            warnings.append(f"anisotropy ratio is high: {anisotropy_ratio:.3f}")

        if row_spacing > 5 or col_spacing > 5:
            warnings.append("spacing may be in wrong units (possibly cm instead of mm)")
        if row_spacing < 0.01 or col_spacing < 0.01:
            warnings.append("spacing extremely small; check unit scaling")

        is_valid = len(errors) == 0
        quality = "ok"
        if errors:
            quality = "invalid"
        elif warnings:
            quality = "warning"

        return {
            "is_valid": is_valid,
            "quality": quality,
            "pixel_spacing": [row_spacing, col_spacing],
            "source": source,
            "anisotropy_ratio": round(float(anisotropy_ratio), 4),
            "warnings": warnings,
            "errors": errors,
        }

    def _tool_mask_quality_gate(self, args: dict[str, Any]) -> dict[str, Any]:
        mask_path = str(args["mask_path"])
        mask_bin = self._load_mask_array(mask_path)

        min_area_px = float(args.get("min_area_px") or 20.0)
        # Calibrated from 993-sample LIDC data: real masks are almost always 1 component
        max_component_count = int(args.get("max_component_count") or 1)
        # Calibrated from 993-sample LIDC data: best F1=0.445 at threshold=0.85 (diameter-error-delta label, 0px padding)
        min_bbox_iou = float(args.get("min_bbox_iou") or 0.85)
        pixel_spacing = args.get("pixel_spacing")

        source_area_px = args.get("source_area_px")
        source_bbox_xyxy = args.get("source_bbox_xyxy")
        source_fill_ratio_arg = args.get("source_fill_ratio")

        area_px = float(mask_bin.sum())

        component_count_raw, labels = cv2.connectedComponents(mask_bin)
        component_count = int(max(component_count_raw - 1, 0))
        if component_count > 0:
            areas = [int((labels == idx).sum()) for idx in range(1, component_count_raw)]
            largest_component_area = max(areas)
        else:
            largest_component_area = 0

        h, w = mask_bin.shape
        bbox_xyxy = args.get("bbox_xyxy")

        touches_input_roi_border = None
        touches_image_border = bool(
            mask_bin[0, :].any() or mask_bin[-1, :].any() or mask_bin[:, 0].any() or mask_bin[:, -1].any()
        )

        roi_area = None
        bbox_iou = None

        if isinstance(bbox_xyxy, list) and len(bbox_xyxy) >= 4:
            # bbox_xyxy is exclusive: convert to last inclusive pixel for border drawing
            rx1 = max(0, int(bbox_xyxy[0]))
            ry1 = max(0, int(bbox_xyxy[1]))
            rx2 = min(w - 1, int(bbox_xyxy[2]) - 1)
            ry2 = min(h - 1, int(bbox_xyxy[3]) - 1)

            border_mask = np.zeros_like(mask_bin)
            if ry1 <= ry2 and rx1 <= rx2:
                border_mask[ry1, rx1:rx2 + 1] = 1
                border_mask[ry2, rx1:rx2 + 1] = 1
                border_mask[ry1:ry2 + 1, rx1] = 1
                border_mask[ry1:ry2 + 1, rx2] = 1
                touches_input_roi_border = bool((mask_bin & border_mask).any())
                roi_area = max(1, (rx2 - rx1 + 1) * (ry2 - ry1 + 1))

        mask_bbox = self._mask_bbox_xyxy(mask_bin)

        if isinstance(bbox_xyxy, list) and len(bbox_xyxy) >= 4 and mask_bbox is not None:
            bbox_iou = self._bbox_iou_xyxy(
                [float(bbox_xyxy[0]), float(bbox_xyxy[1]), float(bbox_xyxy[2]), float(bbox_xyxy[3])],
                [float(mask_bbox[0]), float(mask_bbox[1]), float(mask_bbox[2]), float(mask_bbox[3])],
            )

        mask_bbox_mm = None
        mask_area_to_roi_area_ratio = None
        mask_fill_ratio_in_mask_bbox = None
        max_mask_bbox_side_mm = None

        if roi_area is not None:
            mask_area_to_roi_area_ratio = round(float(area_px) / roi_area, 4)

        if mask_bbox is not None:
            mx1, my1, mx2, my2 = mask_bbox  # exclusive coords
            mask_bbox_area = max(1, (mx2 - mx1) * (my2 - my1))
            mask_fill_ratio_in_mask_bbox = round(float(area_px) / mask_bbox_area, 4)

            if isinstance(pixel_spacing, list) and len(pixel_spacing) >= 2:
                row_sp = float(pixel_spacing[0])
                col_sp = float(pixel_spacing[1])
                w_mm = (mx2 - mx1) * col_sp
                h_mm = (my2 - my1) * row_sp
                mask_bbox_mm = {
                    "w_mm": round(w_mm, 2),
                    "h_mm": round(h_mm, 2),
                }
                max_mask_bbox_side_mm = round(max(w_mm, h_mm), 2)

        # --- expansion ratios vs. biomedparse source evidence ---
        area_expansion_ratio: float | None = None
        bbox_growth_ratio: float | None = None
        src_fill: float | None = float(source_fill_ratio_arg) if source_fill_ratio_arg is not None else None

        if source_area_px is not None:
            area_expansion_ratio = round(float(area_px) / max(1.0, float(source_area_px)), 4)

        if source_bbox_xyxy is not None and mask_bbox is not None and len(source_bbox_xyxy) >= 4:
            src_w = max(1.0, float(source_bbox_xyxy[2]) - float(source_bbox_xyxy[0]))
            src_h = max(1.0, float(source_bbox_xyxy[3]) - float(source_bbox_xyxy[1]))
            m_w = float(mask_bbox[2] - mask_bbox[0])
            m_h = float(mask_bbox[3] - mask_bbox[1])
            bbox_growth_ratio = round(max(m_w / src_w, m_h / src_h), 4)

        # --- expansion_risk_note: factual description for model reasoning, not a routing instruction ---
        expansion_risk_note: str | None = None
        if area_expansion_ratio is not None:
            bgr_str = f", bbox_growth={bbox_growth_ratio:.2f}x" if bbox_growth_ratio is not None else ""
            if src_fill is not None and src_fill < 0.1 and area_expansion_ratio > 10:
                expansion_risk_note = (
                    f"sparse biomedparse source (fill={src_fill:.3f}) with extreme SAM2 growth "
                    f"({area_expansion_ratio:.1f}x area{bgr_str})"
                )
            elif src_fill is not None and src_fill < 0.3 and area_expansion_ratio > 5:
                expansion_risk_note = (
                    f"sparse source (fill={src_fill:.3f}) with large SAM2 growth "
                    f"({area_expansion_ratio:.1f}x area{bgr_str})"
                )
            elif area_expansion_ratio > 3:
                expansion_risk_note = f"SAM2 area grew {area_expansion_ratio:.1f}x vs biomedparse source{bgr_str}"

        fail_reasons: list[str] = []
        review_reasons: list[str] = []
        decision = "accept"

        if area_px < min_area_px:
            fail_reasons.append(f"small_area: {area_px:.1f} < {min_area_px}")
        if component_count > max_component_count:
            fail_reasons.append(f"too_many_components: {component_count} > {max_component_count}")
        if bbox_iou is not None and bbox_iou < min_bbox_iou:
            fail_reasons.append(f"low_bbox_iou: {bbox_iou:.3f} < {min_bbox_iou}")


        if touches_input_roi_border is True:
            review_reasons.append("mask touches input ROI border")
        if max_mask_bbox_side_mm is not None:
            if max_mask_bbox_side_mm > 50:
                review_reasons.append(f"mask extent very large: max side {max_mask_bbox_side_mm:.1f} mm")
            elif max_mask_bbox_side_mm > 35:
                review_reasons.append(f"mask extent moderately large: max side {max_mask_bbox_side_mm:.1f} mm")
        if mask_area_to_roi_area_ratio is not None and mask_area_to_roi_area_ratio > 0.8:
            review_reasons.append(
                f"mask occupies {mask_area_to_roi_area_ratio * 100:.1f}% of input ROI area"
            )

        if fail_reasons:
            decision = "reject"
        elif review_reasons:
            decision = "review"

        passed = decision != "reject"

        # --- reject_class ---
        reject_class: str | None = None
        if decision == "reject":
            has_too_many = any("too_many_components" in r for r in fail_reasons)
            has_low_iou = any("low_bbox_iou" in r for r in fail_reasons)
            has_small_area = any("small_area" in r for r in fail_reasons)
            if has_low_iou:
                reject_class = "spatial_drift"
            elif has_too_many:
                reject_class = "fragmented"
            elif has_small_area:
                reject_class = "too_small"
            else:
                reject_class = "unclassified"

        # --- review_class ---
        review_class: str | None = None
        if decision == "review":
            has_very_large_extent = any("mask extent very large" in r for r in review_reasons)
            has_moderately_large_extent = any("mask extent moderately large" in r for r in review_reasons)
            has_large_area_ratio = (
                mask_area_to_roi_area_ratio is not None and mask_area_to_roi_area_ratio > 0.8
            )
            tight_roi_only = all(
                r.startswith("mask touches input ROI border")
                or r.startswith("mask occupies")
                for r in review_reasons
            ) if review_reasons else False

            if has_very_large_extent:
                review_class = "very_large_extent"
            elif has_moderately_large_extent:
                review_class = "moderately_large_extent"
            elif tight_roi_only:
                review_class = "tight_roi"
            elif has_large_area_ratio:
                review_class = "large_area_ratio"
            else:
                review_class = "other"

        # A mask can be acceptable for direct measurement even when it still deserves
        # review. Tight crops are common for small nodules, while very large extents
        # should not be treated as measurement-refinement candidates.
        measurement_ready = False
        if decision == "accept":
            measurement_ready = True
        elif decision == "review" and review_class in {"tight_roi", "large_area_ratio"}:
            measurement_ready = True

        return {
            "passed": passed,
            "decision": decision,
            "reject_class": reject_class,
            "review_class": review_class,
            "measurement_ready": measurement_ready,
            "metrics": {
                "area_px": area_px,
                "component_count": component_count,
                "largest_component_area": largest_component_area,
                "touches_input_roi_border": touches_input_roi_border,
                "touches_image_border": touches_image_border,
                "bbox_iou": None if bbox_iou is None else round(float(bbox_iou), 4),
                "mask_bbox_xyxy": mask_bbox,
                "mask_bbox_mm": mask_bbox_mm,
                "max_mask_bbox_side_mm": max_mask_bbox_side_mm,
                "mask_area_to_roi_area_ratio": mask_area_to_roi_area_ratio,
                "mask_fill_ratio_in_mask_bbox": mask_fill_ratio_in_mask_bbox,
                "source_fill_ratio": src_fill,
                "area_expansion_ratio": area_expansion_ratio,
                "bbox_growth_ratio": bbox_growth_ratio,
                "expansion_risk_note": expansion_risk_note,
            },
            "fail_reasons": fail_reasons,
            "review_reasons": review_reasons,
        }

    def _tool_multi_method_consensus(self, args: dict[str, Any]) -> dict[str, Any]:
        mask_path = str(args["mask_path"])
        row_spacing, col_spacing = self._parse_spacing(args["pixel_spacing"])
        consensus_method = str(args.get("consensus_method", "median")).strip().lower()
        if consensus_method not in {"median", "mean"}:
            consensus_method = "median"

        mask_bin = self._load_mask_array(mask_path)
        points_xy = MeasurementTool._extract_boundary_points(mask_bin > 0)
        p1, p2, feret_px = MeasurementTool._longest_pair(points_xy)
        feret_mm = float(
            np.sqrt(((float(p2[0]) - float(p1[0])) * col_spacing) ** 2 + ((float(p2[1]) - float(p1[1])) * row_spacing) ** 2)
        )

        contour = _extract_contour(mask_bin)
        rect = cv2.minAreaRect(contour)
        rect_w, rect_h = float(rect[1][0]), float(rect[1][1])
        min_rect_major_px = max(rect_w, rect_h)

        spacing_mean = float((row_spacing + col_spacing) / 2.0)
        min_rect_major_mm = min_rect_major_px * spacing_mean

        ellipse_major_px = None
        ellipse_major_mm = None
        if len(contour) >= 5:
            ellipse = cv2.fitEllipse(contour)
            axis_a, axis_b = float(ellipse[1][0]), float(ellipse[1][1])
            ellipse_major_px = max(axis_a, axis_b)
            ellipse_major_mm = ellipse_major_px * spacing_mean

        method_mm_pairs: list[tuple[str, float]] = [
            ("feret", float(feret_mm)),
            ("minAreaRect_major", float(min_rect_major_mm)),
        ]
        if ellipse_major_mm is not None:
            method_mm_pairs.append(("ellipse_major", float(ellipse_major_mm)))

        mm_values = np.array([item[1] for item in method_mm_pairs], dtype=np.float64)
        if consensus_method == "mean":
            consensus_mm = float(mm_values.mean())
        else:
            consensus_mm = float(np.median(mm_values))

        std_mm = float(mm_values.std(ddof=0))
        n = max(len(mm_values), 1)
        ci95_half_width = float(1.96 * std_mm / np.sqrt(n))

        return {
            "consensus_method": consensus_method,
            "consensus_mm": round(consensus_mm, 4),
            "uncertainty_std_mm": round(std_mm, 4),
            "ci95_mm": [round(consensus_mm - ci95_half_width, 4), round(consensus_mm + ci95_half_width, 4)],
            "methods": {
                "feret": {"diameter_px": round(float(feret_px), 4), "diameter_mm": round(float(feret_mm), 4)},
                "minAreaRect_major": {
                    "diameter_px": round(float(min_rect_major_px), 4),
                    "diameter_mm": round(float(min_rect_major_mm), 4),
                },
                "ellipse_major": {
                    "diameter_px": None if ellipse_major_px is None else round(float(ellipse_major_px), 4),
                    "diameter_mm": None if ellipse_major_mm is None else round(float(ellipse_major_mm), 4),
                },
            },
            "notes": [
                "minAreaRect/ellipse mm use mean spacing approximation",
                "feret mm uses anisotropic spacing-aware endpoint distance",
            ],
        }
