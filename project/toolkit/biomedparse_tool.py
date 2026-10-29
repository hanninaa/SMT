"""BiomedParse text-prompted lesion-bbox tool.

Intended chain:
    biomedparse(image_path, captions?)
                    │
                    ▼
          bbox [x1, y1, x2, y2]
                    │
                    ▼
    SAM2(image_path=..., bbox=...)

``captions`` is optional. When omitted the tool looks up a pre-extracted
site caption from an in-process index (populated via
``configure_site_index``). This keeps caption hints out of the agent's
message flow — the agent decides whether to call the tool; the hint is
only consulted once the call is made.

Calls the local BiomedParse FastAPI service (see `start_biomedparse_server.sh`,
default `BIOMEDPARSE_BASE_URL=http://127.0.0.1:6061`) to obtain a probability
mask, then derives the lesion region's tight bounding box so the downstream
SAM2 call can consume it directly.
"""
from __future__ import annotations

import io
import json
import os
import re
from typing import Any

import numpy as np
import requests
from PIL import Image, ImageDraw
from qwen_agent.tools import TOOL_REGISTRY
from qwen_agent.tools.base import BaseTool, register_tool
from .measurement_toolbox_mcp import compute_continuation_score as _compute_gate_score


BIOMEDPARSE_BASE_URL = os.getenv("BIOMEDPARSE_BASE_URL", "http://127.0.0.1:6061")

# ---------------------------------------------------------------------------
# Site-caption index (populated at runtime via configure_site_index)
# ---------------------------------------------------------------------------

_SITE_INDEX: dict[int, str] = {}
_IMAGE_PATH_INDEX: dict[str, str] = {}
_WORK_DIR: str | None = None

_SAMPLE_INDEX_RE = re.compile(r"^(\d+)_")


def configure_work_dir(work_dir: str) -> None:
    """Set a global output directory for overlay PNGs and mask npz files.

    When set, all biomedparse outputs are written here instead of next to the
    input image. Call this once at agent startup to keep baseline_png clean.
    """
    global _WORK_DIR
    _WORK_DIR = os.path.abspath(work_dir)
    os.makedirs(_WORK_DIR, exist_ok=True)


def configure_site_index(
    site_index: dict[int, str],
    image_path_index: dict[str, str] | None = None,
) -> None:
    """Populate the in-process caption index used by BiomedParseTool.

    Call this once at agent startup (after loading the site-caption JSONL via
    ``toolkit.pre_localize.load_site_index``).  The tool will fall back to
    this index when the caller omits ``captions``.

    Args:
        site_index: {sample_index -> site_caption} mapping.
        image_path_index: optional {image_path -> site_caption} for direct
            lookup when the filename prefix cannot be parsed.
    """
    global _SITE_INDEX, _IMAGE_PATH_INDEX
    _SITE_INDEX = dict(site_index)
    _IMAGE_PATH_INDEX = dict(image_path_index or {})


def _caption_for_image(image_path: str) -> str | None:
    """Return a site caption for *image_path* from the configured index."""
    if not _SITE_INDEX and not _IMAGE_PATH_INDEX:
        return None
    if image_path in _IMAGE_PATH_INDEX:
        return _IMAGE_PATH_INDEX[image_path]
    basename = os.path.basename(image_path)
    m = _SAMPLE_INDEX_RE.match(basename)
    if m:
        try:
            idx = int(m.group(1))
            if idx in _SITE_INDEX:
                return _SITE_INDEX[idx]
        except ValueError:
            pass
    return None


_GATE_RANK = {"accept": 0, "review_minor": 1, "review_major": 2, "reject": 3}


def _gate_rank(bbox: list[int], pixel_spacing: list[float], image_shape: list[int] | None) -> int:
    """Lightweight gate: returns decision_rank (0=accept … 3=reject) for a bbox."""
    x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    row_sp, col_sp = float(pixel_spacing[0]), float(pixel_spacing[1])
    w_mm = (x2 - x1) * col_sp
    h_mm = (y2 - y1) * row_sp
    max_side = max(w_mm, h_mm)
    min_side = min(w_mm, h_mm)
    aspect = max_side / max(min_side, 1e-6)

    flags: list[int] = []
    if (x2 - x1) <= 0 or (y2 - y1) <= 0:
        return 3
    if max_side > 50:
        flags.append(3)
    elif max_side > 35:
        flags.append(2)
    elif max_side > 25:
        flags.append(1)
    if min_side < 1:
        flags.append(3)
    elif min_side < 2:
        flags.append(1)
    if aspect > 5:
        flags.append(3)
    elif aspect > 3:
        flags.append(2)
    elif aspect > 2:
        flags.append(1)
    if image_shape:
        ratio = ((x2 - x1) * (y2 - y1)) / max(float(image_shape[0]) * float(image_shape[1]), 1)
        if ratio > 0.05:
            existing = max(flags) if flags else 0
            flags.append(min(existing + 1, 2))
        elif ratio > 0.02:
            flags.append(1)
    worst = max(flags) if flags else 0
    if worst >= 3:
        return 3
    return worst


def _binarize(mask: np.ndarray, threshold: float) -> np.ndarray:
    m = mask.astype(np.float32)
    if np.nanmax(m) <= 1.0 and np.nanmin(m) >= 0.0:
        return (m > threshold).astype(np.uint8)
    return (m > 0.0).astype(np.uint8)


def _largest_component_bbox(mask_bin: np.ndarray) -> tuple[list[int] | None, int, int]:
    """Return (bbox, component_count, largest_area). bbox = [x1,y1,x2,y2] inclusive-exclusive."""
    components = _top_k_component_bboxes(mask_bin, k=1)
    if not components:
        return None, 0, 0
    try:
        import cv2
        num_labels, _, _, _ = cv2.connectedComponentsWithStats(mask_bin.astype(np.uint8), connectivity=8)
        total_count = max(num_labels - 1, 0)
    except ImportError:
        total_count = 1
    return components[0]["bbox"], total_count, components[0]["area_px"]

def _top_k_component_bboxes(mask_bin: np.ndarray, k: int = 3, prob_mask: np.ndarray | None = None) -> list[dict]:
    """Return top-k connected components, each as {bbox, area_px, score}.

    Sorted by mean probability within each component (prob_mask must be provided).
    Falls back to area-based sorting when prob_mask is absent.
    """
    if mask_bin.sum() == 0:
        return []

    try:
        import cv2
    except ImportError:
        cv2 = None

    if cv2 is not None:
        num_labels, labels, stats, _centroids = cv2.connectedComponentsWithStats(
            mask_bin.astype(np.uint8), connectivity=8
        )
        if num_labels <= 1:
            return []
        components = []
        for lbl in range(1, num_labels):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            x = int(stats[lbl, cv2.CC_STAT_LEFT])
            y = int(stats[lbl, cv2.CC_STAT_TOP])
            w = int(stats[lbl, cv2.CC_STAT_WIDTH])
            h = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            if prob_mask is not None:
                component_pixels = prob_mask[labels == lbl]
                score = float(component_pixels.mean()) if component_pixels.size else 0.0
            else:
                score = float(area)
            components.append({"bbox": [x, y, x + w, y + h], "area_px": area, "score": round(score, 4)})
        components.sort(key=lambda c: c["score"], reverse=True)
        return components[:k]

    # Fallback: treat all foreground as one component
    ys, xs = np.where(mask_bin > 0)
    bbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
    score = float(prob_mask[mask_bin > 0].mean()) if prob_mask is not None else float(mask_bin.sum())
    return [{"bbox": bbox, "area_px": int(mask_bin.sum()), "score": round(score, 4)}]


def _union_bbox(mask_bin: np.ndarray) -> list[int] | None:
    if mask_bin.sum() == 0:
        return None
    ys, xs = np.where(mask_bin > 0)
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def _pad_and_clip(bbox: list[int], padding: int, width: int, height: int) -> list[int]:
    x1, y1, x2, y2 = bbox
    x1 = max(0, x1 - padding)
    y1 = max(0, y1 - padding)
    x2 = min(width, x2 + padding)
    y2 = min(height, y2 + padding)
    if x2 <= x1:
        x2 = min(width, x1 + 1)
    if y2 <= y1:
        y2 = min(height, y1 + 1)
    return [x1, y1, x2, y2]


def _render_bbox_overlay(
    image_path: str,
    mask_bin: np.ndarray,
    bbox: list[int],
    overlay_path: str,
    alpha: float = 0.3,
) -> None:
    _render_candidates_overlay(image_path, mask_bin, [{"bbox": bbox}], overlay_path, alpha)


def _render_candidates_overlay(
    image_path: str,
    mask_bin: np.ndarray,
    candidates: list[dict],
    overlay_path: str,
    alpha: float = 0.3,
) -> None:
    image = Image.open(image_path).convert("RGB")
    image_np = np.array(image)

    if mask_bin.shape != image_np.shape[:2]:
        mask_bin = np.array(
            Image.fromarray((mask_bin.astype(np.uint8) * 255)).resize(
                (image_np.shape[1], image_np.shape[0]), Image.NEAREST
            )
        )
        mask_bin = (mask_bin > 0).astype(np.uint8)

    tinted = image_np.copy()
    tinted[mask_bin == 1] = [255, 0, 0]
    blended = (image_np * (1 - alpha) + tinted * alpha).astype(np.uint8)
    blended_img = Image.fromarray(blended)
    draw = ImageDraw.Draw(blended_img)

    _CANDIDATE_COLORS = [(0, 255, 0), (255, 165, 0), (0, 120, 255), (255, 0, 255)]
    for rank, cand in enumerate(candidates):
        color = _CANDIDATE_COLORS[rank % len(_CANDIDATE_COLORS)]
        x1, y1, x2, y2 = cand["bbox"]
        # PIL draw.rectangle uses inclusive endpoints; convert from exclusive [x2,y2)
        draw.rectangle([x1, y1, x2 - 1, y2 - 1], outline=color, width=2)
        draw.text((x1 + 3, y1 + 3), str(rank), fill=color)
    blended_img.save(overlay_path)


@register_tool("biomedparse")
class BiomedParseTool(BaseTool):
    description = (
        """
  Image-based lesion localizer. Returns top-k lesion bbox candidates ranked by mean probability
  score, plus the selected top-1 bbox for direct use. Use top_k > 1 when the top-1 result looks
  implausible so that alternative candidates are available for validation.
        """
    )
    parameters = {
        "type": "object",
        "properties": {
            "image_path": {
                "type": "string",
                "description": "Absolute path to the medical image (PNG/JPG).",
            },
            "captions": {
                "type": "string",
                "description": (
                    "Free-text target description, e.g. 'left lower lobe pulmonary nodule'. "
                    "Optional — when omitted the tool looks up a pre-loaded site-caption "
                    "index keyed by sample_index (the leading digits of the image filename). "
                    "Falls back to 'pulmonary nodule' if no caption is found."
                ),
            },
            "top_k": {
                "type": "integer",
                "description": (
                    "Number of candidate connected components to return, ranked by mean "
                    "probability score (default 1). Set to 3 when the top-1 bbox is rejected "
                    "or suspicious, so alternative candidates are available."
                ),
            },
            "threshold": {
                "type": "number",
                "description": "Probability threshold for binarizing the mask (default 0.5).",
            },
            "padding": {
                "type": "integer",
                "description": "Pixels to expand each candidate bbox on each side (default 0).",
            },
            "save_overlay_path": {
                "type": "string",
                "description": (
                    "Optional absolute path to write a debug overlay PNG. "
                    "If omitted, an overlay is written next to the image."
                ),
            },
            "pixel_spacing": {
                "type": "array",
                "items": {"type": "number"},
                "minItems": 2,
                "maxItems": 2,
                "description": "[row_spacing, col_spacing] in mm/px. When provided, candidate gate uses mm-based size checks for more accurate ranking.",
            },
            "save_mask_path": {
                "type": "string",
                "description": (
                    "Optional absolute path to save the binary probability mask as .npz "
                    "(key: 'masks', shape [1, H, W]). When provided, the npz path is "
                    "returned as `mask_npz_path` and can be passed directly to zoom_in_lesion."
                ),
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
            return json.dumps(
                {"error": f"`image_path` must be absolute: {image_path}"}, ensure_ascii=False
            )
        if not os.path.exists(image_path):
            return json.dumps(
                {"error": f"image_path not found: {image_path}"}, ensure_ascii=False
            )

        captions = str(args.get("captions", "")).strip()
        if not captions:
            captions = _caption_for_image(image_path) or "pulmonary nodule"

        top_k = max(1, int(args.get("top_k", 1)))
        threshold = float(args.get("threshold", 0.5))
        padding = max(0, int(args.get("padding", 0)))

        try:
            response = requests.post(
                f"{BIOMEDPARSE_BASE_URL}/biomedparse_npy",
                json={"image_path": image_path, "captions": captions},
                timeout=120,
            )
        except requests.RequestException as exc:
            return json.dumps(
                {"error": f"BiomedParse request failed: {exc}"}, ensure_ascii=False
            )

        if response.status_code != 200:
            return json.dumps(
                {
                    "error": "BiomedParse request failed",
                    "status_code": response.status_code,
                    "text": response.text[:500],
                },
                ensure_ascii=False,
            )

        try:
            pred_mask = np.load(io.BytesIO(response.content), allow_pickle=False)
        except Exception as exc:
            return json.dumps(
                {"error": f"Failed to parse mask bytes: {exc}"}, ensure_ascii=False
            )

        if pred_mask.ndim > 2:
            pred_mask = np.squeeze(pred_mask)
        if pred_mask.ndim != 2:
            return json.dumps(
                {
                    "error": f"Unexpected mask ndim after squeeze: {pred_mask.ndim}",
                    "shape": list(pred_mask.shape),
                },
                ensure_ascii=False,
            )

        mask_bin = _binarize(pred_mask, threshold=threshold)
        height, width = mask_bin.shape
        prob_peak = float(pred_mask.max()) if pred_mask.size else 0.0
        foreground_pixels = int(mask_bin.sum())

        raw_candidates = _top_k_component_bboxes(mask_bin, k=top_k, prob_mask=pred_mask)

        if not raw_candidates:
            return json.dumps(
                {
                    "ok": False,
                    "tool": "biomedparse",
                    "image_path": image_path,
                    "image_shape": [height, width],
                    "captions": captions,
                    "threshold": threshold,
                    "prob_peak": prob_peak,
                    "foreground_pixels": foreground_pixels,
                    "bbox": None,
                    "error": (
                        "BiomedParse returned an empty mask for the given captions. "
                        "Try a different description or lower the threshold."
                    ),
                },
                ensure_ascii=False,
            )

        # Build padded candidate list with gate annotation
        pixel_spacing = args.get("pixel_spacing") or [1.0, 1.0]
        image_shape = [height, width]
        num_cands = len(raw_candidates)
        _rank_to_decision = {0: "accept", 1: "review_minor", 2: "review_major", 3: "reject"}
        candidates_out = []
        for bio_rank, cand in enumerate(raw_candidates):
            support_bbox = cand["bbox"]  # tight (unpadded) component bbox
            sb_w = support_bbox[2] - support_bbox[0]
            sb_h = support_bbox[3] - support_bbox[1]
            support_fill_ratio = round(float(cand["area_px"]) / max(1, sb_w * sb_h), 4)

            padded_bbox = _pad_and_clip(support_bbox, padding=padding, width=width, height=height)
            gr = _gate_rank(padded_bbox, pixel_spacing, image_shape)
            decision_str = _rank_to_decision.get(gr, "reject")
            gate_score, _ = _compute_gate_score(
                decision=decision_str,
                prob_score=cand["score"],
                num_extra_flags=0,
                num_candidates=num_cands,
            )
            candidates_out.append({
                "biomedparse_rank": bio_rank,
                "bbox": padded_bbox,
                "area_px": int(cand["area_px"]),
                "score": float(cand["score"]),
                "support_bbox_xyxy": support_bbox,
                "support_fill_ratio": support_fill_ratio,
                "gate_decision": decision_str,
                "gate_rank": gr,
                "gate_score": round(gate_score, 4),
            })

        # Sort by gate quality asc, then gate_score desc, then prob score desc
        candidates_out.sort(key=lambda c: (c["gate_rank"], -c["gate_score"], -c["score"]))
        for i, cand in enumerate(candidates_out):
            cand["rank"] = i

        has_accept_candidate = any(c["gate_rank"] == 0 for c in candidates_out)
        has_review_candidate = any(c["gate_rank"] in (1, 2) for c in candidates_out)
        best_gate_rank = candidates_out[0]["gate_rank"] if candidates_out else None

        recommended_accept = next((c for c in candidates_out if c["gate_rank"] == 0), None)
        recommended_review_minor = next((c for c in candidates_out if c["gate_rank"] == 1), None)
        recommended_review_major = next((c for c in candidates_out if c["gate_rank"] == 2), None)

        if recommended_accept is not None:
            recommended = recommended_accept
            bbox = recommended["bbox"]
            selection_reason = "accept_candidate"
        elif recommended_review_minor is not None:
            recommended = recommended_review_minor
            bbox = recommended["bbox"]
            selection_reason = "review_minor_candidate"
        elif recommended_review_major is not None:
            # Surface the candidate for model reasoning, but do not present it as a
            # default bbox to continue segmentation on autopilot.
            recommended = recommended_review_major
            bbox = None
            selection_reason = "review_major_candidate_requires_judgment"
        else:
            recommended = None
            bbox = None
            selection_reason = "all_candidates_reject" if candidates_out else "no_candidates"

        img_base = os.path.splitext(os.path.basename(image_path))[0]
        default_dir = _WORK_DIR or os.path.dirname(os.path.abspath(image_path))

        overlay_path_arg = args.get("save_overlay_path")
        overlay_path = os.path.abspath(str(overlay_path_arg)) if overlay_path_arg else os.path.join(default_dir, f"{img_base}_biomedparse_bbox.png")

        overlay_dir = os.path.dirname(overlay_path)
        if overlay_dir:
            os.makedirs(overlay_dir, exist_ok=True)

        overlay_info: dict[str, Any] = {"overlay_path": overlay_path}
        try:
            _render_candidates_overlay(
                image_path=image_path,
                mask_bin=mask_bin,
                candidates=[{"bbox": c["bbox"]} for c in candidates_out],
                overlay_path=overlay_path,
            )
        except Exception as exc:
            overlay_info = {"overlay_error": str(exc)}

        save_mask_path_arg = args.get("save_mask_path")
        mask_npz_path = os.path.abspath(str(save_mask_path_arg)) if save_mask_path_arg else os.path.join(default_dir, f"{img_base}_biomedparse_mask.npz")
        os.makedirs(os.path.dirname(mask_npz_path) or ".", exist_ok=True)
        np.savez(mask_npz_path, masks=mask_bin[None, ...].astype(np.float32))

        return json.dumps(
            {
                "ok": True,
                "tool": "biomedparse",
                "image_path": image_path,
                "image_shape": [height, width],
                "captions": captions,
                "top_k": top_k,
                "threshold": threshold,
                "prob_peak": prob_peak,
                "foreground_pixels": foreground_pixels,
                "bbox": bbox,
                "best_gate_rank": best_gate_rank,
                "has_accept_candidate": has_accept_candidate,
                "has_review_candidate": has_review_candidate,
                "selection_reason": selection_reason,
                "recommended_candidate": recommended,
                "all_candidates": candidates_out,
                "mask_npz_path": mask_npz_path,
                "visualization": overlay_info,
                "image": overlay_info.get("overlay_path"),
            },
            ensure_ascii=False,
        )


def register_biomedparse_tool() -> None:
    TOOL_REGISTRY.pop("biomedparse", None)
    register_tool("biomedparse")(BiomedParseTool)
