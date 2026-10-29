import base64
import csv
import io
import json
import os
import re
import time
from pathlib import Path

from openai import OpenAI
from PIL import Image



# All of the following are env-overridable so the same script can run the
# overhead subset (BASELINE_CSV_PATH=overhead_subset150.csv, MAX_SAMPLES=) under
# a dedicated billing key (AGENT_API_KEY) without editing the file.
BASELINE_CSV_PATH = Path(os.getenv("BASELINE_CSV_PATH",
    "./data/output/match/ct_lung_dataset/baseline_input.csv"))
CT_SERIES_JSON_PATH = Path("./data/ct_lung_dataset/match/ct_lung_series.json")
MODEL_NAME = os.getenv("AGENT_MODEL", "qwen2.5-vl-7b-instruct")  # e.g. gpt-5.4-mini / gemini-3-flash-preview
OUTPUT_JSONL_PATH = Path(os.getenv("OUTPUT_JSONL_PATH",
    "./project/lidc/agent_runs/eval_baseline_minimal_1.jsonl"))
START_INDEX = int(os.getenv("START_INDEX", "0"))
_max_samples_env = os.getenv("MAX_SAMPLES", "10")  # set MAX_SAMPLES= (empty) to run the whole CSV
MAX_SAMPLES = None if _max_samples_env.strip().lower() in {"", "none", "all"} else int(_max_samples_env)
PNG_PATH_FALLBACK_OLD_ROOT = Path("./project/lidc")
PNG_PATH_FALLBACK_NEW_ROOT = Path("./data/output/match")

def _reasoning_kwargs() -> dict:
    """Per-model reasoning config from env, to match each paper main run:
      DISABLE_THINKING=1      -> extra_body {enable_thinking: False}  (Qwen3.5: off)
      THINKING_LEVEL=minimal  -> extra_body {thinking_config: ...}    (Gemini: minimal)
      AGENT_REASONING_EFFORT  -> reasoning_effort=<v>                 (GPT)
    Only whatever is set is sent, so other models are unaffected."""
    kw: dict = {}
    eb: dict = {}
    if os.getenv("DISABLE_THINKING", "0").lower() in {"1", "true", "yes"}:
        eb["enable_thinking"] = False
    tl = os.getenv("THINKING_LEVEL")
    if tl:
        eb["thinking_config"] = {"thinking_level": tl, "include_thoughts": False}
    if eb:
        kw["extra_body"] = eb
    eff = os.getenv("AGENT_REASONING_EFFORT")
    if eff and eff.lower() not in {"default", "unset"}:
        kw["reasoning_effort"] = eff
    return kw


def _to_float(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _load_rows_from_csv(csv_path: Path) -> list[dict[str, str]]:
    if not csv_path.exists():
        raise FileNotFoundError(f"baseline_input.csv not found: {csv_path}")

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        raise ValueError(f"No rows found in {csv_path}")

    return rows


def _resolve_png_path(csv_path: Path, row: dict[str, str]) -> Path:
    png_path_raw = row.get("png_path", "")
    if not png_path_raw:
        raise ValueError("png_path is empty in CSV row")

    project_dir = csv_path.parents[2]
    png_path = Path(png_path_raw)
    candidate_paths: list[Path] = []

    if not png_path.is_absolute():
        candidate_paths.append((project_dir / png_path).resolve())
    else:
        candidate_paths.append(png_path)

    if png_path.is_absolute():
        try:
            rel = png_path.relative_to(PNG_PATH_FALLBACK_OLD_ROOT)
            candidate_paths.append((PNG_PATH_FALLBACK_NEW_ROOT / rel).resolve())
        except ValueError:
            pass

    for candidate in candidate_paths:
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        "PNG path from csv does not exist. "
        f"raw={png_path_raw}, checked={[str(p) for p in candidate_paths]}"
    )


def _parse_measurement_summary(text: str) -> tuple[float | None, float | None]:
    # Expected format: MEASUREMENT_SUMMARY: 12.3 px, 8.17 mm
    match = re.search(
        r"MEASUREMENT_SUMMARY:\s*([+-]?\d+(?:\.\d+)?)\s*px\s*,\s*([+-]?\d+(?:\.\d+)?)\s*mm",
        text,
    )
    if not match:
        return None, None
    return _to_float(match.group(1)), _to_float(match.group(2))


def _mean_spacing_mm(row_spacing_mm: float, col_spacing_mm: float) -> float:
    return (row_spacing_mm + col_spacing_mm) / 2.0


def _build_user_prompt(
    input_report: str,
    row_spacing_mm: float,
    col_spacing_mm: float,
    img_width: int,
    img_height: int,
) -> str:
    return f"""Preliminary Report:
{input_report}

Metadata:
Row Spacing: {row_spacing_mm} mm
Col Spacing: {col_spacing_mm} mm
Image size: {img_width}×{img_height} pixels (width×height)
Coordinate system: origin at top-left; x in [0, {img_width}), y in [0, {img_height})

Task:
Update the report for this slice and include the largest nodule measurement as:
<diameter_px> px (<diameter_mm> mm).

Mandatory final line:
MEASUREMENT_SUMMARY: [diameter_px] px, [diameter_mm] mm
"""

def _format_duration(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _print_progress(
    current_done: int,
    total_to_process: int,
    success_count: int,
    error_count: int,
    start_time: float,
    last_status: str,
) -> None:
    if total_to_process <= 0:
        return

    elapsed = time.time() - start_time
    speed = current_done / elapsed if elapsed > 0 else 0.0
    remaining = max(0, total_to_process - current_done)
    eta_seconds = (remaining / speed) if speed > 0 else 0.0
    percent = (current_done / total_to_process) * 100.0

    line = (
        f"\r[progress] {current_done}/{total_to_process} ({percent:6.2f}%)"
        f" | ok={success_count} err={error_count}"
        f" | elapsed={_format_duration(elapsed)}"
        f" | eta={_format_duration(eta_seconds)}"
        f" | last={last_status}"
    )

    if current_done >= total_to_process:
        print(line, flush=True)
    else:
        print(line, end="", flush=True)


def _extract_chat_text(response: object) -> str:
    choices = getattr(response, "choices", None)
    if not choices:
        response_id = getattr(response, "id", None)
        raise RuntimeError(f"ChatCompletion has no choices. response_id={response_id}")

    first_choice = choices[0]
    message = getattr(first_choice, "message", None)
    content = getattr(message, "content", None)

    if isinstance(content, str) and content.strip():
        return content

    if isinstance(content, list):
        text_chunks: list[str] = []
        for item in content:
            item_type = getattr(item, "type", None)
            item_text = getattr(item, "text", None)
            if item_type in ("text", "output_text") and isinstance(item_text, str) and item_text.strip():
                text_chunks.append(item_text)
        if text_chunks:
            return "\n".join(text_chunks)

    finish_reason = getattr(first_choice, "finish_reason", None)
    response_id = getattr(response, "id", None)
    raise RuntimeError(
        "ChatCompletion contains no text content. "
        f"response_id={response_id}, finish_reason={finish_reason}"
    )

# Optional preliminary report text.
INPUT_REPORT = "A pulmonary nodule is noted in the lung field on this slice."

client = OpenAI(
    api_key=os.getenv("AGENT_API_KEY") or os.getenv("OPENAI_API_KEY")
        or "",
    base_url=os.getenv("AGENT_MODEL_SERVER", "https://api.openai.com/v1")
)

system_prompt = """You are a Senior Thoracic Radiologist.

  Analyze one axial lung-window CT slice and identify only the single largest visible pulmonary nodule in
  this slice.

  Output only JSON in this format:
  {
    "largest_nodule_bbox": [x1, y1, x2, y2],
    "diameter_mm": <number>,
    "finding": "<short description>"
  }

  Rules:
  - `largest_nodule_bbox` must use pixel coordinates on the original image in the format [x1, y1, x2, y2].
  - The image origin is the top-left corner.
  - x increases to the right, y increases downward.
  - `diameter_mm` is the maximum in-plane diameter of the same nodule, reported in millimeters.
  - The bbox and the measurement must refer to the same lesion.
  - Laterality refers to the patient’s anatomical right/left, not the viewer’s screen right/left.
  - If no pulmonary nodule is confidently measurable, output:
  {
    "largest_nodule_bbox": null,
    "diameter_mm": null,
    "finding": "no confidently measurable pulmonary nodule"
  }
  - Do not output any prose outside the JSON.

"""


rows = _load_rows_from_csv(BASELINE_CSV_PATH)
end_index = len(rows) if MAX_SAMPLES is None else min(len(rows), START_INDEX + MAX_SAMPLES)

if START_INDEX < 0 or START_INDEX >= len(rows):
    raise IndexError(f"START_INDEX out of range: {START_INDEX}, valid range is [0, {len(rows) - 1}]")

OUTPUT_JSONL_PATH.parent.mkdir(parents=True, exist_ok=True)

success_count = 0
error_count = 0
total_to_process = end_index - START_INDEX
run_start_time = time.time()

with OUTPUT_JSONL_PATH.open("w", encoding="utf-8") as out_f:
    for sample_index in range(START_INDEX, end_index):
        row = rows[sample_index]
        row_spacing = _to_float(row.get("row_spacing_mm"))
        col_spacing = _to_float(row.get("col_spacing_mm"))
        gt_diameter_px = _to_float(row.get("diameter_px_maxchord"))
        gt_diameter_mm = _to_float(row.get("diameter_mm_maxchord"))

        try:
            if row_spacing is None or col_spacing is None:
                raise ValueError("Invalid row/col spacing in CSV row")

            image_path = _resolve_png_path(BASELINE_CSV_PATH, row)

            with image_path.open("rb") as image_file:
                raw_bytes = image_file.read()
            b64_image = base64.b64encode(raw_bytes).decode("utf-8")
            img_w, img_h = Image.open(io.BytesIO(raw_bytes)).size

            user_prompt = _build_user_prompt(
                INPUT_REPORT, row_spacing, col_spacing, img_w, img_h
            )

            _t0 = time.perf_counter()
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": user_prompt},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/png;base64,{b64_image}"},
                            },
                        ],
                    },
                ],
                **_reasoning_kwargs(),
            )

            llm_time_s = round(time.perf_counter() - _t0, 4)
            _usage = getattr(response, "usage", None)

            msg = response.choices[0].message
            print("HAS_REASONING:", bool(getattr(msg, "reasoning_content", None)))
            print("HAS_THINK_TAG:", "<think>" in (msg.content or ""))


            model_output = _extract_chat_text(response)
            pred_px, pred_mm = _parse_measurement_summary(model_output)
            pixel_spacing_mean_mm = _mean_spacing_mm(row_spacing, col_spacing)

            pred_mm_recomputed = None if pred_px is None else round(pred_px * pixel_spacing_mean_mm, 2)
            gt_mm_recomputed = None if gt_diameter_px is None else round(gt_diameter_px * pixel_spacing_mean_mm, 6)
            pred_mm_formula_error = (
                None
                if pred_mm is None or pred_mm_recomputed is None
                else round(pred_mm - pred_mm_recomputed, 6)
            )
            gt_mm_formula_error = (
                None
                if gt_diameter_mm is None or gt_mm_recomputed is None
                else round(gt_diameter_mm - gt_mm_recomputed, 6)
            )

            result = {
                "sample_index": sample_index,
                "orig_sample_index": row.get("orig_sample_index"),
                "size_bucket": row.get("size_bucket"),
                "image_path": str(image_path),
                "row_spacing_mm": row_spacing,
                "col_spacing_mm": col_spacing,
                "gt_diameter_px_maxchord": gt_diameter_px,
                "gt_diameter_mm_maxchord": gt_diameter_mm,
                "pred_diameter_px": pred_px,
                "pred_diameter_mm": pred_mm,
                "model_output_text": model_output,
                "llm_time_s": llm_time_s,
                "prompt_tokens": getattr(_usage, "prompt_tokens", None),
                "completion_tokens": getattr(_usage, "completion_tokens", None),
                "status": "ok",
            }
            success_count += 1
            last_status = "ok"
        except Exception as exc:
            result = {
                "sample_index": sample_index,
                "orig_sample_index": row.get("orig_sample_index"),
                "size_bucket": row.get("size_bucket"),
                "image_path": row.get("png_path", ""),
                "row_spacing_mm": row_spacing,
                "col_spacing_mm": col_spacing,
                "pixel_spacing_mean_mm": None
                if row_spacing is None or col_spacing is None
                else _mean_spacing_mm(row_spacing, col_spacing),
                "gt_diameter_px_maxchord": gt_diameter_px,
                "gt_diameter_mm_maxchord": gt_diameter_mm,
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
            }
            error_count += 1
            last_status = "error"

        out_f.write(json.dumps(result, ensure_ascii=True) + "\n")
        out_f.flush()
        done = sample_index - START_INDEX + 1
        _print_progress(
            current_done=done,
            total_to_process=total_to_process,
            success_count=success_count,
            error_count=error_count,
            start_time=run_start_time,
            last_status=last_status,
        )

print("\n=== Batch Summary ===")
print(f"processed: {end_index - START_INDEX}")
print(f"success: {success_count}")
print(f"error: {error_count}")
print(f"saved: {OUTPUT_JSONL_PATH}")