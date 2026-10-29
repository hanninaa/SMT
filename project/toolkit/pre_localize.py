"""Offline site-caption extraction + runtime injection as a BiomedParse hint.

Pipeline:

1. **Offline** (CLI): read ``dev_baseline.jsonl`` (produced by
   ``api_baseline.py``) → for each record extract a structured
   ``site_caption`` phrase from ``model_output_text`` → write
   ``{sample_index, image_path, site_caption}`` per line to a small JSONL.
   BiomedParse is **not** called offline.

2. **Runtime** (notebook / agent run): load ``{sample_index: site_caption}`` →
   prepend the caption to the user message as a hint. The agent's own
   ``biomedparse`` tool is still responsible for the live call; the hint just
   tells it what ``captions`` value to use.

Offline CLI::

    python -m toolkit.pre_localize \\
        --baseline /path/to/dev_baseline.jsonl \\
        --output /path/to/dev_site_captions.jsonl

Runtime usage::

    from toolkit.pre_localize import load_site_index, inject_site_caption

    SITE_INDEX = load_site_index("/path/to/dev_site_captions.jsonl")
    enriched_msg = inject_site_caption(one_message, SITE_INDEX.get(sample_index))
    for ret in agent.run([enriched_msg]):
        final_messages = ret
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any


_LATERALITY_RE = re.compile(r"\b(left|right)\b", re.IGNORECASE)
_LOBE_RE = re.compile(
    r"\b(left upper lobe|left lower lobe|right upper lobe|right middle lobe|right lower lobe|upper lobe|middle lobe|lower lobe)\b",
    re.IGNORECASE,
)
_POSITION_RE = re.compile(
    r"\b(anterior|posterior|central|peripheral|anteriorly|posteriorly|medially|laterally)\b",
    re.IGNORECASE,
)


def _normalize_position(token: str) -> str:
    token = token.lower()
    if token.endswith("ly"):
        token = token[:-2]
    return token


def extract_site_from_report(text: str | None) -> str:
    """Extract a short structured site prior from a baseline report.

    Returns phrases such as:
      - ``"left lower lobe posterior pulmonary nodule"``
      - ``"right lung pulmonary nodule"``
      - ``"pulmonary nodule"`` (fallback when no location is parsed)
    """
    if not isinstance(text, str) or not text.strip():
        return "pulmonary nodule"

    lower = text.lower()
    lat_match = _LATERALITY_RE.search(lower)
    lobe_match = _LOBE_RE.search(lower)
    pos_match = _POSITION_RE.search(lower)

    laterality = lat_match.group(1).lower() if lat_match else None
    lobe = lobe_match.group(1).lower() if lobe_match else None
    position = _normalize_position(pos_match.group(1)) if pos_match else None

    parts: list[str] = []
    if lobe:
        parts.append(lobe)
    elif laterality:
        parts.append(f"{laterality} lung")
    if position:
        parts.append(position)
    parts.append("pulmonary nodule")
    return " ".join(parts).strip()


# ---------------------------------------------------------------------------
# Offline pipeline (no BiomedParse call)
# ---------------------------------------------------------------------------


def run_offline(
    baseline_jsonl: str | Path,
    output_jsonl: str | Path,
    start_index: int = 0,
    max_samples: int | None = None,
) -> dict[str, Any]:
    """Persist ``{sample_index, image_path, site_caption}`` per baseline record."""
    baseline_path = Path(baseline_jsonl)
    output_path = Path(output_jsonl)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not baseline_path.exists():
        raise FileNotFoundError(f"baseline jsonl not found: {baseline_path}")

    total = 0
    t0 = time.time()

    with baseline_path.open("r", encoding="utf-8") as fin, output_path.open("w", encoding="utf-8") as fout:
        for raw in fin:
            line = raw.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue

            sample_index = rec.get("sample_index")
            try:
                sample_index = int(sample_index)
            except (TypeError, ValueError):
                continue

            if sample_index < start_index:
                continue
            if max_samples is not None and total >= max_samples:
                break
            total += 1

            site_caption = extract_site_from_report(rec.get("model_output_text"))
            out_record = {
                "sample_index": sample_index,
                "image_path": rec.get("image_path", ""),
                "site_caption": site_caption,
            }
            fout.write(json.dumps(out_record, ensure_ascii=False) + "\n")

    summary = {
        "total": total,
        "elapsed_sec": round(time.time() - t0, 2),
        "output": str(output_path),
    }
    print(f"[pre_localize] done: {summary}")
    return summary


# ---------------------------------------------------------------------------
# Runtime helpers (pure data transforms)
# ---------------------------------------------------------------------------


def load_site_index(jsonl_path: str | Path) -> dict[int, str]:
    """Load ``{sample_index: site_caption}`` from the offline output JSONL."""
    path = Path(jsonl_path)
    if not path.exists():
        raise FileNotFoundError(f"site-caption jsonl not found: {path}")

    index: dict[int, str] = {}
    with path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            sample_index = rec.get("sample_index")
            try:
                sample_index = int(sample_index)
            except (TypeError, ValueError):
                continue
            caption = rec.get("site_caption")
            if isinstance(caption, str) and caption.strip():
                index[sample_index] = caption.strip()
    return index


def configure_biomedparse_from_jsonl(jsonl_path: str) -> dict[int, str]:
    """Load site captions and push them into BiomedParseTool's in-process index.

    Call this once at agent startup instead of injecting captions into user
    messages.  Returns the loaded index for inspection.

        from toolkit.pre_localize import configure_biomedparse_from_jsonl
        configure_biomedparse_from_jsonl("/path/to/dev_site_captions.jsonl")
    """
    from toolkit.biomedparse_tool import configure_site_index

    index = load_site_index(jsonl_path)
    configure_site_index(index)
    return index


def inject_site_caption(
    message: dict[str, Any],
    site_caption: str | None,
) -> dict[str, Any]:
    """Deprecated — use ``configure_biomedparse_from_jsonl`` instead.

    Injecting hints into the user message caused the agent to call
    biomedparse unconditionally.  Caption lookup now happens inside the tool.
    """
    if not site_caption or not str(site_caption).strip():
        return message

    site_caption = str(site_caption).strip()
    hint = (
        "[BiomedParse hint — from baseline report]\n"
        f"Preferred `captions` for the biomedparse tool: \"{site_caption}\".\n"
        "When you call biomedparse for lesion localization, use this exact "
        "captions string unless the image clearly contradicts it.\n\n"
    )

    content = message.get("content", [])
    text_idx: int | None = None
    for i, item in enumerate(content):
        if isinstance(item, dict) and "text" in item:
            text_idx = i
            break

    new_content = list(content)
    if text_idx is not None:
        original_text = new_content[text_idx].get("text", "")
        new_content[text_idx] = {"text": hint + original_text}
    else:
        new_content.append({"text": hint})

    return {**message, "content": new_content}


# ---------------------------------------------------------------------------
# CLI entry
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Offline site-caption extraction from api_baseline.py output."
    )
    parser.add_argument("--baseline", required=True, help="Path to dev_baseline.jsonl")
    parser.add_argument("--output", required=True, help="Path to site-caption JSONL to write")
    parser.add_argument("--start-index", type=int, default=0, help="Skip records before this sample_index")
    parser.add_argument("--max-samples", type=int, default=None, help="Stop after this many records")
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    run_offline(
        baseline_jsonl=args.baseline,
        output_jsonl=args.output,
        start_index=args.start_index,
        max_samples=args.max_samples,
    )


if __name__ == "__main__":
    main()
