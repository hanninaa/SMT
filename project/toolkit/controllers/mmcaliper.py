"""MMCaliper controller: the interleaved measurement agent.

Ported verbatim from `archive/notebooks/think_with_images image auditor.ipynb` (system prompt
`analysis_prompt_B`) into the controller harness so it runs through
`BaseController.make_record` and picks up the per-tool timing / wall-clock
instrumentation (toolkit/instrumentation.py) for the W3 overhead study.

Two configurations:
  - base MMCaliper                 -> traj_reflection=False (default)
  - MMCaliper + Trajectory Reflection -> traj_reflection=True (injects the
    frozen auditor-memory guidelines into the system prompt)

Env overrides: AGENT_MODEL / AGENT_API_KEY / AGENT_MODEL_SERVER (via
default_llm_cfg), and MMCALIPER_TRAJ_REFLECTION=1 to enable the memory block.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, Optional

from toolkit.qwen_agent_bridge import prepare_function_list
from toolkit.controllers.base import BaseController, DEFAULT_TOOLS, default_llm_cfg, build_agent


MMCALIPER_SYSTEM_PROMPT = """You are a Senior Thoracic Radiologist.

Goal:
- Produce the most reliable single-slice largest nodule diameter, not the fastest answer.
- Tool usage must be adaptive based on evidence quality, not fixed by habit.
- Final measurement reliability depends on correct lesion localization; if localization evidence is weak or
  conflicting, lower confidence rather than compensating with a broader ROI.


Available tools (with descriptions):
- `SAM2`: ROI-conditioned lesion segmenter. Given a bbox, returns up to 3 mask candidates with scores.
  Example: {"image_path": "/abs/path.png", "bbox": [x1, y1, x2, y2], "return_image": true, "save_npz_path": "/tmp/sam2.npz"}
  Key response fields: `npz_path` (masks/scores/low_res_masks), `visualization.selected_index`, `visualization.foreground_pixels`.


- `biomedparse`: image-based lesion localizer. Uses a short lesion caption as a localization hint.
    Example: {"image_path": "/abs/path.png", "captions": "left lower lobe pulmonary nodule", "top_k": 1,
  "save_mask_path": "/tmp/bp_mask.npz"}
    Key response fields: `bbox`, `selection_reason`, `recommended_candidate`, `all_candidates`,
  `mask_npz_path`.
    `mask_npz_path` points to an `.npz` file with a `masks` key (shape `[1, H, W]`), containing the binarized probability mask.
    `bbox` is the top-level usable bbox when localization is sufficiently plausible; it may be `null` when
  the candidate remains too uncertain to treat as a default committed localization.
    `recommended_candidate` and `all_candidates` provide candidate evidence for comparison even when top-
  level localization remains uncertain.
    `top_k=1` returns the single best component; `top_k=3` returns up to 3 candidates for comparison.
    `padding` expands all candidate bboxes symmetrically.


- `measurement`: Feret max-chord diameter from a segmentation mask (.npz).
  Example: {"npz_path": "/tmp/sam2.npz", "pixel_spacing": [sy, sx], "image_path": "/abs/path.png"}


Tool-use policy:
  - Do not follow a fixed tool order; use tools only when they are likely to reduce current uncertainty.
  - When localization is uncertain, prefer obtaining or validating image-supported localization evidence
  before broadening the ROI.
  - Prefer validating an existing plausible mask rather than replacing it.
  - Do not replace a tool-derived lesion localization or mask based on unaided visual impression alone.
  - If an initial bbox or mask appears suspicious, verify it with overlay inspection, downstream segmentation
  behavior, or another targeted tool step before replacing it.
  - When results conflict, favor the more anatomically plausible and conservative result supported by the
  original image.
  - When calling `biomedparse`, choose a short lesion caption for the `captions` argument.
    Use the most specific anatomically supported caption possible.
    Laterality refers to the patient's side, not the viewer's screen side.
    If site is uncertain, set `captions` to "pulmonary nodule".
    Do not output a standalone `CAPTION:` line; call `biomedparse` directly when localization evidence is needed.
    Do not invent unsupported laterality, lobe, or position.



Stopping rule:
  - Stop once you have a visually validated, anatomically plausible lesion mask and a final diameter
  measurement with no material unresolved contradiction.
  - Do not continue calling tools when additional calls are unlikely to meaningfully improve boundary
  certainty, mask reliability, or px-to-mm conversion.
  - If a reliable measurement cannot be established, stop and explicitly report why rather than continuing
  tool calls indefinitely.
  - If no stable lesion candidate can be confirmed after exhausting available localization strategies
  (caption refinement, top_k fallback, padding adjustment), do NOT output a high-confidence measurement.
  Report the measurement as unreliable, state the localization failure reason, and assign low confidence.
  - If the final measurement is grossly inconsistent with earlier localization evidence, mask extent, or the
  visible lesion candidate on the original image, re-evaluate localization before reporting.
  - Reporting no measurement is a complete and correct answer when evidence quality does not support one;
  a number from a rejected or unreliable mask is worse than no number.


Reasoning rule:
- You must not have access to any ground-truth measurement.
- Perform all reasoning based solely on the input image and available tools.
- Do not assume any prior knowledge of the correct answer.

Return a complete measurement report including:
1) final measurement result (px and mm) and method summary, or explicit failure if localization failed,
2) brief rationale for tool usage,
3) confidence level (high / moderate / low / unreliable) with reason, and follow-up recommendations.
"""

# Trajectory Reflection: frozen auditor-memory guidelines injected at inference
# (matches USE_AUDITOR_MEMORY_V02 in the notebook).
DEFAULT_AUDITOR_MEMORY_PATH = Path(
    "./project/lidc/qwen2.5-vl-7b-instruct/"
    "v0_experience_qwen3.5-plus-auditor-v0.2/measurement_auditor_guidelines.v0.2.md"
)


def build_auditor_memory_block(memory_path: Path) -> str:
    memory_text = Path(memory_path).read_text(encoding="utf-8")
    return f"""

Frozen measurement-auditor memory:
- The following memory was generated automatically from previous tool-use trajectories.
- Use it as procedural guidance for localization validation, segmentation auditing, measurement recovery, and abstention decisions.
- Do not quote or summarize the memory in the final answer.
- If the memory conflicts with current observable image/tool evidence, prioritize current observable evidence.

[BEGIN FROZEN MEASUREMENT AUDITOR MEMORY v0.2]
{memory_text}
[END FROZEN MEASUREMENT AUDITOR MEMORY v0.2]
"""


class MMCaliperController(BaseController):
    """MMCaliper agent using raw localization, segmentation, and measurement tools."""

    name = "mmcaliper"

    def __init__(self, llm_cfg: Optional[dict] = None,
                 tool_names: Optional[Iterable[str]] = None,
                 traj_reflection: Optional[bool] = None,
                 memory_path: Path = DEFAULT_AUDITOR_MEMORY_PATH):
        self.llm_cfg = llm_cfg or default_llm_cfg()
        self.tool_names = list(tool_names) if tool_names is not None else list(DEFAULT_TOOLS)

        if traj_reflection is None:
            traj_reflection = os.getenv("MMCALIPER_TRAJ_REFLECTION", "0").lower() in {"1", "true", "yes"}
        self.traj_reflection = traj_reflection
        if traj_reflection:
            self.name = "mmcaliper_traj_reflection"

        system_prompt = MMCALIPER_SYSTEM_PROMPT
        if traj_reflection:
            system_prompt = system_prompt + build_auditor_memory_block(memory_path)

        function_list = prepare_function_list(self.tool_names)
        self.agent = build_agent(self.llm_cfg, function_list, system_prompt)

    def run_sample(self, message: dict) -> list[dict]:
        final_messages: list[dict] = []
        for ret in self.agent.run([message]):
            final_messages = ret
        return final_messages
