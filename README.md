# Selection, Measurement, Trust (SMT)

Reproduction code for **Selection, Measurement, Trust: A Stage-Wise Framework for Query-Conditioned Multi-Lesion Measurement**.

Published at **MMAsia 2026** · [Paper / DOI: 10.1145/3862739.3863329](https://doi.org/10.1145/3862739.3863329)

SMT separates query-conditioned lesion **selection**, tool-based diameter **measurement**, and selective reporting (**trust**). The evaluation unit is a physical nodule, not an individual reader annotation.

## Quick reproduction — no API key, GPU or images

From this repository root, using Python 3.10+:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-replay.txt
python reproduce/replay.py
python reproduce/calibrate_gate.py
python -m unittest discover -s reproduce/tests -v
```

The scripts recompute metrics from the released numerical predictions, refit the geometric gate, and save CSV/JSON outputs to `results/reproduced/`. The replay was validated with Python 3.13.5 and NumPy 2.1.3; it typically takes a few seconds. This path reruns evaluation, not image inference.

| Result | Cohort | Recomputed value |
|---|---|---|
| Qwen3.5-Plus selection | 397 queries / 76 patients | 71.0% |
| Fixed measurement | 424 physical nodules / 142 patients | 54.5% TMS |
| Geometric trust gate | same 424 nodules | AUROC 0.875 |

This release contains the main selection → fixed measurement → geometric trust pipeline and its end-to-end evaluation. Confidence intervals use 2,000 patient bootstrap resamples, seed 0. See [evaluation notes](docs/EVALUATION.md) for the exact metric conventions and differences within the paper.

## Rerun image inference

See [data and inference instructions](docs/INFERENCE.md). Exact public-dataset split, CT series identifiers and the evaluated nodule cohort are in `benchmark/`; no medical images or model weights are redistributed. Full inference requires authorized LIDC-IDRI data, model API access, and separately deployed BiomedParse and SAM2 services. The service adapters are included; the inference servers and their exact training checkpoints were not present in the original project and are not supplied here.

The lightweight evaluation path above is tested. Full image inference has not been validated in a fresh environment; external services and model versions affect its outputs.

## Layout

```text
reproduce/          One-command evaluation and calibration; regression checks
results/inputs/     Numerical predictions; no raw model responses or image paths
results/reference/  Validated reference outputs
benchmark/          Public dataset split, CT series and nodule cohort manifests
project/study/      Data preparation, selection and measurement implementations
project/toolkit/    BiomedParse/SAM2 adapters, Feret measurement and bbox scoring
docs/               Evaluation conventions and inference instructions
```

`MANIFEST.sha256` records release-file checksums. `results/inputs/` uses consistent pseudonymous patient keys for clustered evaluation. `benchmark/` retains the already de-identified public LIDC dataset identifiers needed to find the original images. Free-form API responses, credentials, local account paths and manuscript-development notes are excluded.

No code license has been assigned in this release. Third-party datasets, models and dependencies remain subject to their own terms. Citation metadata is provided in [CITATION.cff](CITATION.cff).

中文：无需影像、GPU 或 API，即可按上面的命令重算论文核心结果。重新推理需要自行准备原始数据及分割服务。论文不同位置的容差口径差异见 `docs/EVALUATION.md`；代码如实计算，不调整结果以匹配表格。

## Acknowledgements

Our exploration of tool-augmented visual reasoning for medical images was inspired by [Ophiuchus](https://proceedings.mlr.press/v306/jiang26bd.html). See its [repository](https://github.com/SII-zyj/Ophiuchus) for the original framework.
