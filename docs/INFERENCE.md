# Data preparation and fresh inference

Run every command below from the repository root. Use a separate Python environment with `pip install -r requirements-inference.txt`; its dependency versions are not yet validated as a complete environment. External model checkpoints and services are required. The quick reproduction uses only NumPy and is documented in the root README.

## LIDC-IDRI

Obtain LIDC-IDRI DICOM files under the dataset's access terms. Configure pylidc to find them, using a local `~/.pylidcrc`:

```ini
[dicom]
path = /absolute/path/to/LIDC-IDRI
warn = True
```

The benchmark files contain public, already de-identified LIDC patient IDs and CT series UIDs. `measurement_cohort.csv` freezes the exact 143-calibration / 424-test physical-nodule cohort; do not replace this with all available reader annotations. Clustering order is provided by pylidc's annotation database; different database or clustering versions can change nodule indices. Use the original pylidc annotation database and check the resulting cohort counts before inference.

```bash
python project/study/selection_v1/build_nodule_attributes.py
python project/study/selection_v1/render_crops.py
python project/study/selection_v1/build_closed_queries.py
python project/study/select_and_measure/02_render_measure_slices.py
```

The first script uses bundled pylidc annotation metadata without reading image pixels. Rendering needs DICOMs. These steps generate attribute tables, 224px selection crops and native-resolution measurement slices. Selection and measurement use the maximum-area reference contour slice, lung window center -600 / width 1500; measurement uses reference-box ROI padding of 40px. Candidate generation and slice localization are outside the evaluated task.

Check that all frozen candidates rendered successfully before spending API credits. Missing images must be repaired rather than silently changing the cohort.

## Stage 1: selection

```bash
cp .env.example .env
# Edit .env to set your provider endpoint, key, and exact model ID.
set -a
source .env
set +a
python project/study/select_and_measure/s1_armc_select.py --split test --workers 4
```

One numbered candidate grid plus one query is sent to the model per query, temperature 0. The output is `project/study/select_and_measure/armc_<model>_test.csv`. There are 397 frozen test queries. Use the model IDs shown in the released prediction filenames where supported by your provider. The script resumes existing output; move that file aside for a genuinely fresh run.

Candidate ordering in the release uses a stable SHA-256 query seed. Original runs used Python's process-dependent `hash()` without recording its seed; therefore new image-inference runs cannot guarantee identical panels or API outputs. The quick replay preserves the archived predictions exactly. Provider-specific reasoning options fall back to a standard chat request if unsupported.

## Stage 2: segmentation and measurement

The original code contains HTTP clients, not the deployed inference-server implementations. Before running, deploy compatible BiomedParse and SAM2 checkpoints and make their image paths visible to both the clients and servers. Required interfaces:

| Service | Request | Response |
|---|---|---|
| `BIOMEDPARSE_BASE_URL/biomedparse_npy` | POST JSON `{image_path, captions}` | binary NumPy `.npy` probability array, same image coordinates |
| `SAM2_BASE_URL/segment` | POST JSON `{image_path, bbox, return_image}` | binary `.npz` with a `masks` array; optional mask scores |

`image_path` must be absolute; SAM2 `bbox` is `[x0,y0,x1,y1]` in image column/row coordinates. Clients default to localhost ports 6061 and 6060. An incompatible service response can turn into failed measurements, so inspect a single-patient run first:

```bash
python project/study/select_and_measure/s2_measure.py LIDC-IDRI-XXXX
# After verifying service responses, run the complete frozen cohort:
python project/study/select_and_measure/s2_measure.py
```

Replace `LIDC-IDRI-XXXX` with an actual ID from `benchmark/measurement_cohort.csv`. The single-patient command writes the normal output CSV, so it is a smoke run, not an append operation. The full run overwrites it.

## Stage 3: calibration

Use fresh measurements to fit the gate with patient-grouped calibration and a fixed test threshold:

```bash
python reproduce/calibrate_gate.py \
  --measurements project/study/select_and_measure/s2_measurements.csv \
  --output results/fresh_calibrated_gate.json
```

Test measurements must include the exact frozen test cohort; the script never uses their labels to select its threshold. For reported numerical replay, run `python reproduce/replay.py` against `results/inputs/`.

No images, segmentation-server weights or model account credentials are included. The original service checkpoint identifiers were not recorded in this workspace; exact pixel-level fresh-inference reproduction remains limited by that missing provenance.
