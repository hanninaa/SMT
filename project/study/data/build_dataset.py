#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


DEFAULT_SOURCE = Path("./data/output/match/ct_lung_dataset/baseline_input.csv")
DEFAULT_OUTPUT = Path(__file__).resolve().parents[2] / "study_data" / "canonical_v1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def resolve_existing_path(value: str) -> str:
    """Keep provenance while resolving the historical DATA -> DATA1 mount move."""

    if not value:
        return ""
    original = Path(value)
    if original.exists():
        return str(original)
    migrated = Path(value.replace("./data/", "./data/", 1))
    return str(migrated) if migrated.exists() else str(original)


def build_patient_split(
    patients: list[str], *, seed: int, train_patients: int, calibration_patients: int
) -> dict[str, str]:
    ordered = sorted(patients)
    random.Random(seed).shuffle(ordered)
    if train_patients + calibration_patients >= len(ordered):
        raise ValueError("Train and calibration counts leave no held-out test patients")
    split: dict[str, str] = {}
    for patient_id in ordered[:train_patients]:
        split[patient_id] = "train"
    start = train_patients
    for patient_id in ordered[start : start + calibration_patients]:
        split[patient_id] = "calibration"
    for patient_id in ordered[start + calibration_patients :]:
        split[patient_id] = "test"
    return split


def main() -> None:
    parser = argparse.ArgumentParser(description="Build isolated canonical LIDC study data")
    parser.add_argument("--source-csv", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-patients", type=int, default=400)
    parser.add_argument("--calibration-patients", type=int, default=100)
    parser.add_argument("--minimum-gt-mm", type=float, default=3.0)
    parser.add_argument(
        "--reference-test-patients",
        type=Path,
        default=None,
        help="Optional previous test-patient list to verify split compatibility",
    )
    args = parser.parse_args()

    if not args.source_csv.exists():
        raise FileNotFoundError(args.source_csv)
    with args.source_csv.open("r", encoding="utf-8", newline="") as handle:
        source_rows = list(csv.DictReader(handle))
    if not source_rows:
        raise ValueError("Source CSV is empty")

    patients = sorted({str(row["patient_id"]).strip() for row in source_rows})
    split_by_patient = build_patient_split(
        patients,
        seed=args.seed,
        train_patients=args.train_patients,
        calibration_patients=args.calibration_patients,
    )

    cases: list[dict] = []
    patient_case_counts: Counter[str] = Counter()
    patient_eligible_counts: Counter[str] = Counter()
    for sample_index, source in enumerate(source_rows):
        patient_id = str(source["patient_id"]).strip()
        gt_mm = float(source["diameter_mm_maxchord"])
        eligible = gt_mm >= args.minimum_gt_mm
        exclusion_reason = "" if eligible else f"gt_diameter_mm<{args.minimum_gt_mm:g}"
        patient_case_counts[patient_id] += 1
        patient_eligible_counts[patient_id] += int(eligible)
        cases.append(
            {
                "sample_id": f"lidc-ann-{sample_index:05d}",
                "legacy_sample_index": sample_index,
                "split": split_by_patient[patient_id],
                "eligible": str(eligible).lower(),
                "exclusion_reason": exclusion_reason,
                "patient_id": patient_id,
                "study_id": source.get("study_id", ""),
                "series_id": source.get("series_id", ""),
                "reader_id": source.get("reader_id", ""),
                "session_index": source.get("session_index", ""),
                "reader_nodule_id": source.get("nodule_id", ""),
                "roi_index": source.get("roi_index", ""),
                "image_sop_uid": source.get("image_sop_uid", ""),
                "gt_diameter_mm": source.get("diameter_mm_maxchord", ""),
                "gt_diameter_px": source.get("diameter_px_maxchord", ""),
                "row_spacing_mm": source.get("row_spacing_mm", ""),
                "col_spacing_mm": source.get("col_spacing_mm", ""),
                "png_path_original": source.get("png_path", ""),
                "png_path_resolved": resolve_existing_path(source.get("png_path", "")),
                "dcm_path_original": source.get("dcm_path", ""),
                "dcm_path_resolved": resolve_existing_path(source.get("dcm_path", "")),
                "window_center": source.get("window_center", ""),
                "window_width": source.get("window_width", ""),
                "image_orientation_patient": source.get("image_orientation_patient", ""),
                "patient_right_on_image_side": source.get("patient_right_on_image_side", ""),
                "patient_left_on_image_side": source.get("patient_left_on_image_side", ""),
            }
        )

    case_fields = list(cases[0])
    patient_rows = [
        {
            "patient_id": patient_id,
            "split": split_by_patient[patient_id],
            "num_annotation_cases": patient_case_counts[patient_id],
            "num_eligible_cases": patient_eligible_counts[patient_id],
        }
        for patient_id in sorted(patients)
    ]

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "measurement_cases.csv", cases, case_fields)
    write_csv(
        output / "patient_split.csv",
        patient_rows,
        ["patient_id", "split", "num_annotation_cases", "num_eligible_cases"],
    )
    eligible_cases = [row for row in cases if row["eligible"] == "true"]
    excluded_cases = [row for row in cases if row["eligible"] == "false"]
    for split_name in ("train", "calibration", "test"):
        write_csv(
            output / f"{split_name}_cases.csv",
            [row for row in eligible_cases if row["split"] == split_name],
            case_fields,
        )
        write_csv(
            output / f"{split_name}_patients.csv",
            [row for row in patient_rows if row["split"] == split_name],
            ["patient_id", "split", "num_annotation_cases", "num_eligible_cases"],
        )
    write_csv(output / "excluded_cases.csv", excluded_cases, case_fields)

    eligible_test_cases = [row for row in eligible_cases if row["split"] == "test"]
    test_legacy_covered = [
        row for row in eligible_test_cases if int(row["legacy_sample_index"]) >= 1000
    ]
    test_missing_legacy = [
        row for row in eligible_test_cases if int(row["legacy_sample_index"]) < 1000
    ]
    write_csv(output / "test_cases_legacy_covered.csv", test_legacy_covered, case_fields)
    write_csv(output / "test_cases_missing_legacy.csv", test_missing_legacy, case_fields)

    split_patient_counts = Counter(split_by_patient.values())
    split_case_counts = Counter(row["split"] for row in cases)
    split_eligible_counts = Counter(row["split"] for row in eligible_cases)
    old_eval_covered = [row for row in eligible_cases if int(row["legacy_sample_index"]) >= 1000]
    old_coverage_by_split = Counter(row["split"] for row in old_eval_covered)

    reference_comparison = None
    if args.reference_test_patients is not None and args.reference_test_patients.exists():
        reference = {
            line.strip()
            for line in args.reference_test_patients.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        generated = {patient_id for patient_id, split in split_by_patient.items() if split == "test"}
        reference_comparison = {
            "reference_n": len(reference),
            "generated_n": len(generated),
            "identical": reference == generated,
            "missing_from_generated": sorted(reference - generated),
            "extra_in_generated": sorted(generated - reference),
        }

    audit = {
        "version": "canonical_v1",
        "source_csv": str(args.source_csv),
        "source_sha256": sha256(args.source_csv),
        "split_seed": args.seed,
        "minimum_gt_mm": args.minimum_gt_mm,
        "sample_unit": "reader_annotation_max_diameter_slice",
        "total_patients": len(patients),
        "total_cases": len(cases),
        "eligible_cases": len(eligible_cases),
        "excluded_cases": len(excluded_cases),
        "patient_counts": dict(sorted(split_patient_counts.items())),
        "case_counts": dict(sorted(split_case_counts.items())),
        "eligible_case_counts": dict(sorted(split_eligible_counts.items())),
        "legacy_sample_index_ge_1000": {
            "eligible_total": len(old_eval_covered),
            "eligible_by_new_split": dict(sorted(old_coverage_by_split.items())),
            "new_test_eligible_missing_from_legacy": (
                split_eligible_counts["test"] - old_coverage_by_split["test"]
            ),
        },
        "reference_test_patient_comparison": reference_comparison,
        "patient_overlap": {
            "train_calibration": 0,
            "train_test": 0,
            "calibration_test": 0,
        },
    }
    (output / "audit_report.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True), encoding="utf-8"
    )

    readme = f"""# Canonical LIDC study data v1

This directory is generated independently from all legacy experiment folders.
It does not overwrite the source CSV, images, DICOM files, or prior splits.

- Sample unit: one reader annotation on its max-diameter slice.
- Split: patient-level, seed {args.seed}.
- Train/calibration/test patients: {split_patient_counts['train']}/
  {split_patient_counts['calibration']}/{split_patient_counts['test']}.
- Eligibility: GT diameter >= {args.minimum_gt_mm:g} mm.
- Eligible test cases: {split_eligible_counts['test']}.

Files:

- `measurement_cases.csv`: all 5,844 cases with split and eligibility columns.
- `patient_split.csv`: the only patient split used by new experiments.
- `train_cases.csv`, `calibration_cases.csv`, `test_cases.csv`: eligible cases only.
- `test_cases_legacy_covered.csv`: new-test cases already present in the old
  `sample_index>=1000` evaluation.
- `test_cases_missing_legacy.csv`: new-test cases requiring method inference to
  complete the new patient-level comparison.
- `excluded_cases.csv`: GT-only exclusions retained for audit.
- `audit_report.json`: hashes, counts, and compatibility with legacy results.

The CSVs reference existing image/DICOM files; image data are not duplicated.
Use `*_path_resolved` for the current DATA1 mount and retain `*_path_original`
for provenance.
"""
    (output / "README.md").write_text(readme, encoding="utf-8")
    print(json.dumps(audit, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
