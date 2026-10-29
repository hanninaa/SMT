"""Build structured records from one LIDC series folder."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

from .dicom_loader import load_dicom_series
from .matcher import match_nodules_to_slices
from .measurement import contour_diameter_pixels, pixels_to_mm
from .xml_parser import parse_lidc_xml


def _normalize_rel_path(path_like: str) -> str:
    normalized = path_like.replace("\\", "/").strip()
    if normalized.startswith("./"):
        normalized = normalized[2:]
    return normalized.strip("/").lower()


def _resolve_series_modality_from_metadata(
    series_dir: Path,
    metadata_csv_path: Path,
) -> str | None:
    if not metadata_csv_path.exists():
        raise FileNotFoundError(f"metadata.csv not found: {metadata_csv_path}")

    series_name = series_dir.name.lower()
    series_path_norm = _normalize_rel_path(str(series_dir))

    matched_modalities: List[str] = []

    with metadata_csv_path.open("r", encoding="utf-8-sig", newline="") as file_obj:
        reader = csv.DictReader(file_obj)
        for row in reader:
            file_location = str(row.get("File Location", "")).strip()
            if not file_location:
                continue

            modality = str(row.get("Modality", "")).strip()
            file_location_norm = _normalize_rel_path(file_location)

            if file_location_norm.endswith(f"/{series_name}") or series_path_norm.endswith(file_location_norm):
                matched_modalities.append(modality)

    if not matched_modalities:
        return None

    return matched_modalities[0]


def _is_modality_allowed(modality: str | None, allowed_modalities: Iterable[str]) -> bool:
    if modality is None:
        return False
    allowed = {item.strip().upper() for item in allowed_modalities if str(item).strip()}
    return modality.strip().upper() in allowed


def find_xml_file(series_dir: Path | str) -> Path:
    """Locate the XML annotation file for a series directory."""

    root = Path(series_dir)
    xml_files = sorted(root.glob("*.xml"))
    if not xml_files:
        raise FileNotFoundError(f"No XML annotation file found in: {root}")
    return xml_files[0]


def build_nodule_records(
    series_dir: Path | str,
    tolerance_mm: float = 0.5,
    diameter_method: str = "max_distance",
    metadata_csv_path: Path | str | None = None,
    allowed_modalities: Tuple[str, ...] = ("CT",),
) -> Tuple[List[Dict], List[str]]:
    """Backward-compatible wrapper that returns records and warnings only."""

    records, warnings, _ = build_nodule_records_with_qc(
        series_dir=series_dir,
        tolerance_mm=tolerance_mm,
        diameter_method=diameter_method,
        metadata_csv_path=metadata_csv_path,
        allowed_modalities=allowed_modalities,
    )
    return records, warnings


def build_nodule_records_with_qc(
    series_dir: Path | str,
    tolerance_mm: float = 0.5,
    diameter_method: str = "max_distance",
    metadata_csv_path: Path | str | None = None,
    allowed_modalities: Tuple[str, ...] = ("CT",),
) -> Tuple[List[Dict], List[str], Dict]:
    """Build per-contour records with measured diameters."""

    root = Path(series_dir)

    if metadata_csv_path is not None:
        modality = _resolve_series_modality_from_metadata(
            series_dir=root,
            metadata_csv_path=Path(metadata_csv_path),
        )
        if not _is_modality_allowed(modality, allowed_modalities):
            warnings = [
                (
                    f"Series filtered by modality: got {modality!r}, "
                    f"allowed={tuple(allowed_modalities)}"
                )
            ]
            qc = {
                "series_dir": str(root),
                "xml_file": None,
                "dicom_slices": 0,
                "xml_nodules": 0,
                "xml_contours": 0,
                "matched_contours": 0,
                "unmatched_contours": 0,
                "sop_uid_matches": 0,
                "z_tolerance_matches": 0,
                "warnings": len(warnings),
                "metadata_csv_path": str(metadata_csv_path),
                "resolved_modality": modality,
                "allowed_modalities": list(allowed_modalities),
                "filtered_by_modality": True,
            }
            return [], warnings, qc

    volume = load_dicom_series(series_dir)
    xml_file = find_xml_file(series_dir)
    nodules = parse_lidc_xml(xml_file)

    if not nodules:
        warnings = [f"No CT-style nodules found in XML: {xml_file}"]
        qc = {
            "series_dir": str(series_dir),
            "xml_file": str(xml_file),
            "dicom_slices": len(volume.slices),
            "xml_nodules": 0,
            "xml_contours": 0,
            "matched_contours": 0,
            "unmatched_contours": 0,
            "sop_uid_matches": 0,
            "z_tolerance_matches": 0,
            "warnings": len(warnings),
            "metadata_csv_path": str(metadata_csv_path) if metadata_csv_path else None,
            "filtered_by_modality": False,
        }
        return [], warnings, qc

    matched, warnings = match_nodules_to_slices(
        volume=volume,
        nodules=nodules,
        tolerance_mm=tolerance_mm,
    )

    records: List[Dict] = []
    sop_uid_matches = 0
    z_tolerance_matches = 0

    for item in matched:
        diameter_px = contour_diameter_pixels(item.points, method=diameter_method)
        diameter_mm = pixels_to_mm(diameter_px, item.pixel_spacing)

        if item.match_method == "sop_uid":
            sop_uid_matches += 1
        elif item.match_method == "z_tolerance":
            z_tolerance_matches += 1

        records.append(
            {
                "image_path": item.image_path,
                "nodule_id": item.nodule_id,
                "session_index": item.session_index,
                "reader_id": item.reader_id,
                "xml_sop_uid": item.xml_sop_uid,
                "dicom_sop_uid": item.dicom_sop_uid,
                "match_method": item.match_method,
                "xml_z_position": item.xml_z_position,
                "dicom_z_position": item.dicom_z_position,
                "pixel_spacing": [float(item.pixel_spacing[0]), float(item.pixel_spacing[1])],
                "nodule_points": item.points,
                "diameter_px": diameter_px,
                "diameter_mm": diameter_mm,
            }
        )

    xml_contours = sum(len(nodule.contours) for nodule in nodules)
    qc = {
        "series_dir": str(series_dir),
        "xml_file": str(xml_file),
        "dicom_slices": len(volume.slices),
        "xml_nodules": len(nodules),
        "xml_contours": xml_contours,
        "matched_contours": len(matched),
        "unmatched_contours": max(0, xml_contours - len(matched)),
        "sop_uid_matches": sop_uid_matches,
        "z_tolerance_matches": z_tolerance_matches,
        "warnings": len(warnings),
        "metadata_csv_path": str(metadata_csv_path) if metadata_csv_path else None,
        "filtered_by_modality": False,
    }

    return records, warnings, qc
