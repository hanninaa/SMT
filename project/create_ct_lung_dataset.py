"""Create a CT-Lung dataset index by scanning LIDC-IDRI folders.

Rules:
1) Auto-scan all series directories under a dataset root.
2) Keep CT series only (DICOM Modality == CT).
3) Match XML annotations by SeriesInstanceUID (from a separate XML root when provided).
4) Keep XML files as-is (no cleaning), only record paths.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional
import xml.etree.ElementTree as ET

import pydicom


@dataclass(frozen=True)
class SeriesScanResult:
    patient_id: str
    study_id: str
    series_id: str
    series_dir: str
    modality: str
    dicom_count: int
    xml_paths: List[str]
    series_instance_uid: str | None
    xml_clean: Dict


CHARACTERISTIC_FIELDS = [
    "subtlety",
    "internalStructure",
    "calcification",
    "sphericity",
    "margin",
    "lobulation",
    "spiculation",
    "texture",
    "malignancy",
]


def _render_progress(prefix: str, current: int, total: int, width: int = 30, suffix: str = "") -> None:
    if total <= 0:
        print(f"[{prefix}] {current}", flush=True)
        return

    safe_current = min(max(current, 0), total)
    ratio = safe_current / float(total)
    filled = int(round(width * ratio))
    bar = "#" * filled + "-" * (width - filled)
    suffix_text = f" {suffix}" if suffix else ""
    line = f"\r[{prefix}] |{bar}| {safe_current}/{total} ({ratio * 100:6.2f}%){suffix_text}"
    if safe_current >= total:
        print(line, flush=True)
    else:
        print(line, end="", flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Create CT-Lung dataset from LIDC-IDRI")
    parser.add_argument(
        "--dataset-root",
        type=str,
        default=str(default_dataset_root()),
        help="Path to LIDC-IDRI root folder (contains LIDC-IDRI-xxxx folders)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./output_vis/ct_lung_dataset",
        help="Directory to save generated dataset manifests",
    )
    parser.add_argument(
        "--xml-root",
        type=str,
        default=None,
        help="Optional XML root (e.g., LIDC-XML-only). If set, XML is matched by SeriesInstanceUID.",
    )
    parser.add_argument(
        "--require-xml",
        action="store_true",
        default=True,
        help="Only keep CT series with at least one XML in the series directory (default: on)",
    )
    parser.add_argument(
        "--allow-no-xml",
        action="store_true",
        help="If set, CT series without XML are also kept in the CT list",
    )
    parser.add_argument(
        "--single-reader",
        action="store_true",
        help="If set, keep annotations from a single reading session (doctor) per XML",
    )
    parser.add_argument(
        "--reader-index",
        type=int,
        default=1,
        help="1-based reading session index to keep when --single-reader is set",
    )
    parser.add_argument(
        "--progress-every-dirs",
        type=int,
        default=5000,
        help="Print progress every N walked directories during dataset scan; <=0 disables",
    )
    parser.add_argument(
        "--progress-every-series",
        type=int,
        default=50,
        help="Print progress every N CT series processed; <=0 disables",
    )
    return parser


def default_dataset_root() -> Path:
    return (
        Path(__file__).resolve().parent.parent
        / "LIDC"
        / "manifest-1600709154662"
        / "LIDC-IDRI"
    )


def discover_series_dirs(dataset_root: Path, progress_every_dirs: int = 5000) -> List[Path]:
    """Return directories that contain one or more DICOM files."""

    series_dirs: List[Path] = []
    walked_dirs = 0
    for walked_dirs, (dirpath, _dirnames, filenames) in enumerate(os.walk(dataset_root), start=1):
        if any(name.lower().endswith(".dcm") for name in filenames):
            series_dirs.append(Path(dirpath))
        if progress_every_dirs > 0 and walked_dirs % progress_every_dirs == 0:
            print(
                f"[scan] walked_dirs={walked_dirs}, discovered_series={len(series_dirs)}",
                flush=True,
            )
    print(
        f"[scan] completed: walked_dirs={walked_dirs}, discovered_series={len(series_dirs)}",
        flush=True,
    )
    return sorted(series_dirs)


def read_modality_and_uid(series_dir: Path) -> tuple[str, str | None]:
    """Read modality and series UID from the first DICOM file in a series."""

    dicoms = sorted(series_dir.glob("*.dcm"))
    if not dicoms:
        return "", None

    ds = pydicom.dcmread(str(dicoms[0]), stop_before_pixels=True)
    modality = str(getattr(ds, "Modality", "")).strip().upper()
    series_uid = str(getattr(ds, "SeriesInstanceUID", "")).strip() or None
    return modality, series_uid


def build_sop_uid_pixel_spacing_index(series_dir: Path) -> Dict[str, List[float]]:
    """Build SOPInstanceUID -> [row_spacing_mm, col_spacing_mm] index for one series."""

    index: Dict[str, List[float]] = {}
    for dicom_path in sorted(series_dir.glob("*.dcm")):
        ds = pydicom.dcmread(str(dicom_path), stop_before_pixels=True)
        sop_uid = str(getattr(ds, "SOPInstanceUID", "")).strip()
        spacing = getattr(ds, "PixelSpacing", None)
        if not sop_uid or spacing is None:
            continue

        try:
            row_spacing = float(spacing[0])
            col_spacing = float(spacing[1])
        except (ValueError, TypeError, IndexError):
            continue

        index[sop_uid] = [row_spacing, col_spacing]

    return index


def split_ids(series_dir: Path, dataset_root: Path) -> tuple[str, str, str]:
    """Extract patient/study/series IDs from relative path structure."""

    rel = series_dir.relative_to(dataset_root)
    parts = rel.parts
    if len(parts) < 3:
        raise ValueError(f"Unexpected LIDC path depth for series dir: {series_dir}")
    return parts[0], parts[1], parts[2]


def _strip_namespace(tag: str) -> str:
    return tag.split("}", 1)[-1] if "}" in tag else tag


def _children_by_local_name(element: ET.Element, local_name: str) -> List[ET.Element]:
    return [child for child in list(element) if _strip_namespace(child.tag) == local_name]


def _first_child_by_local_name(element: ET.Element, local_name: str) -> Optional[ET.Element]:
    children = _children_by_local_name(element, local_name)
    return children[0] if children else None


def _text_of_first_child(element: ET.Element, local_name: str) -> Optional[str]:
    child = _first_child_by_local_name(element, local_name)
    if child is None or child.text is None:
        return None
    text = child.text.strip()
    return text if text else None


def _parse_int(text: Optional[str]) -> Optional[int]:
    if text is None:
        return None
    try:
        return int(text)
    except ValueError:
        return None


def _parse_float(text: Optional[str]) -> Optional[float]:
    if text is None:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _parse_bool(text: Optional[str]) -> Optional[bool]:
    if text is None:
        return None
    normalized = text.strip().upper()
    if normalized == "TRUE":
        return True
    if normalized == "FALSE":
        return False
    return None


def _series_uid_from_xml(xml_path: Path) -> Optional[str]:
    try:
        root = ET.parse(xml_path).getroot()
    except Exception:
        return None

    response_header = None
    for node in root.iter():
        if _strip_namespace(node.tag) == "ResponseHeader":
            response_header = node
            break

    if response_header is None:
        return None

    series_uid = (
        _text_of_first_child(response_header, "SeriesInstanceUid")
        or _text_of_first_child(response_header, "SeriesInstanceUID")
    )
    if not series_uid:
        return None
    return series_uid.strip()


def build_xml_index_by_series_uid(xml_root: Path) -> Dict[str, List[str]]:
    xml_files = sorted(xml_root.rglob("*.xml"))
    total = len(xml_files)
    print(f"[xml] indexing xml files from: {xml_root}", flush=True)
    print(f"[xml] total xml files found: {total}", flush=True)

    by_series_uid: Dict[str, List[str]] = {}
    missing_series_uid = 0

    for idx, xml_path in enumerate(xml_files, start=1):
        series_uid = _series_uid_from_xml(xml_path)
        if not series_uid:
            missing_series_uid += 1
        else:
            by_series_uid.setdefault(series_uid, []).append(str(xml_path))

        if idx % 25 == 0 or idx == total:
            _render_progress(
                prefix="xml-index",
                current=idx,
                total=total,
                suffix=f"unique_uid={len(by_series_uid)}",
            )

    print(
        f"[xml] completed: mapped_xml={sum(len(v) for v in by_series_uid.values())}, "
        f"missing_series_uid={missing_series_uid}, unique_series_uid={len(by_series_uid)}",
        flush=True,
    )
    return by_series_uid


def _parse_characteristics(read_nodule: ET.Element) -> Dict[str, Optional[int]]:
    node = _first_child_by_local_name(read_nodule, "characteristics")
    output = {key: None for key in CHARACTERISTIC_FIELDS}
    if node is None:
        return output

    for field in CHARACTERISTIC_FIELDS:
        output[field] = _parse_int(_text_of_first_child(node, field))
    return output


def _parse_edge_points(roi: ET.Element) -> List[Dict[str, float]]:
    """Extract edgeMap points from one ROI as ordered polygon vertices."""

    points: List[Dict[str, float]] = []
    for edge_map in _children_by_local_name(roi, "edgeMap"):
        x = _parse_float(_text_of_first_child(edge_map, "xCoord"))
        y = _parse_float(_text_of_first_child(edge_map, "yCoord"))
        if x is None or y is None:
            continue
        points.append({"x": x, "y": y})
    return points


def _max_chord_diameter_px(points: List[Dict[str, float]]) -> Optional[float]:
    """Compute max chord diameter in pixels from contour points."""

    if len(points) < 2:
        return None

    best = 0.0
    for i in range(len(points)):
        xi = points[i]["x"]
        yi = points[i]["y"]
        for j in range(i + 1, len(points)):
            dx = xi - points[j]["x"]
            dy = yi - points[j]["y"]
            d = math.hypot(dx, dy)
            if d > best:
                best = d
    return best


def _max_chord_diameter_mm(
    points: List[Dict[str, float]],
    pixel_spacing: Optional[List[float]],
) -> Optional[float]:
    """Compute max chord diameter in mm using anisotropic pixel spacing."""

    if len(points) < 2 or not pixel_spacing or len(pixel_spacing) < 2:
        return None

    row_spacing = float(pixel_spacing[0])
    col_spacing = float(pixel_spacing[1])

    best = 0.0
    for i in range(len(points)):
        xi = points[i]["x"]
        yi = points[i]["y"]
        for j in range(i + 1, len(points)):
            dx_mm = (xi - points[j]["x"]) * col_spacing
            dy_mm = (yi - points[j]["y"]) * row_spacing
            d = math.hypot(dx_mm, dy_mm)
            if d > best:
                best = d
    return best


def extract_nodule_level_from_xml(
    xml_paths: List[str],
    sop_uid_pixel_spacing: Dict[str, List[float]],
    single_reader: bool = False,
    reader_index: int = 1,
) -> Dict:
    """Extract nodule-level fields from XML while keeping XML source unchanged."""

    summary = {
        "xml_count": len(xml_paths),
        "single_reader_mode": single_reader,
        "reader_index": reader_index,
        "reading_session_count": 0,
        "original_reading_session_count": 0,
        "unblinded_nodule_count": 0,
        "roi_count": 0,
        "non_nodule_count": 0,
        "small_nodule_count": 0,
        "inclusion_true_roi_count": 0,
        "inclusion_false_roi_count": 0,
        "inclusion_unknown_roi_count": 0,
        "usable_roi_count": 0,
        "usable_nodule_count": 0,
        "nodule_annotations": [],
    }

    for xml_path_text in xml_paths:
        xml_path = Path(xml_path_text)
        if not xml_path.exists():
            continue

        root = ET.parse(xml_path).getroot()
        sessions = [node for node in root.iter() if _strip_namespace(node.tag) == "readingSession"]
        summary["original_reading_session_count"] += len(sessions)

        sessions_to_use = sessions
        if single_reader and sessions:
            safe_index = max(1, reader_index)
            selected = min(safe_index, len(sessions)) - 1
            sessions_to_use = [sessions[selected]]

        summary["reading_session_count"] += len(sessions_to_use)

        for session_index, session in enumerate(sessions_to_use, start=1):
            reader_id = _text_of_first_child(session, "servicingRadiologistID")
            summary["non_nodule_count"] += len(_children_by_local_name(session, "nonNodule"))
            summary["small_nodule_count"] += len(_children_by_local_name(session, "smallNodule"))

            for read_nodule in _children_by_local_name(session, "unblindedReadNodule"):
                summary["unblinded_nodule_count"] += 1

                nodule_id = _text_of_first_child(read_nodule, "noduleID") or "unknown_nodule"
                characteristics = _parse_characteristics(read_nodule)

                z_positions: List[float] = []
                sop_uids = set()
                roi_count = 0
                roi_annotations: List[Dict] = []
                nodule_usable_roi_count = 0
                nodule_max_diameter_mm = None
                nodule_max_slice: Optional[Dict] = None

                for roi_index, roi in enumerate(_children_by_local_name(read_nodule, "roi"), start=1):
                    z_position = _parse_float(_text_of_first_child(roi, "imageZposition"))
                    if z_position is None:
                        continue

                    edge_points = _parse_edge_points(roi)
                    # Drop ROIs that do not contain a usable contour.
                    if len(edge_points) < 2:
                        continue

                    roi_count += 1
                    summary["roi_count"] += 1
                    z_positions.append(z_position)

                    sop_uid = _text_of_first_child(roi, "imageSOP_UID")
                    if sop_uid:
                        sop_uids.add(sop_uid)

                    roi_pixel_spacing = sop_uid_pixel_spacing.get(sop_uid) if sop_uid else None

                    inclusion = _parse_bool(_text_of_first_child(roi, "inclusion"))
                    if inclusion is True:
                        summary["inclusion_true_roi_count"] += 1
                    elif inclusion is False:
                        summary["inclusion_false_roi_count"] += 1
                    else:
                        summary["inclusion_unknown_roi_count"] += 1

                    diameter_px = _max_chord_diameter_px(edge_points)
                    diameter_mm = _max_chord_diameter_mm(edge_points, roi_pixel_spacing)

                    # A usable ROI for 2D size estimation: contour exists, spacing exists, not explicitly excluded.
                    is_usable_roi = (
                        len(edge_points) >= 2
                        and roi_pixel_spacing is not None
                        and inclusion is not False
                    )
                    if is_usable_roi:
                        nodule_usable_roi_count += 1
                        summary["usable_roi_count"] += 1
                        if diameter_mm is not None:
                            if nodule_max_diameter_mm is None or diameter_mm > nodule_max_diameter_mm:
                                nodule_max_diameter_mm = diameter_mm

                    # Track the largest slice for each nodule.
                    # Prefer mm-based diameter; if missing, fall back to px-based diameter.
                    candidate_score = diameter_mm if diameter_mm is not None else diameter_px
                    if candidate_score is not None:
                        current_score = None if nodule_max_slice is None else nodule_max_slice.get("selection_score")
                        if current_score is None or candidate_score > current_score:
                            nodule_max_slice = {
                                "roi_index": roi_index,
                                "image_sop_uid": sop_uid,
                                "image_z_position": z_position,
                                "pixel_spacing": roi_pixel_spacing,
                                "diameter_px_maxchord": diameter_px,
                                "diameter_mm_maxchord": diameter_mm,
                                "is_usable_roi": is_usable_roi,
                                "selection_metric": "diameter_mm_maxchord" if diameter_mm is not None else "diameter_px_maxchord",
                                "selection_score": candidate_score,
                            }

                    roi_annotations.append(
                        {
                            "roi_index": roi_index,
                            "image_z_position": z_position,
                            "image_sop_uid": sop_uid,
                            "inclusion": inclusion,
                            "pixel_spacing": roi_pixel_spacing,
                            "edge_point_count": len(edge_points),
                            "is_usable_roi": is_usable_roi,
                            "diameter_px_maxchord": diameter_px,
                            "diameter_mm_maxchord": diameter_mm,
                            "edge_map": edge_points,
                        }
                    )

                if roi_count == 0:
                    continue

                summary["nodule_annotations"].append(
                    {
                        "xml_path": str(xml_path),
                        "session_index": session_index,
                        "reader_id": reader_id,
                        "nodule_id": nodule_id,
                        "roi_count": roi_count,
                        "z_min": min(z_positions),
                        "z_max": max(z_positions),
                        "sop_uid_count": len(sop_uids),
                        "usable_roi_count": nodule_usable_roi_count,
                        "is_usable_nodule": nodule_usable_roi_count > 0,
                        "diameter_mm_maxchord": nodule_max_diameter_mm,
                        "max_slice": nodule_max_slice,
                        "characteristics": characteristics,
                        "roi_annotations": roi_annotations,
                    }
                )
                if nodule_usable_roi_count > 0:
                    summary["usable_nodule_count"] += 1

    return summary


def to_record(
    series_dir: Path,
    dataset_root: Path,
    modality: str,
    series_uid: str | None,
    single_reader: bool,
    reader_index: int,
    xml_paths: Optional[List[str]] = None,
) -> SeriesScanResult:
    patient_id, study_id, series_id = split_ids(series_dir, dataset_root)
    dicom_count = len(list(series_dir.glob("*.dcm")))
    if xml_paths is None:
        xml_paths = sorted(str(path) for path in series_dir.glob("*.xml"))
    sop_uid_pixel_spacing = build_sop_uid_pixel_spacing_index(series_dir)
    xml_clean = extract_nodule_level_from_xml(
        xml_paths,
        sop_uid_pixel_spacing,
        single_reader=single_reader,
        reader_index=reader_index,
    ) if xml_paths else {
        "xml_count": 0,
        "single_reader_mode": single_reader,
        "reader_index": reader_index,
        "reading_session_count": 0,
        "original_reading_session_count": 0,
        "unblinded_nodule_count": 0,
        "roi_count": 0,
        "non_nodule_count": 0,
        "small_nodule_count": 0,
        "inclusion_true_roi_count": 0,
        "inclusion_false_roi_count": 0,
        "inclusion_unknown_roi_count": 0,
        "usable_roi_count": 0,
        "usable_nodule_count": 0,
        "nodule_annotations": [],
    }

    return SeriesScanResult(
        patient_id=patient_id,
        study_id=study_id,
        series_id=series_id,
        series_dir=str(series_dir),
        modality=modality,
        dicom_count=dicom_count,
        xml_paths=xml_paths,
        series_instance_uid=series_uid,
        xml_clean=xml_clean,
    )


def save_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")


def save_csv(path: Path, rows: List[SeriesScanResult]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "patient_id",
                "study_id",
                "series_id",
                "series_dir",
                "modality",
                "dicom_count",
                "xml_count",
                "xml_paths",
                "series_instance_uid",
                "xml_unblinded_nodule_count",
                "xml_roi_count",
                "xml_non_nodule_count",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "patient_id": row.patient_id,
                    "study_id": row.study_id,
                    "series_id": row.series_id,
                    "series_dir": row.series_dir,
                    "modality": row.modality,
                    "dicom_count": row.dicom_count,
                    "xml_count": len(row.xml_paths),
                    "xml_paths": ";".join(row.xml_paths),
                    "series_instance_uid": row.series_instance_uid or "",
                    "xml_unblinded_nodule_count": row.xml_clean.get("unblinded_nodule_count", 0),
                    "xml_roi_count": row.xml_clean.get("roi_count", 0),
                    "xml_non_nodule_count": row.xml_clean.get("non_nodule_count", 0),
                }
            )


def main() -> None:
    args = build_parser().parse_args()

    dataset_root = Path(args.dataset_root).resolve()
    output_dir = Path(args.output_dir).resolve()
    xml_root = Path(args.xml_root).resolve() if args.xml_root else None

    if not dataset_root.exists():
        raise FileNotFoundError(f"Dataset root not found: {dataset_root}")
    if xml_root is not None and not xml_root.exists():
        raise FileNotFoundError(f"XML root not found: {xml_root}")

    require_xml = args.require_xml and not args.allow_no_xml
    reader_index = max(1, int(args.reader_index))
    progress_every_series = int(args.progress_every_series)

    print(f"[start] dataset_root={dataset_root}", flush=True)
    print(f"[start] output_dir={output_dir}", flush=True)
    if xml_root is not None:
        print(f"[start] xml_root={xml_root}", flush=True)
    print(f"[start] require_xml={require_xml}, single_reader={args.single_reader}", flush=True)

    xml_by_series_uid: Optional[Dict[str, List[str]]] = None
    if xml_root is not None:
        xml_by_series_uid = build_xml_index_by_series_uid(xml_root)

    print("[stage] discovering series directories...", flush=True)

    series_dirs = discover_series_dirs(dataset_root, progress_every_dirs=int(args.progress_every_dirs))
    print(f"[stage] processing series metadata: total={len(series_dirs)}", flush=True)

    total_series = 0
    total_ct = 0
    total_ct_with_xml = 0
    total_non_ct = 0

    ct_kept: List[SeriesScanResult] = []
    dropped_non_ct: List[SeriesScanResult] = []
    dropped_ct_without_xml: List[SeriesScanResult] = []

    for series_idx, series_dir in enumerate(series_dirs, start=1):
        total_series += 1
        modality, series_uid = read_modality_and_uid(series_dir)

        matched_xml_paths: Optional[List[str]] = None
        if xml_by_series_uid is not None:
            matched_xml_paths = xml_by_series_uid.get(series_uid, []) if series_uid else []

        result = to_record(
            series_dir,
            dataset_root,
            modality,
            series_uid,
            single_reader=args.single_reader,
            reader_index=reader_index,
            xml_paths=matched_xml_paths,
        )

        if modality != "CT":
            total_non_ct += 1
            dropped_non_ct.append(result)
            continue

        total_ct += 1
        if result.xml_paths:
            total_ct_with_xml += 1
            ct_kept.append(result)
            continue

        if require_xml:
            dropped_ct_without_xml.append(result)
        else:
            ct_kept.append(result)

        if progress_every_series > 0 and (series_idx % progress_every_series == 0 or series_idx == len(series_dirs)):
            _render_progress(
                prefix="series-scan",
                current=series_idx,
                total=len(series_dirs),
                suffix=f"ct={total_ct}, matched_xml={total_ct_with_xml}",
            )

    if require_xml and total_ct > 0 and total_ct_with_xml == 0:
        if xml_root is not None:
            raise RuntimeError(
                "No XML annotations matched any CT series by SeriesInstanceUID. "
                f"dataset_root={dataset_root}, xml_root={xml_root}."
            )
        raise RuntimeError(
            "No XML annotations were found for any CT series. "
            "Check that --dataset-root points to a LIDC dataset copy containing XML files."
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    kept_json = output_dir / "ct_lung_series.json"
    kept_csv = output_dir / "ct_lung_series.csv"
    report_json = output_dir / "scan_report.json"
    dropped_non_ct_json = output_dir / "dropped_non_ct.json"
    dropped_no_xml_json = output_dir / "dropped_ct_without_xml.json"

    save_json(kept_json, [item.__dict__ for item in ct_kept])
    save_csv(kept_csv, ct_kept)
    save_json(dropped_non_ct_json, [item.__dict__ for item in dropped_non_ct])
    save_json(dropped_no_xml_json, [item.__dict__ for item in dropped_ct_without_xml])

    report = {
        "dataset_root": str(dataset_root),
        "output_dir": str(output_dir),
        "xml_root": str(xml_root) if xml_root is not None else None,
        "require_xml": require_xml,
        "single_reader_mode": args.single_reader,
        "reader_index": reader_index,
        "total_series_found": total_series,
        "total_ct_series": total_ct,
        "total_ct_with_xml": total_ct_with_xml,
        "total_non_ct_series": total_non_ct,
        "kept_ct_series": len(ct_kept),
        "dropped_non_ct_series": len(dropped_non_ct),
        "dropped_ct_without_xml": len(dropped_ct_without_xml),
        "files": {
            "ct_lung_series_json": str(kept_json),
            "ct_lung_series_csv": str(kept_csv),
            "scan_report_json": str(report_json),
            "dropped_non_ct_json": str(dropped_non_ct_json),
            "dropped_ct_without_xml_json": str(dropped_no_xml_json),
        },
    }
    save_json(report_json, report)

    print("=== CT-Lung dataset creation done ===")
    print(f"dataset_root: {dataset_root}")
    print(f"total_series_found: {total_series}")
    print(f"total_ct_series: {total_ct}")
    print(f"total_ct_with_xml: {total_ct_with_xml}")
    print(f"kept_ct_series: {len(ct_kept)}")
    print(f"total_non_ct_series: {total_non_ct}")
    print(f"dropped_ct_without_xml: {len(dropped_ct_without_xml)}")
    print(f"manifest_json: {kept_json}")
    print(f"manifest_csv: {kept_csv}")
    print(f"report_json: {report_json}")


if __name__ == "__main__":
    main()
