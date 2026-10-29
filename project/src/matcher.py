"""Match XML contour annotations to DICOM slices by z-position."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

from .dicom_loader import DicomVolume, find_closest_slice_by_z, find_slice_by_sop_uid
from .xml_parser import NoduleAnnotation


@dataclass(frozen=True)
class MatchedContour:
    """A contour that was aligned to one DICOM slice."""

    nodule_id: str
    session_index: int
    reader_id: str | None
    xml_z_position: float
    xml_sop_uid: str | None
    dicom_z_position: float
    dicom_sop_uid: str | None
    match_method: str
    image_path: str
    points: List[Tuple[float, float]]
    pixel_spacing: Tuple[float, float]


def match_nodules_to_slices(
    volume: DicomVolume,
    nodules: Sequence[NoduleAnnotation],
    tolerance_mm: float = 0.5,
) -> Tuple[List[MatchedContour], List[str]]:
    """Return matched contours and warnings for unmatched ROIs."""

    matches: List[MatchedContour] = []
    warnings: List[str] = []

    for nodule in nodules:
        for contour in nodule.contours:
            matched_slice = find_slice_by_sop_uid(volume=volume, sop_uid=contour.image_sop_uid)
            match_method = "sop_uid"

            if matched_slice is None:
                matched_slice = find_closest_slice_by_z(
                    volume=volume,
                    target_z=contour.z_position,
                    tolerance_mm=tolerance_mm,
                )
                match_method = "z_tolerance"

            if matched_slice is None:
                warnings.append(
                    (
                        "No DICOM slice matched "
                        f"nodule={nodule.nodule_id}, session={nodule.session_index}, "
                        f"sop_uid={contour.image_sop_uid}, z={contour.z_position:.3f}"
                    )
                )
                continue

            matches.append(
                MatchedContour(
                    nodule_id=nodule.nodule_id,
                    session_index=nodule.session_index,
                    reader_id=nodule.reader_id,
                    xml_z_position=contour.z_position,
                    xml_sop_uid=contour.image_sop_uid,
                    dicom_z_position=matched_slice.z_position,
                    dicom_sop_uid=matched_slice.sop_instance_uid,
                    match_method=match_method,
                    image_path=str(matched_slice.path),
                    points=contour.points,
                    pixel_spacing=matched_slice.pixel_spacing,
                )
            )

    return matches, warnings
