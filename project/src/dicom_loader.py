"""Utilities for loading and sorting LIDC-IDRI DICOM slices."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import pydicom
from pydicom.dataset import FileDataset


@dataclass(frozen=True)
class DicomSlice:
    """Metadata needed for annotation matching and downstream processing."""

    path: Path
    z_position: float
    pixel_spacing: Tuple[float, float]
    instance_number: Optional[int]
    sop_instance_uid: Optional[str]


@dataclass(frozen=True)
class DicomVolume:
    """Ordered CT series with per-slice metadata."""

    series_dir: Path
    slices: List[DicomSlice]

    @property
    def z_positions(self) -> List[float]:
        return [item.z_position for item in self.slices]

    @property
    def sop_uid_index(self) -> Dict[str, DicomSlice]:
        """Index slices by SOP Instance UID for exact XML-DICOM alignment."""

        index: Dict[str, DicomSlice] = {}
        for item in self.slices:
            if item.sop_instance_uid:
                index[item.sop_instance_uid] = item
        return index


def list_dicom_files(series_dir: Path | str) -> List[Path]:
    """Recursively list DICOM files in a series directory."""

    root = Path(series_dir)
    if not root.exists():
        raise FileNotFoundError(f"Series directory does not exist: {root}")

    files = sorted(root.rglob("*.dcm"))
    if not files:
        raise FileNotFoundError(f"No DICOM files were found under: {root}")
    return files


def _as_float_sequence(value: Sequence[float] | str | None) -> Optional[List[float]]:
    if value is None:
        return None

    if isinstance(value, str):
        parts = [part.strip() for part in value.split("\\") if part.strip()]
        return [float(part) for part in parts]

    return [float(item) for item in value]


def _extract_z_position(ds: FileDataset, file_path: Path) -> float:
    """Extract slice z-position from standard DICOM fields."""

    ipp = _as_float_sequence(getattr(ds, "ImagePositionPatient", None))
    if ipp and len(ipp) >= 3:
        return ipp[2]

    if hasattr(ds, "SliceLocation"):
        return float(ds.SliceLocation)

    raise ValueError(
        f"Cannot determine z-position for DICOM slice: {file_path} "
        "(missing ImagePositionPatient and SliceLocation)."
    )


def _extract_pixel_spacing(ds: FileDataset, file_path: Path) -> Tuple[float, float]:
    spacing = _as_float_sequence(getattr(ds, "PixelSpacing", None))
    if spacing and len(spacing) >= 2:
        return spacing[0], spacing[1]

    raise ValueError(f"Missing PixelSpacing in DICOM slice: {file_path}")


def _to_dicom_slice(file_path: Path) -> DicomSlice:
    ds = pydicom.dcmread(str(file_path), stop_before_pixels=True)
    z_position = _extract_z_position(ds, file_path)
    pixel_spacing = _extract_pixel_spacing(ds, file_path)

    return DicomSlice(
        path=file_path,
        z_position=float(z_position),
        pixel_spacing=(float(pixel_spacing[0]), float(pixel_spacing[1])),
        instance_number=int(ds.InstanceNumber) if hasattr(ds, "InstanceNumber") else None,
        sop_instance_uid=str(ds.SOPInstanceUID) if hasattr(ds, "SOPInstanceUID") else None,
    )


def load_dicom_series(series_dir: Path | str) -> DicomVolume:
    """Load all DICOM slices and sort strictly by z-axis position."""

    root = Path(series_dir)
    dicom_files = list_dicom_files(root)

    slices = [_to_dicom_slice(path) for path in dicom_files]
    slices.sort(key=lambda item: item.z_position)

    return DicomVolume(series_dir=root, slices=slices)


def find_closest_slice_by_z(
    volume: DicomVolume,
    target_z: float,
    tolerance_mm: float = 0.5,
) -> Optional[DicomSlice]:
    """Find the nearest DICOM slice to an XML z-position within tolerance."""

    if not volume.slices:
        return None

    best = min(volume.slices, key=lambda item: abs(item.z_position - target_z))
    if abs(best.z_position - target_z) <= tolerance_mm:
        return best
    return None


def find_slice_by_sop_uid(volume: DicomVolume, sop_uid: str | None) -> Optional[DicomSlice]:
    """Find a DICOM slice by exact SOP Instance UID."""

    if sop_uid is None:
        return None
    return volume.sop_uid_index.get(str(sop_uid).strip())
