"""Parser for LIDC-IDRI XML nodule contour annotations."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple
import xml.etree.ElementTree as ET


@dataclass(frozen=True)
class ContourAnnotation:
    """A contour for one nodule on a specific z slice."""

    z_position: float
    image_sop_uid: str | None
    points: List[Tuple[float, float]]


@dataclass(frozen=True)
class NoduleAnnotation:
    """All contours associated with one LIDC nodule."""

    nodule_id: str
    session_index: int
    reader_id: str | None
    contours: List[ContourAnnotation]


def _strip_namespace(tag: str) -> str:
    return tag.split("}", 1)[-1] if "}" in tag else tag


def _children_by_local_name(element: ET.Element, local_name: str) -> List[ET.Element]:
    return [child for child in list(element) if _strip_namespace(child.tag) == local_name]


def _first_child_by_local_name(element: ET.Element, local_name: str) -> ET.Element | None:
    children = _children_by_local_name(element, local_name)
    return children[0] if children else None


def _text_of_first_child(element: ET.Element, local_name: str) -> str | None:
    child = _first_child_by_local_name(element, local_name)
    if child is None or child.text is None:
        return None
    return child.text.strip()


def parse_lidc_xml(xml_path: Path | str) -> List[NoduleAnnotation]:
    """Parse LIDC XML and return nodules with per-slice contour points."""

    path = Path(xml_path)
    if not path.exists():
        raise FileNotFoundError(f"XML file does not exist: {path}")

    root = ET.parse(path).getroot()
    nodules: List[NoduleAnnotation] = []

    reading_sessions = [
        element
        for element in root.iter()
        if _strip_namespace(element.tag) == "readingSession"
    ]

    for session_index, session in enumerate(reading_sessions, start=1):
        reader_id = _text_of_first_child(session, "servicingRadiologistID")
        for read_nodule in _children_by_local_name(session, "unblindedReadNodule"):
            raw_nodule_id = _text_of_first_child(read_nodule, "noduleID")
            nodule_id = raw_nodule_id or f"nodule_{len(nodules) + 1}"
            contours: List[ContourAnnotation] = []

            for roi in _children_by_local_name(read_nodule, "roi"):
                z_text = _text_of_first_child(roi, "imageZposition")
                if z_text is None:
                    continue

                image_sop_uid = _text_of_first_child(roi, "imageSOP_UID")

                points: List[Tuple[float, float]] = []
                for edge_map in _children_by_local_name(roi, "edgeMap"):
                    x_text = _text_of_first_child(edge_map, "xCoord")
                    y_text = _text_of_first_child(edge_map, "yCoord")
                    if x_text is None or y_text is None:
                        continue
                    points.append((float(x_text), float(y_text)))

                if points:
                    contours.append(
                        ContourAnnotation(
                            z_position=float(z_text),
                            image_sop_uid=image_sop_uid,
                            points=points,
                        )
                    )

            if contours:
                nodules.append(
                    NoduleAnnotation(
                        nodule_id=nodule_id,
                        session_index=session_index,
                        reader_id=reader_id,
                        contours=contours,
                    )
                )

    return nodules
