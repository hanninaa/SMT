"""Nodule diameter measurements in pixel and millimeter units."""

from __future__ import annotations

from math import sqrt
from typing import Sequence, Tuple


Point = Tuple[float, float]


def contour_diameter_pixels(
    points: Sequence[Point],
    method: str = "max_distance",
) -> float:
    """Compute contour diameter in pixels.

    Methods:
    - max_distance: maximum pairwise Euclidean distance of contour points
    - bbox: maximum of width/height from contour bounding box
    """

    if not points:
        return 0.0

    if method == "bbox":
        xs = [point[0] for point in points]
        ys = [point[1] for point in points]
        return max(max(xs) - min(xs), max(ys) - min(ys))

    max_distance = 0.0
    for i in range(len(points)):
        x1, y1 = points[i]
        for j in range(i + 1, len(points)):
            x2, y2 = points[j]
            distance = sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
            if distance > max_distance:
                max_distance = distance

    return max_distance


def pixels_to_mm(diameter_px: float, pixel_spacing: Tuple[float, float]) -> float:
    """Convert pixel diameter to millimeters using in-plane spacing."""

    row_spacing_mm, col_spacing_mm = pixel_spacing
    avg_spacing_mm = (row_spacing_mm + col_spacing_mm) / 2.0
    return diameter_px * avg_spacing_mm
