"""Small, dependency-free geometry helpers. Boxes are (x1, y1, x2, y2)."""

from __future__ import annotations

from collections.abc import Sequence

Box = tuple[float, float, float, float]
Point = tuple[float, float]


def area(box: Box) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def iou(a: Box, b: Box) -> float:
    """Intersection over union of two boxes; 0.0 when they do not overlap."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    union = area(a) + area(b) - inter
    return inter / union if union > 0.0 else 0.0


def center(box: Box) -> Point:
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def foot(box: Box) -> Point:
    """Bottom-centre of a box: where a standing person touches the ground."""
    return ((box[0] + box[2]) / 2.0, box[3])


def expand(box: Box, sx: float, sy: float) -> Box:
    """Scale a box about its centre by sx horizontally and sy vertically."""
    cx, cy = center(box)
    hw, hh = (box[2] - box[0]) * sx / 2.0, (box[3] - box[1]) * sy / 2.0
    return (cx - hw, cy - hh, cx + hw, cy + hh)


def intersects(a: Box, b: Box) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _side(a: Point, b: Point, p: Point) -> float:
    """Positive when p is left of the directed line a -> b, negative when right."""
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def segments_cross(p1: Point, p2: Point, q1: Point, q2: Point) -> bool:
    """True when segment p1-p2 properly crosses segment q1-q2.

    Touching an endpoint or running along the other segment does not count: a
    track that stops exactly on a tripwire has not crossed it yet.
    """
    d1, d2 = _side(q1, q2, p1), _side(q1, q2, p2)
    d3, d4 = _side(p1, p2, q1), _side(p1, p2, q2)
    return d1 * d2 < 0 and d3 * d4 < 0


def point_in_polygon(point: Point, polygon: Sequence[Point]) -> bool:
    """Ray-casting test. Points exactly on an edge may land on either side."""
    x, y = point
    inside = False
    n = len(polygon)
    if n < 3:
        return False
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside
