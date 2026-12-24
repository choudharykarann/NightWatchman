"""Drawing helpers for the live view and event thumbnails."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import cv2
import numpy as np

from .geometry import Box
from .orders.schema import Zones
from .types import Frame, Track

AMBER = (0, 190, 255)
CYAN = (230, 200, 60)
RED = (60, 60, 240)


def _scale(frame: Frame) -> float:
    return float(max(frame.shape[:2])) / 900.0


def draw_zones(frame: Frame, zones: Zones) -> None:
    h, w = frame.shape[:2]
    s = _scale(frame)
    for name, polygon in zones.items():
        pts = np.array([(int(x * w), int(y * h)) for x, y in polygon], dtype=np.int32)
        if len(polygon) == 2:  # a tripwire
            cv2.line(frame, tuple(map(int, pts[0])), tuple(map(int, pts[1])), RED,
                     max(2, round(3 * s)), cv2.LINE_AA)  # fmt: skip
        else:
            cv2.polylines(frame, [pts], isClosed=True, color=CYAN, thickness=max(1, round(2 * s)))
        x, y = pts.min(axis=0)
        cv2.putText(frame, name, (int(x) + 6, int(y) + int(22 * s)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6 * s, CYAN, max(1, round(2 * s)), cv2.LINE_AA)  # fmt: skip


def draw_boxes(
    frame: Frame,
    boxes: Iterable[Box],
    labels: Sequence[str] = (),
    colour: tuple[int, int, int] = AMBER,
) -> None:
    s = _scale(frame)
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), colour, max(2, round(2 * s)))
        if i < len(labels):
            cv2.putText(frame, labels[i], (int(x1), max(14, int(y1) - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55 * s, colour, max(1, round(2 * s)),
                        cv2.LINE_AA)  # fmt: skip


def live_view(frame: Frame, tracks: Sequence[Track], zones: Zones) -> Frame:
    out = frame.copy()
    draw_zones(out, zones)
    draw_boxes(out, [t.box for t in tracks], [f"{t.label} #{t.id}" for t in tracks])
    return out


def thumbnail(frame: Frame, boxes: Sequence[Box], zones: Zones, width: int = 640) -> Frame:
    out = frame.copy()
    draw_zones(out, zones)
    draw_boxes(out, boxes, colour=RED)
    h, w = out.shape[:2]
    if w > width:
        out = cv2.resize(out, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)
    return out


def coordinate_grid(frame: Frame, step: float = 0.1) -> Frame:
    """Overlay a labelled 0..1 grid, for reading zone coordinates off a frame."""
    out = frame.copy()
    h, w = out.shape[:2]
    s = _scale(out)
    n = round(1 / step)
    for i in range(1, n):
        x, y = int(w * i / n), int(h * i / n)
        cv2.line(out, (x, 0), (x, h), CYAN, 1, cv2.LINE_AA)
        cv2.line(out, (0, y), (w, y), CYAN, 1, cv2.LINE_AA)
        label = f"{i / n:.1f}"
        cv2.putText(out, label, (x + 4, int(18 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * s, AMBER,
                    max(1, round(2 * s)), cv2.LINE_AA)  # fmt: skip
        cv2.putText(out, label, (4, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * s, AMBER,
                    max(1, round(2 * s)), cv2.LINE_AA)  # fmt: skip
    return out


def habits_picture(frame: Frame, came: Sequence[float], ways: Sequence[int | None],
                   cols: int, rows: int, caption: str) -> Frame:  # fmt: skip
    """Draw what a camera has learned over one of its frames.

    ``came`` is, for each grid cell, the share of tracks that came near it:
    the brighter the cell, the more usual it is to be there. ``ways`` is the
    compass bin (0 = right, clockwise) most tracks move in there, or None.
    """
    h, w = frame.shape[:2]
    s = _scale(frame)
    dim = cv2.addWeighted(frame, 0.45, np.zeros_like(frame), 0.55, 0)
    grid = np.asarray(came, dtype=np.float32).reshape(rows, cols)
    grid = grid / max(float(np.max(grid)), 1e-6)
    heat = np.clip(cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC), 0.0, 1.0)[:, :, None]
    amber = np.zeros_like(frame)
    amber[:] = (40, 170, 255)
    out = (frame * heat * 0.55 + amber * heat * 0.45 + dim * (1 - heat)).astype(np.uint8)
    cw, ch = w / cols, h / rows
    for i, way in enumerate(ways):
        if way is None:
            continue
        row, col = divmod(i, cols)
        cx, cy = (col + 0.5) * cw, (row + 0.5) * ch
        angle = way * 2 * np.pi / 8
        dx, dy = np.cos(angle) * cw * 0.3, np.sin(angle) * ch * 0.3
        start, end = (int(cx - dx), int(cy - dy)), (int(cx + dx), int(cy + dy))
        cv2.arrowedLine(out, start, end, (255, 255, 255), max(1, round(2 * s)), cv2.LINE_AA,
                        tipLength=0.4)  # fmt: skip
    bar = np.full((round(34 * s), w, 3), 24, dtype=np.uint8)
    cv2.putText(bar, caption, (round(10 * s), round(23 * s)), cv2.FONT_HERSHEY_SIMPLEX,
                0.5 * s, (235, 235, 235), max(1, round(s)), cv2.LINE_AA)  # fmt: skip
    return np.vstack([out, bar])
