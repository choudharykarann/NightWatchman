from __future__ import annotations

import numpy as np
import pytest

from nightwatchman.detect import decode_grid, letterbox, nms
from nightwatchman.geometry import expand, intersects, iou, point_in_polygon

SQUARE = [(0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8)]


def test_iou_identical_disjoint_and_half_overlap() -> None:
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50 / 150)


def test_iou_of_degenerate_box_is_zero() -> None:
    assert iou((5, 5, 5, 5), (0, 0, 10, 10)) == 0.0


@pytest.mark.parametrize(
    ("point", "inside"),
    [((0.5, 0.5), True), ((0.1, 0.5), False), ((0.5, 0.9), False), ((0.79, 0.21), True)],
)
def test_point_in_square(point: tuple[float, float], inside: bool) -> None:
    assert point_in_polygon(point, SQUARE) is inside


def test_point_in_concave_polygon() -> None:
    # An L shape: the notch at top-right is outside.
    ell = [(0, 0), (0.5, 0), (0.5, 0.5), (1, 0.5), (1, 1), (0, 1)]
    assert point_in_polygon((0.25, 0.25), ell)
    assert not point_in_polygon((0.75, 0.25), ell)


def test_polygon_with_fewer_than_three_points_contains_nothing() -> None:
    assert not point_in_polygon((0.5, 0.5), [(0, 0), (1, 1)])


def test_expand_and_intersects() -> None:
    assert expand((10, 10, 20, 20), 2.0, 1.0) == (5, 10, 25, 20)
    assert intersects((0, 0, 10, 10), (9, 9, 20, 20))
    assert not intersects((0, 0, 10, 10), (10, 0, 20, 10))  # touching edges do not count


def test_nms_keeps_best_of_overlapping_and_all_separate_boxes() -> None:
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], dtype=np.float32)
    scores = np.array([0.6, 0.9, 0.5], dtype=np.float32)
    assert nms(boxes, scores, 0.45) == [1, 2]
    assert nms(np.empty((0, 4), np.float32), np.empty(0, np.float32), 0.45) == []


def test_letterbox_preserves_aspect_and_pads_grey() -> None:
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    tensor, ratio = letterbox(image, 640)
    assert tensor.shape == (3, 640, 640)
    assert ratio == pytest.approx(3.2)
    assert tensor[0, 0, 0] == 0  # image area
    assert tensor[0, 639, 639] == 114  # padding


def test_decode_grid_maps_cell_offsets_to_pixels() -> None:
    raw = np.zeros((8400, 85), dtype=np.float32)
    out = decode_grid(raw, 640)
    assert out.shape == (8400, 85)
    # First stride-8 cell: centre (0, 0), exp(0) * 8 = 8 px wide.
    assert tuple(out[0, :4]) == (0.0, 0.0, 8.0, 8.0)
    # Last cell of the stride-32 map sits at grid (19, 19).
    assert tuple(out[-1, :4]) == (19 * 32.0, 19 * 32.0, 32.0, 32.0)
