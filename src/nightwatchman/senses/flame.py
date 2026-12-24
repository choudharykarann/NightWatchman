"""Flame: a fire-coloured region that flickers in place."""

from __future__ import annotations

from collections import deque

import cv2
import numpy as np

from .base import Sense, Signal, View, register
from .pixels import Earlier, thumbnail


def fire_coloured(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pixels in the colours of flame, and the hottest of them.

    The first mask is red-orange-yellow: bright, saturated, red over green over
    blue. The second is its yellow-white core. A flame has both; orange
    clothing, brick and wood have the first without much of the second.
    """
    b, g, r = (image[:, :, i].astype(np.int16) for i in range(3))
    fire = np.asarray((r > 185) & (r >= g) & (g > b + 20) & (r - b > 95) & (g > 70))
    return fire, np.asarray(fire & (r > 220) & (g > 170))


@register
class Flame(Sense):
    name = "flame"
    watches_for = "visible flames: a bright fire-coloured area that flickers (not smoke)"
    phrases = ("fire", "flames", "something burning", "catches fire")
    example = ("Tell me the moment anything catches fire.", "Are there visible flames?")
    verifier_note = (
        "A colour sensor saw a bright orange or yellow area flickering in place. Lamps, "
        "screens, reflections, sunsets and high-visibility clothing can do the same."
    )

    WIDTH = 160
    MIN_AREA = 0.004  # share of the picture that must be fire-coloured
    CHURN = 0.10  # share of that area that must change shape between looks
    HOT = 0.12  # share of that area that must be yellow-white
    DRIFT = 0.08  # the area's centre may wander this share of the picture's width
    WINDOW_S = 2.0
    SHARE = 0.6
    MIN_SAMPLES = 6
    GRID = 4

    def __init__(self) -> None:
        self._earlier = Earlier()
        self._history: deque[tuple[float, bool, float, float]] = deque()

    def update(self, view: View) -> list[Signal]:
        fire, hot = fire_coloured(thumbnail(view.frame, self.WIDTH))
        mask = fire.astype(np.uint8)
        before = self._earlier.push(mask, view.t)
        area = int(mask.sum())
        flickering, cx, cy = False, 0.0, 0.0
        if area >= self.MIN_AREA * mask.size and before is not None and before.shape == mask.shape:
            either = int(np.count_nonzero(mask | before))
            churn = np.count_nonzero(mask ^ before) / max(either, 1)
            ys, xs = np.nonzero(mask)
            cx, cy = float(xs.mean()) / mask.shape[1], float(ys.mean()) / mask.shape[0]
            flickering = bool(churn >= self.CHURN and hot.sum() >= self.HOT * area)
        self._history.append((view.t, flickering, cx, cy))
        while self._history and view.t - self._history[0][0] > self.WINDOW_S:
            self._history.popleft()

        lit = [(x, y) for _, flag, x, y in self._history if flag]
        covers = view.t - self._history[0][0] >= 0.7 * self.WINDOW_S
        enough = len(self._history) >= self.MIN_SAMPLES and len(lit) >= self.SHARE * len(
            self._history
        )
        if not (flickering and covers and enough):
            return []
        # A flame changes shape where it is. A person in an orange vest changes
        # shape too, but by walking, so the patch's centre travels.
        if max(x for x, _ in lit) - min(x for x, _ in lit) > self.DRIFT:
            return []
        if max(y for _, y in lit) - min(y for _, y in lit) > self.DRIFT:
            return []

        w, h = view.size
        x, y, bw, bh = cv2.boundingRect(mask)
        sx, sy = w / mask.shape[1], h / mask.shape[0]
        box = (x * sx, y * sy, (x + bw) * sx, (y + bh) * sy)
        cell = min(int(cy * self.GRID), self.GRID - 1) * self.GRID + min(
            int(cx * self.GRID), self.GRID - 1
        )
        detail = (
            f"flickering fire-coloured area covering {area / mask.size:.1%} of the picture "
            f"for {view.t - self._history[0][0]:.0f}s"
        )
        return [Signal(self.name, view.t, detail, (box,), (), cell)]
