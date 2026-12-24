"""Small shared helpers for senses that look at pixels."""

from __future__ import annotations

from collections import deque

import cv2
import numpy as np
from numpy.typing import NDArray

from ..types import Frame

Gray = NDArray[np.uint8]  # a small single-channel image: grey levels or a 0/1 mask


def thumbnail(frame: Frame, width: int) -> Frame:
    h, w = frame.shape[:2]
    return cv2.resize(frame, (width, max(1, round(h * width / w))), interpolation=cv2.INTER_AREA)


class Earlier:
    """Keeps recent small images and hands back the one from about ``gap_s`` ago.

    Comparing with the previous frame would make every measurement depend on
    the frame rate, which changes with load. Comparing with a frame a fixed
    time back does not.
    """

    def __init__(self, gap_s: float = 0.12, keep_s: float = 0.6) -> None:
        self.gap_s = gap_s
        self.keep_s = keep_s
        self._past: deque[tuple[float, Gray]] = deque()

    def push(self, image: Gray, t: float) -> Gray | None:
        """Store ``image`` and return the stored image closest to ``gap_s`` old."""
        while self._past and t - self._past[0][0] > self.keep_s:
            self._past.popleft()
        old = [(abs((t - at) - self.gap_s), img) for at, img in self._past if t - at >= 0.06]
        self._past.append((t, image))
        if not old:
            return None
        return min(old, key=lambda pair: pair[0])[1]
