"""Motion gate: the cheapest stage of the cascade.

Most CCTV frames show nothing happening. Comparing a tiny greyscale copy of
each frame to a slowly updating background costs well under a millisecond and
lets the watch loop skip the detector on still scenes.
"""

from __future__ import annotations

import cv2
import numpy as np
import numpy.typing as npt

from .types import Frame


class MotionGate:
    def __init__(
        self, *, width: int = 160, pixel_delta: int = 18, min_fraction: float = 0.003
    ) -> None:
        self.width = width
        self.pixel_delta = pixel_delta
        self.min_fraction = min_fraction
        self._background: npt.NDArray[np.float32] | None = None

    def update(self, frame: Frame) -> bool:
        """Return True when enough of the frame changed to be worth a detector run."""
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (self.width, max(1, int(h * self.width / w))))
        gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        if self._background is None:
            self._background = gray.astype(np.float32)
            return True  # nothing to compare against yet: look once
        diff = cv2.absdiff(gray, cv2.convertScaleAbs(self._background))
        changed = float((diff > self.pixel_delta).mean())
        cv2.accumulateWeighted(gray, self._background, 0.05)
        return changed >= self.min_fraction
