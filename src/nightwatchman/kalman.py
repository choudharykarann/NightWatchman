"""A constant-velocity Kalman filter for one tracked box.

State is the box centre and its velocity in pixels per second. Frames do not
arrive at a fixed rate here (the motion gate skips still ones and live sources
drop frames under load), so every prediction takes the real elapsed time
instead of assuming one step per frame.

Noise is scaled by the size of the box: a person filling the frame moves many
more pixels per second than the same person far away.
"""

from __future__ import annotations

import numpy as np

from .geometry import Box, center

ACCEL = 1.5  # how hard a subject can change speed, in box-sizes per second squared
MEASURE = 0.06  # detector jitter of the box centre, in box-sizes
START_SPEED = 1.0  # prior on speed for a new track, in box-sizes per second
SIZE_SMOOTHING = 0.4  # weight of the newest detection in the smoothed width/height

_H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])


class KalmanBox:
    def __init__(self, box: Box, t: float) -> None:
        cx, cy = center(box)
        self.w, self.h = box[2] - box[0], box[3] - box[1]
        self.t = t
        self.x = np.array([cx, cy, 0.0, 0.0])
        s = self._scale
        self.P = np.diag([(MEASURE * s) ** 2] * 2 + [(START_SPEED * s) ** 2] * 2)

    @property
    def _scale(self) -> float:
        return max(self.w, self.h, 1.0)

    @property
    def box(self) -> Box:
        cx, cy = float(self.x[0]), float(self.x[1])
        return (cx - self.w / 2, cy - self.h / 2, cx + self.w / 2, cy + self.h / 2)

    @property
    def velocity(self) -> tuple[float, float]:
        """Pixels per second, (right, down) positive."""
        return float(self.x[2]), float(self.x[3])

    def predict(self, t: float) -> Box:
        """Move the state forward to time ``t`` and return where the box should be."""
        dt = t - self.t
        if dt > 0:
            F = np.eye(4)
            F[0, 2] = F[1, 3] = dt
            a = (ACCEL * self._scale) ** 2
            # Discrete white-noise acceleration: uncertainty grows with the gap.
            q_pp, q_pv, q_vv = a * dt**4 / 4, a * dt**3 / 2, a * dt**2
            Q = np.array(
                [
                    [q_pp, 0.0, q_pv, 0.0],
                    [0.0, q_pp, 0.0, q_pv],
                    [q_pv, 0.0, q_vv, 0.0],
                    [0.0, q_pv, 0.0, q_vv],
                ]
            )
            self.x = F @ self.x
            self.P = F @ self.P @ F.T + Q
            self.t = t
        return self.box

    def update(self, box: Box) -> None:
        """Correct the state with a detection made at the time of the last predict."""
        w, h = box[2] - box[0], box[3] - box[1]
        self.w += SIZE_SMOOTHING * (w - self.w)
        self.h += SIZE_SMOOTHING * (h - self.h)
        R = np.eye(2) * (MEASURE * self._scale) ** 2
        innovation = np.array(center(box)) - _H @ self.x
        S = _H @ self.P @ _H.T + R
        K = self.P @ _H.T @ np.linalg.inv(S)
        self.x = self.x + K @ innovation
        self.P = (np.eye(4) - K @ _H) @ self.P
