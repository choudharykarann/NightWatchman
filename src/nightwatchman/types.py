"""Core value types shared by the detector, tracker and rule engine."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field

from cv2.typing import MatLike

from .geometry import Box, Point, center, foot

# An image as OpenCV hands it over: an HxWx3 BGR uint8 array.
Frame = MatLike

# Classes the detector confuses frame to frame. A track may flip between
# members of a group without being split into two tracks.
LABEL_GROUPS: dict[str, str] = {
    "backpack": "bag",
    "handbag": "bag",
    "suitcase": "bag",
    "car": "vehicle",
    "truck": "vehicle",
    "bus": "vehicle",
}


def label_group(label: str) -> str:
    return LABEL_GROUPS.get(label, label)


@dataclass(frozen=True, slots=True)
class Detection:
    box: Box
    score: float
    label: str


@dataclass(slots=True)
class Track:
    """One object followed across frames."""

    id: int
    box: Box
    score: float
    first_seen: float
    last_seen: float
    hits: int = 1
    labels: Counter[str] = field(default_factory=Counter)
    velocity: tuple[float, float] = (0.0, 0.0)  # pixels per second, from the motion model
    # (time, centre x, centre y), newest last
    path: deque[tuple[float, float, float]] = field(default_factory=lambda: deque(maxlen=900))

    @property
    def label(self) -> str:
        """Most frequently assigned class so far."""
        return self.labels.most_common(1)[0][0]

    @property
    def group(self) -> str:
        return label_group(self.label)

    @property
    def center(self) -> Point:
        return center(self.box)

    @property
    def anchor(self) -> Point:
        """Point used for zone tests: feet for people, centre for everything else."""
        return foot(self.box) if self.label == "person" else center(self.box)

    @property
    def age(self) -> float:
        return self.last_seen - self.first_seen
