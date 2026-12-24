"""Multi-object tracker: ByteTrack-style two-pass association with a motion model.

Pass 1 matches confident detections to existing tracks. Pass 2 lets leftover
tracks claim low-confidence detections, which keeps a track alive through
partial occlusion instead of dropping and re-creating it (a re-created track
would reset its dwell timer and could fire the same order twice).

Each track carries a constant-velocity Kalman filter. Detections are matched
against where the track is predicted to be now, not where it was last seen, so
a person who walks behind a pillar comes out the other side with the same id.
``motion_model=False`` gives the plain IoU tracker this replaced; ``nwm bench``
measures the two against each other.
"""

from __future__ import annotations

from .geometry import Box, iou
from .kalman import KalmanBox
from .types import Detection, Track, label_group


class Tracker:
    def __init__(
        self,
        *,
        iou_threshold: float = 0.25,
        high_score: float = 0.5,
        max_age_s: float = 1.5,
        min_hits: int = 3,
        motion_model: bool = True,
    ) -> None:
        self.iou_threshold = iou_threshold
        self.high_score = high_score
        self.max_age_s = max_age_s
        self.min_hits = min_hits
        self.motion_model = motion_model
        self._filters: dict[int, KalmanBox] = {}
        self._expected: dict[int, Box] = {}  # where each track should be this frame
        self._tracks: dict[int, Track] = {}
        self._next_id = 1

    @property
    def active(self) -> bool:
        """True while any track is alive, confirmed or not."""
        return bool(self._tracks)

    def update(self, detections: list[Detection], t: float) -> list[Track]:
        """Advance to time ``t``. Returns confirmed tracks visible in this frame."""
        high = [d for d in detections if d.score >= self.high_score]
        low = [d for d in detections if d.score < self.high_score]

        if self.motion_model:
            self._expected = {tid: f.predict(t) for tid, f in self._filters.items()}
        else:
            self._expected = {tid: tr.box for tid, tr in self._tracks.items()}

        unmatched_tracks = set(self._tracks)
        matched_high = self._associate(high, unmatched_tracks, t)
        self._associate(low, unmatched_tracks, t)

        for i, det in enumerate(high):
            if i not in matched_high:
                track = Track(self._next_id, det.box, det.score, first_seen=t, last_seen=t)
                track.labels[det.label] += 1
                cx, cy = track.center
                track.path.append((t, cx, cy))
                self._tracks[track.id] = track
                self._filters[track.id] = KalmanBox(det.box, t)
                self._next_id += 1

        for tid in [k for k, tr in self._tracks.items() if t - tr.last_seen > self.max_age_s]:
            del self._tracks[tid]
            del self._filters[tid]

        return [
            tr for tr in self._tracks.values() if tr.hits >= self.min_hits and tr.last_seen == t
        ]

    def _associate(
        self, detections: list[Detection], unmatched_tracks: set[int], t: float
    ) -> set[int]:
        """Greedily pair detections with still-unmatched tracks, best IoU first."""
        pairs: list[tuple[float, int, int]] = []
        for tid in unmatched_tracks:
            track = self._tracks[tid]
            for i, det in enumerate(detections):
                if label_group(det.label) != track.group:
                    continue
                overlap = iou(self._expected[tid], det.box)
                if overlap >= self.iou_threshold:
                    pairs.append((overlap, tid, i))
        pairs.sort(reverse=True)

        matches: dict[int, int] = {}  # detection index -> track id
        for _, tid, i in pairs:
            if tid in matches.values() or i in matches:
                continue
            matches[i] = tid
        # A track that lost a detection it also overlapped means two objects are
        # being seen as one box (they are passing each other). That box is a
        # blend of both, so it must not steer either track's motion estimate.
        contested = {i for _, tid, i in pairs if i in matches and tid not in matches.values()}

        for i, tid in matches.items():
            det = detections[i]
            track = self._tracks[tid]
            track.box, track.score, track.last_seen = det.box, det.score, t
            track.hits += 1
            track.labels[det.label] += 1
            cx, cy = track.center
            track.path.append((t, cx, cy))
            kalman = self._filters[tid]
            kalman.predict(t)
            if i not in contested:
                kalman.update(det.box)
            track.velocity = kalman.velocity
            unmatched_tracks.discard(tid)
        return set(matches)
