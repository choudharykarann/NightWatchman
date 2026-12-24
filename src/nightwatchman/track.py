"""Multi-object tracker: ByteTrack-style two-pass IoU association.

Pass 1 matches confident detections to existing tracks. Pass 2 lets leftover
tracks claim low-confidence detections, which keeps a track alive through
partial occlusion instead of dropping and re-creating it (a re-created track
would reset its dwell timer and could fire the same order twice).

There is no Kalman filter: at the 5-10 fps this runs at, on mostly slow
CCTV subjects, plain IoU overlap between consecutive frames is enough.
See DESIGN.md for when that stops being true.
"""

from __future__ import annotations

from .geometry import iou
from .types import Detection, Track, label_group


class IouTracker:
    def __init__(
        self,
        *,
        iou_threshold: float = 0.25,
        high_score: float = 0.5,
        max_age_s: float = 1.5,
        min_hits: int = 3,
    ) -> None:
        self.iou_threshold = iou_threshold
        self.high_score = high_score
        self.max_age_s = max_age_s
        self.min_hits = min_hits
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
                self._next_id += 1

        for tid in [k for k, tr in self._tracks.items() if t - tr.last_seen > self.max_age_s]:
            del self._tracks[tid]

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
                overlap = iou(track.box, det.box)
                if overlap >= self.iou_threshold:
                    pairs.append((overlap, tid, i))
        pairs.sort(reverse=True)

        matched: set[int] = set()
        for _, tid, i in pairs:
            if tid not in unmatched_tracks or i in matched:
                continue
            det = detections[i]
            track = self._tracks[tid]
            track.box, track.score, track.last_seen = det.box, det.score, t
            track.hits += 1
            track.labels[det.label] += 1
            cx, cy = track.center
            track.path.append((t, cx, cy))
            unmatched_tracks.discard(tid)
            matched.add(i)
        return matched
