"""The watch loop: motion gate -> detector -> tracker -> rules -> verifier -> alert.

Each stage is cheaper than the next and filters what the next one sees:

    every frame      motion gate        (<1 ms)
    moving frames    detector+tracker   (~40 ms on a laptop CPU)
    rule triggers    vision model       (seconds)

So the expensive model looks at a handful of moments, not at video.
"""

from __future__ import annotations

import datetime as dt
import logging
import queue
import re
import threading
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import cv2

from .alerts import Notifier
from .annotate import live_view, thumbnail
from .clips import FrameBuffer, write_clip
from .geometry import Box
from .motion import MotionGate
from .orders.schema import Rule, Zones
from .rules import RuleEngine, Trigger
from .senses import View, make_senses
from .sources import Timed
from .store import Event, Store
from .tamper import Tamper, TamperMonitor
from .track import Tracker
from .types import Detection, Frame, Track
from .verify import Verification, Verifier

log = logging.getLogger("nightwatchman")

TAMPER_ORDER = "Built in: tell me if the camera is covered, blurred or moved."


class Detector(Protocol):
    def __call__(self, image: Frame) -> list[Detection]: ...


@dataclass
class Stats:
    frames: int = 0
    detector_runs: int = 0
    signals: int = 0  # frames on which a sense reported its event
    triggers: int = 0
    model_calls: int = 0
    confirmed: int = 0
    rejected: int = 0
    unverified: int = 0
    patrol_clear: int = 0  # patrol checks where the model saw nothing wrong
    tamper: int = 0  # times the camera was covered, blurred or moved
    verify_ms: list[int] = field(default_factory=list)

    def summary(self) -> dict[str, float | int]:
        ms = sorted(self.verify_ms)
        return {
            "frames": self.frames,
            "detector_runs": self.detector_runs,
            "signals": self.signals,
            "triggers": self.triggers,
            "model_calls": self.model_calls,
            "confirmed": self.confirmed,
            "rejected": self.rejected,
            "unverified": self.unverified,
            "patrol_clear": self.patrol_clear,
            "tamper": self.tamper,
            "verify_ms_median": ms[len(ms) // 2] if ms else 0,
        }


@dataclass
class _Job:
    trigger: Trigger
    frames: list[Frame]
    when: dt.datetime
    clip: _PendingClip


@dataclass
class _PendingClip:
    frames: list[tuple[float, bytes]]
    until: float
    event_id: int | None = None
    resolved: bool = False  # verification finished; event_id None means "discard"


class Watcher:
    """Runs the cascade over a stream of frames.

    ``sync=True`` verifies inline, which makes a run over a recorded clip fully
    deterministic (used by ``nwm replay``, the tests and the eval). With
    ``sync=False`` verification happens on a worker thread so a slow model never
    stalls the camera loop.
    """

    DETECT_HEARTBEAT_S = 2.0  # run the detector at least this often, even with no motion
    QUEUE_LIMIT = 8

    def __init__(
        self,
        *,
        source: str,
        rules: list[Rule],
        zones: Zones,
        detector: Detector | None,
        verifier: Verifier | None,
        store: Store | None = None,
        notifiers: Sequence[Notifier] = (),
        media_dir: Path | None = None,
        start_time: dt.datetime | None = None,
        sync: bool = True,
        clip_post_s: float = 3.0,
        want_live_view: bool = False,
        on_event: Callable[[Event], None] | None = None,
        tamper: bool = True,
        on_frame: Callable[[Frame, list[Track], float], None] | None = None,
        memory_dir: Path | None = None,
    ) -> None:
        self.source = source
        self.zones = zones
        self.detector = detector
        self.verifier = verifier
        self.store = store
        self.notifiers = list(notifiers)
        self.media_dir = media_dir
        self.start_time = start_time
        self.sync = sync
        self.clip_post_s = clip_post_s
        self.want_live_view = want_live_view
        self.on_event = on_event
        self.on_frame = on_frame

        self.engine = RuleEngine(rules, zones)
        self.tracker = Tracker()
        # Only the senses some order refers to are created; the rest cost nothing.
        self.senses = make_senses([rule.sense for rule in rules])
        # A sense that learns (what is normal on this camera) picks up where it
        # left off. Replays pass no memory_dir, so they stay deterministic.
        self.memory_dir = memory_dir
        for sense in self.senses:
            if memory_dir is not None:
                sense.load(self._memory_file(sense.name))
        self.gate = MotionGate()
        self.tamper = TamperMonitor() if tamper else None
        self.buffer = FrameBuffer()
        self.stats = Stats()
        self.events: list[Event] = []
        self.latest_jpeg: bytes | None = None

        self._lock = threading.Lock()
        self._last_detect = -1e9
        self._counter = 0
        self._clips: list[_PendingClip] = []
        self._jobs: queue.Queue[_Job | None] = queue.Queue()
        self._worker: threading.Thread | None = None
        if not sync:
            self._worker = threading.Thread(target=self._drain, name="nwm-verify", daemon=True)
            self._worker.start()

    # -- public --------------------------------------------------------------

    def run(self, frames: Iterable[Timed]) -> Stats:
        last_t = 0.0
        try:
            for item in frames:
                self.process(item)
                last_t = item.t
        finally:
            self.close(last_t)
        return self.stats

    def process(self, item: Timed) -> None:
        frame, t = item.frame, item.t
        h, w = frame.shape[:2]
        self.stats.frames += 1

        motion = self.gate.update(frame)
        detections: list[Detection] = []
        heartbeat = t - self._last_detect >= self.DETECT_HEARTBEAT_S
        if self.detector is not None and (motion or self.tracker.active or heartbeat):
            detections = self.detector(frame)
            self.stats.detector_runs += 1
            self._last_detect = t
        tracks = self.tracker.update(detections, t)

        jpeg = self.buffer.push(frame, t)
        if jpeg is not None:
            for clip in self._clips:
                clip.frames.append((t, jpeg))

        when = self._when(t)
        if self.tamper is not None:
            alarm = self.tamper.update(frame, t)
            if alarm is not None:
                self._tamper_alert(alarm, frame, when)
        with self._lock:
            view = View(frame, tracks, t, when)
            signals = [s for sense in self.senses for s in sense.update(view)]
            self.stats.signals += len(signals)
            triggers = self.engine.step(tracks, t, when, (w, h), motion, signals)
        for trigger in triggers:
            self.stats.triggers += 1
            self._dispatch(trigger, frame, when)

        if self.want_live_view:
            ok, buf = cv2.imencode(".jpg", _fit(live_view(frame, tracks, self.zones), 960))
            if ok:
                self.latest_jpeg = buf.tobytes()
        if self.on_frame is not None:
            self.on_frame(frame, tracks, t)
        self._write_finished_clips(t)

    def close(self, t: float) -> None:
        """Finish outstanding verifications and write every remaining clip."""
        if self._worker is not None:
            self._jobs.put(None)
            self._worker.join(timeout=600)
            self._worker = None
        self._write_finished_clips(t, final=True)
        if self.memory_dir is not None:
            for sense in self.senses:
                sense.save(self._memory_file(sense.name))

    def _memory_file(self, sense: str) -> Path:
        assert self.memory_dir is not None
        camera = re.sub(r"[^A-Za-z0-9]+", "-", self.source).strip("-") or "camera"
        return self.memory_dir / f"{camera}.{sense}.json"

    # -- internals -----------------------------------------------------------

    def _when(self, t: float) -> dt.datetime:
        if self.start_time is not None:
            return self.start_time + dt.timedelta(seconds=t)
        return dt.datetime.now()

    def _tamper_alert(self, alarm: Tamper, frame: Frame, when: dt.datetime) -> None:
        """Alert that the camera is blind. No vision model: it has nothing to look at."""
        event = Event(
            at=when.isoformat(timespec="seconds"),
            source=self.source,
            rule_id="tamper",
            order_text=TAMPER_ORDER,
            kind="tamper",
            status="confirmed",
            trigger=alarm.detail,
            description=alarm.message,
            reason="Built-in camera health check, measured from the image itself.",
            confidence=1.0,
        )
        # The seconds before the view was lost are the ones worth keeping.
        clip = _PendingClip(self.buffer.snapshot(), until=alarm.t + self.clip_post_s)
        self._clips.append(clip)
        self.stats.tamper += 1
        self._publish(event, frame, (), clip)

    def _dispatch(self, trigger: Trigger, frame: Frame, when: dt.datetime) -> None:
        if trigger.rule.kind == "patrol":
            frames = [frame]
        else:
            frames = [*self.buffer.frames_before(trigger.t, (3.0, 1.5)), frame]
        clip = _PendingClip(self.buffer.snapshot(), until=trigger.t + self.clip_post_s)
        self._clips.append(clip)
        job = _Job(trigger, frames, when, clip)
        if self.sync:
            self._finish(job, self._verify(job))
        elif self._jobs.qsize() >= self.QUEUE_LIMIT:
            # Model cannot keep up. Fail open: alert without verification.
            note = "verifier backlog: alerted without checking"
            self._finish(job, Verification("unverified", "", note, 0.0, 0, ""))
        else:
            self._jobs.put(job)

    def _drain(self) -> None:
        while True:
            job = self._jobs.get()
            if job is None:
                return
            try:
                self._finish(job, self._verify(job))
            except Exception:  # keep the worker alive whatever one job does
                log.exception("verification job failed")
                job.clip.resolved = True

    def _verify(self, job: _Job) -> Verification:
        if self.verifier is None:
            return Verification("unverified", "", "no verifier configured", 0.0, 0, "")
        trigger = job.trigger
        result = self.verifier.verify(trigger.rule, trigger.summary, job.frames, trigger.boxes)
        self.stats.model_calls += 1 if result.second_look == "none" else 2
        self.stats.verify_ms.append(result.ms)
        return result

    def _finish(self, job: _Job, result: Verification) -> None:
        trigger, rule = job.trigger, job.trigger.rule
        if rule.kind == "patrol" and result.status == "rejected":
            # A patrol check that finds nothing is the normal case, not an event.
            self.stats.patrol_clear += 1
            job.clip.resolved = True
            return

        event = Event(
            at=job.when.isoformat(timespec="seconds"),
            source=self.source,
            rule_id=rule.id,
            order_text=rule.text,
            kind=rule.kind,
            status=result.status,
            trigger=trigger.summary,
            description=result.description,
            reason=result.reason,
            confidence=result.confidence,
            verify_ms=result.ms,
            model=result.model,
            second_look=result.second_look,
            boxes=[list(b) for b in trigger.boxes],
        )
        with self._lock:
            if result.status == "confirmed":
                self.stats.confirmed += 1
            elif result.status == "rejected":
                self.stats.rejected += 1
            else:
                self.stats.unverified += 1
            if result.status != "rejected":
                self.engine.confirm(rule.id, trigger.t, trigger.track_ids)
        self._publish(event, job.frames[-1], trigger.boxes, job.clip)

    def _publish(
        self, event: Event, frame: Frame, boxes: Sequence[Box], clip: _PendingClip
    ) -> None:
        """Save an event with its thumbnail, attach its clip, and tell the owner."""
        thumb_path: Path | None = None
        if self.media_dir is not None:
            with self._lock:
                self._counter += 1
                name = f"{event.at.replace('-', '').replace(':', '').replace('T', '-')}"
                name = f"{name}-{self._counter:04d}.jpg"
            thumb_path = self.media_dir / "thumbs" / name
            thumb_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(thumb_path), thumbnail(frame, boxes, self.zones))
            event.thumb = f"thumbs/{name}"
        if self.store is not None:
            self.store.add(event)
        with self._lock:
            self.events.append(event)

        clip.event_id = event.id if event.id is not None else -1
        clip.resolved = True

        if event.status != "rejected":
            for notifier in self.notifiers:
                try:
                    notifier.notify(event, thumb_path)
                except Exception:
                    log.exception("notifier %s failed", type(notifier).__name__)
        if self.on_event is not None:
            self.on_event(event)

    def _write_finished_clips(self, t: float, final: bool = False) -> None:
        remaining: list[_PendingClip] = []
        for clip in self._clips:
            if not clip.resolved or (t < clip.until and not final):
                remaining.append(clip)
                continue
            if clip.event_id is None or clip.event_id < 1 or self.media_dir is None:
                continue  # discarded patrol check, unsaved event, or nowhere to write
            name = f"clips/event-{clip.event_id}.mp4"
            target = self.media_dir / name
            if self.sync:
                self._save_clip(clip.frames, target, clip.event_id, name)
            else:
                threading.Thread(
                    target=self._save_clip,
                    args=(clip.frames, target, clip.event_id, name),
                    daemon=True,
                ).start()
        self._clips = remaining

    def _save_clip(
        self, frames: list[tuple[float, bytes]], target: Path, event_id: int, name: str
    ) -> None:
        if write_clip(frames, target) and self.store is not None:
            self.store.set_clip(event_id, name)


def _fit(frame: Frame, width: int) -> Frame:
    h, w = frame.shape[:2]
    if w <= width:
        return frame
    return cv2.resize(frame, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)
