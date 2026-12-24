"""Eval harness: does the verifier actually cut false alarms, and at what cost?

Each case is (clip, order, expected). ``expected`` says whether a human
watching the clip would want an alert for that order. Every case is run
through the full cascade once and scored two ways:

    baseline   alert whenever the detector + rules trigger (no vision model)
    verified   alert only when the vision model confirms

The gap between the two is the value the verifier adds; any recall it loses
is the price. Patrol cases (fire, smoke) have no baseline because a class
detector cannot trigger on them at all; they are scored separately.
"""

from __future__ import annotations

import datetime as dt
import json
import time
import zlib
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .llm import LLM
from .orders.compiler import compile_order, order_key
from .orders.schema import Rule, Zones
from .pipeline import Detector, Watcher
from .sources import open_source
from .types import Detection, Frame
from .verify import Verifier


@dataclass
class Case:
    id: str
    clip: str
    order: str
    expect: bool
    note: str = ""
    zones: Zones = field(default_factory=dict)
    at: str = "12:00"
    rule: dict[str, Any] | None = None  # the exact compiled rule, when it is known


@dataclass
class Outcome:
    id: str
    clip: str
    order: str
    kind: str
    expect: bool
    triggered: bool
    alerted: bool
    alerted_first_look: bool  # what a single look would have done
    triggers: int
    model_calls: int
    verify_ms_median: int
    frames: int
    detector_runs: int
    said: list[str]  # what the model wrote, confirmed and rejected


class CachingDetector:
    """Memoises detections by frame content, so one clip run under many orders
    pays for the detector once."""

    def __init__(self, inner: Detector) -> None:
        self.inner = inner
        self._cache: dict[tuple[tuple[int, ...], int], list[Detection]] = {}

    def __call__(self, image: Frame) -> list[Detection]:
        key = (image.shape, zlib.adler32(image.data))
        if key not in self._cache:
            self._cache[key] = self.inner(image)
        return self._cache[key]


def load_cases(path: str | Path) -> list[Case]:
    data = yaml.safe_load(Path(path).read_text())
    cases = []
    for raw in data["cases"]:
        zones = {k: [(float(x), float(y)) for x, y in v] for k, v in raw.get("zones", {}).items()}
        cases.append(
            Case(
                id=raw["id"],
                clip=raw["clip"],
                order=raw["order"],
                expect=bool(raw["expect"]),
                note=raw.get("note", ""),
                zones=zones,
                at=str(raw.get("at", "12:00")),
                rule=raw.get("rule"),
            )  # fmt: skip
        )
    return cases


def compile_cases(cases: list[Case], lock_path: Path, llm: LLM | None) -> dict[str, Rule]:
    """Compile each case's order once and remember it in a lock file."""
    locked: dict[str, Any] = json.loads(lock_path.read_text()) if lock_path.exists() else {}
    rules: dict[str, Rule] = {}
    for case in cases:
        key = order_key(case.order, case.zones)
        if case.rule is not None:
            rules[case.id] = Rule.model_validate(case.rule)
        elif key in locked:
            rules[case.id] = Rule.model_validate(locked[key])
        elif llm is None:
            raise ValueError(f"case {case.id}: order not compiled and no model available")
        else:
            rules[case.id] = compile_order(case.order, case.zones, llm)
            locked[key] = rules[case.id].model_dump(mode="json")
            lock_path.write_text(json.dumps(locked, indent=2) + "\n")
    return rules


def run_case(
    case: Case, rule: Rule, detector: Detector, verifier: Verifier, root: Path, fps: float = 8.0
) -> Outcome:
    hour, minute = (int(part) for part in case.at.split(":"))
    start = dt.datetime(2026, 1, 1, hour, minute)
    watcher = Watcher(
        source=case.clip, rules=[rule], zones=case.zones, detector=detector,
        verifier=verifier, start_time=start, sync=True, tamper=False,
    )  # fmt: skip
    stats = watcher.run(open_source(str(root / case.clip), fps=fps))
    alerted = any(e.status != "rejected" for e in watcher.events)
    first_look = any(
        e.status != "rejected" or e.second_look == "overturned" for e in watcher.events
    )
    said = [f"[{e.status}] {e.description}" for e in watcher.events]
    return Outcome(
        id=case.id, clip=case.clip, order=case.order, kind=rule.kind, expect=case.expect,
        triggered=stats.triggers > 0, alerted=alerted, alerted_first_look=first_look,
        triggers=stats.triggers,
        model_calls=stats.model_calls, verify_ms_median=int(stats.summary()["verify_ms_median"]),
        frames=stats.frames, detector_runs=stats.detector_runs, said=said[:6],
    )  # fmt: skip


def score(pairs: list[tuple[bool, bool]]) -> dict[str, float | int]:
    """Confusion counts and rates for (expected, predicted) pairs."""
    tp = sum(1 for e, p in pairs if e and p)
    fp = sum(1 for e, p in pairs if not e and p)
    fn = sum(1 for e, p in pairs if e and not p)
    tn = sum(1 for e, p in pairs if not e and not p)
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": round(tp / (tp + fp), 3) if tp + fp else 0.0,
        "recall": round(tp / (tp + fn), 3) if tp + fn else 0.0,
    }  # fmt: skip


def summarise(outcomes: list[Outcome], model: str, seconds: float) -> dict[str, Any]:
    detectable = [o for o in outcomes if o.kind != "patrol"]
    patrol = [o for o in outcomes if o.kind == "patrol"]
    latencies = sorted(o.verify_ms_median for o in outcomes if o.model_calls)
    frames = sum(o.frames for o in outcomes)
    return {
        "model": model,
        "cases": len(outcomes),
        "wall_seconds": round(seconds, 1),
        "baseline": score([(o.expect, o.triggered) for o in detectable]),
        "first_look": score([(o.expect, o.alerted_first_look) for o in detectable]),
        "verified": score([(o.expect, o.alerted) for o in detectable]),
        "patrol": score([(o.expect, o.alerted) for o in patrol]),
        "frames": frames,
        "model_calls": sum(o.model_calls for o in outcomes),
        "verify_ms_median": latencies[len(latencies) // 2] if latencies else 0,
        "outcomes": [asdict(o) for o in outcomes],
    }


def run_eval(
    manifest: Path,
    detector: Detector,
    llm: LLM,
    *,
    root: Path | None = None,
    on_case: Callable[[Outcome], None] | None = None,
) -> dict[str, Any]:
    root = root or Path.cwd()
    cases = load_cases(manifest)
    rules = compile_cases(cases, manifest.with_suffix(".lock.json"), llm)
    cached = CachingDetector(detector)
    verifier = Verifier(llm)
    started = time.perf_counter()
    outcomes: list[Outcome] = []
    for case in cases:
        outcomes.append(run_case(case, rules[case.id], cached, verifier, root))
        if on_case is not None:
            on_case(outcomes[-1])
    return summarise(outcomes, llm.model, time.perf_counter() - started)


def to_markdown(result: dict[str, Any]) -> str:
    def row(name: str, s: dict[str, Any]) -> str:
        return (
            f"| {name} | {s['tp']} | {s['fp']} | {s['fn']} | {s['tn']} "
            f"| {s['precision']:.2f} | {s['recall']:.2f} |"
        )

    has_patrol = any(o["kind"] == "patrol" for o in result["outcomes"])
    lines = [
        f"Model: `{result['model']}`. Cases: {result['cases']}. "
        f"Vision-model calls: {result['model_calls']} over {result['frames']} frames. "
        f"Median verification time: {result['verify_ms_median'] / 1000:.1f} s."
        + (
            f" {result['answers_replayed']} of the model's answers were replayed from a "
            f"recording and {result['answers_asked']} were asked fresh."
            if result.get("answers_replayed")
            else ""
        ),
        "",
        "| Stage | Correct alerts | False alarms | Missed | Correctly quiet | Precision | Recall |",
        "|---|---|---|---|---|---|---|",
        row("Detector + rules only", result["baseline"]),
        row("Verifier, single look", result["first_look"]),
        row("Verifier, with second look", result["verified"]),
        *([row("Patrol orders (fire/smoke)", result["patrol"])] if has_patrol else []),
        "",
        "| Case | Order | Expected | Detector | First look | Final | Result |",
        "|---|---|---|---|---|---|---|",
    ]
    for o in result["outcomes"]:
        ok = "ok" if o["alerted"] == o["expect"] else "**WRONG**"
        yes = {True: "alert", False: "quiet"}
        detector = "n/a" if o["kind"] == "patrol" else yes[o["triggered"]]
        lines.append(
            f"| `{o['id']}` | {o['order']} | {yes[o['expect']]} | {detector} "
            f"| {yes[o['alerted_first_look']]} | {yes[o['alerted']]} | {ok} |"
        )
    return "\n".join(lines) + "\n"
