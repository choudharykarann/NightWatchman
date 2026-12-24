from __future__ import annotations

from pathlib import Path

from conftest import make_rule

from nightwatchman.evals import compile_cases, load_cases
from nightwatchman.feedback import export_cases, should_have_alerted, summary
from nightwatchman.store import Event, Store


def event(status: str, feedback: str | None, clip: str | None = "clips/a.mp4") -> Event:
    return Event(at="2026-01-01T23:30:05", source="cam", rule_id="r1",
                 order_text="Alert if anyone is here.", kind="presence", status=status,
                 trigger="person for 2s", description="A man at the gate.", clip=clip,
                 feedback=feedback)  # fmt: skip


def test_the_right_answer_follows_from_verdict_and_judgement() -> None:
    assert should_have_alerted(event("confirmed", "right")) is True
    assert should_have_alerted(event("confirmed", "wrong")) is False  # a false alarm
    assert should_have_alerted(event("rejected", "right")) is False
    assert should_have_alerted(event("rejected", "wrong")) is True  # a missed event
    assert should_have_alerted(event("unverified", "wrong")) is False


def test_summary_counts_false_alarms_and_misses() -> None:
    events = [event("confirmed", "right"), event("confirmed", "wrong"),
              event("rejected", "wrong"), event("rejected", "right")]  # fmt: skip
    assert summary(events) == {"alerts_right": 1, "alerts_wrong": 1, "rejections_right": 1,
                               "rejections_wrong": 1}  # fmt: skip


def test_reviewed_events_become_eval_cases_that_need_no_model(tmp_path: Path) -> None:
    media = tmp_path / "media"
    (media / "clips").mkdir(parents=True)
    (media / "clips/a.mp4").write_bytes(b"not really a video")
    store = Store(tmp_path / "events.db")
    store.add(event("confirmed", "wrong"))  # false alarm, has a clip
    store.add(event("rejected", "wrong"))  # missed event, has a clip
    store.add(event("confirmed", "right", clip=None))  # no clip: cannot be replayed
    store.add(event("confirmed", None))  # not reviewed

    zones = {"gate": [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)]}
    out = tmp_path / "feedback"
    written, skipped = export_cases(store, media, out, [make_rule(zone="gate")], zones)
    assert (written, skipped) == (2, 1)
    assert (out / "clips/event-1.mp4").read_bytes() == b"not really a video"

    cases = load_cases(out / "cases.yaml")
    assert [(c.id, c.expect, c.at) for c in cases] == [
        ("event-1", False, "23:30"),
        ("event-2", True, "23:30"),
    ]
    assert cases[0].zones == zones
    # The exact rule that ran is carried along, so replaying needs no compile step.
    rules = compile_cases(cases, out / "cases.lock.json", llm=None)
    assert rules["event-1"].zone == "gate" and rules["event-1"].question == "Is a person there?"
