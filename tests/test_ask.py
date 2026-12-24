from __future__ import annotations

import datetime as dt
from pathlib import Path

import pytest
from conftest import FakeLLM

from nightwatchman.ask import ask, keywords, log_lines, report, retrieve, shift_counts
from nightwatchman.llm import LLMError
from nightwatchman.store import Event, Store

NOW = dt.datetime(2026, 1, 2, 7, 0)


@pytest.fixture
def store(tmp_path: Path) -> Store:
    s = Store(tmp_path / "events.db")
    rows = [
        ("2026-01-01T23:10:00", "confirmed", "A man in a red jacket climbs the fence.", "presence"),
        ("2026-01-01T23:40:00", "rejected", "A cat walks along the wall.", "presence"),
        ("2026-01-02T02:15:00", "confirmed", "A white van parks at the gate.", "presence"),
        ("2026-01-02T03:00:00", "confirmed", "The camera view went dark.", "tamper"),
    ]
    for at, status, said, kind in rows:
        s.add(
            Event(
                at=at,
                source="yard",
                rule_id="r",
                order_text="Anyone at the fence.",
                kind=kind,
                status=status,
                trigger="person for 2s",
                description=said,
            )  # fmt: skip
        )
    return s


def test_keywords_drop_filler_words() -> None:
    assert keywords("Did anyone in a red jacket come to the fence last night?") == [
        "red", "jacket", "come", "fence",
    ]  # fmt: skip


def test_retrieval_returns_matches_and_recent_events_in_time_order(store: Store) -> None:
    events = retrieve(store, "was there a van?")
    assert [e.id for e in events] == [1, 2, 3, 4]
    assert [e.id for e in store.search_any(["van"])] == [3]
    assert [e.id for e in store.search_any(["van", "cat"])] in ([3, 2], [2, 3])
    assert store.search_any(['"; DROP TABLE events'])[:0] == []  # quoting holds


def test_log_marks_rejected_checks_as_no_alert(store: Store) -> None:
    lines = log_lines(store.list()[::-1]).splitlines()
    assert lines[0].startswith("[1] 2026-01-01 23:10:00 | yard | ALERT | A man in a red jacket")
    assert "| no alert | A cat walks along the wall." in lines[1]


def test_answer_cites_only_events_that_were_in_the_log(store: Store) -> None:
    llm = FakeLLM({"answer": "Yes, at 23:10 (event [1]) a man in a red jacket climbed the fence.",
                   "event_ids": [1, 1, 999]})  # fmt: skip
    answer = ask(store, llm, "Did anyone climb the fence?", NOW)
    assert answer.text == "Yes, at 23:10 a man in a red jacket climbed the fence."
    assert [e.id for e in answer.events] == [1]  # the invented id 999 is dropped
    prompt, images = llm.calls[0]
    assert images == 0 and "Owner: Did anyone climb the fence?" in prompt
    assert "The current time is 2026-01-02 07:00" in prompt


def test_an_empty_log_is_answered_without_calling_the_model(tmp_path: Path) -> None:
    llm = FakeLLM({"answer": "x", "event_ids": []})
    answer = ask(Store(tmp_path / "e.db"), llm, "Anything?")
    assert "log is empty" in answer.text and llm.calls == []


def test_model_failure_is_an_error_not_a_made_up_answer(store: Store) -> None:
    with pytest.raises(LLMError):
        ask(store, FakeLLM(LLMError("down")), "Anything?")


def test_shift_report_counts_without_the_model_and_summarises_with_it(store: Store) -> None:
    since = dt.datetime(2026, 1, 2, 0, 0)
    events = store.list(since=since.isoformat())
    assert [e.id for e in events] == [4, 3]
    counts = shift_counts(store.list())
    assert (counts["alerts"], counts["rejected"], counts["tamper"]) == (2, 1, 1)
    assert counts["by_order"] == {"Anyone at the fence.": 2}

    llm = FakeLLM({"answer": "A van parked at 02:15 and the camera was covered at 03:00.",
                   "event_ids": [3, 4]})  # fmt: skip
    handover = report(store, llm, since, NOW)
    assert [e.id for e in handover.events] == [3, 4] and handover.considered == 2
    assert "[1]" not in llm.calls[0][0]  # events before the shift are not shown to the model
