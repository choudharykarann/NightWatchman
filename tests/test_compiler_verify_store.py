from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from conftest import CONFIRM, REJECT, FakeLLM, make_rule

from nightwatchman.llm import LLMError
from nightwatchman.orders import OrdersError, load_rules, read_orders
from nightwatchman.orders.compiler import draft_schema, draft_to_rule, order_key
from nightwatchman.store import Event, Store
from nightwatchman.verify import VERDICT_SCHEMA, Verifier

DRAFT = {
    "kind": "presence", "objects": ["person"], "zone": "gate", "hours_start": "23:00",
    "hours_end": "05:00", "min_seconds": 20, "min_count": 1,
    "question": "Is a person at the gate?",
}  # fmt: skip
ORDERS = """\
zones:
  gate: [[0.1, 0.5], [0.4, 0.5], [0.4, 0.9], [0.1, 0.9]]
orders:
  - Alert me if anyone is at the gate after 11pm for more than 20 seconds.
"""


def write_orders(tmp_path: Path, text: str = ORDERS) -> Path:
    path = tmp_path / "orders.yaml"
    path.write_text(text)
    return path


# -- compiler ----------------------------------------------------------------


def test_compile_writes_lock_and_second_load_needs_no_model(tmp_path: Path) -> None:
    path = write_orders(tmp_path)
    llm = FakeLLM(DRAFT)
    rules, zones = load_rules(path, llm)
    assert len(llm.calls) == 1
    rule = rules[0]
    assert (rule.kind, rule.objects, rule.zone, rule.min_seconds) == (
        "presence", ["person"], "gate", 20,
    )  # fmt: skip
    assert rule.hours is not None and f"{rule.hours.start:%H:%M}" == "23:00"
    assert "gate" in zones

    lock = json.loads((tmp_path / "orders.lock.json").read_text())
    assert list(lock["rules"].values())[0]["question"] == "Is a person at the gate?"

    again, _ = load_rules(path, None)  # no model at all: must come from the lock
    assert again == rules


def test_uncompiled_order_without_model_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(OrdersError, match="not compiled yet"):
        load_rules(write_orders(tmp_path), None)


def test_editing_an_order_invalidates_only_that_lock_entry(tmp_path: Path) -> None:
    path = write_orders(tmp_path)
    load_rules(path, FakeLLM(DRAFT))
    path.write_text(ORDERS + "  - Smoke or fire anywhere.\n")
    patrol = {**DRAFT, "kind": "patrol", "objects": [], "zone": None, "hours_start": None,
              "hours_end": None, "question": "Is there fire or smoke?"}  # fmt: skip
    llm = FakeLLM(patrol)
    rules, _ = load_rules(path, llm)
    assert len(llm.calls) == 1  # only the new order was compiled
    assert [r.kind for r in rules] == ["presence", "patrol"]


def test_schema_constrains_classes_and_zones() -> None:
    schema = draft_schema({"gate": [], "yard": []})
    assert "person" in schema["properties"]["objects"]["items"]["enum"]
    assert schema["properties"]["zone"]["enum"] == ["gate", "yard", None]


def test_model_failure_is_retried_then_reported(tmp_path: Path) -> None:
    llm = FakeLLM(LLMError("down"))
    with pytest.raises(OrdersError, match="Could not compile"):
        load_rules(write_orders(tmp_path), llm)
    assert len(llm.calls) == 2


def test_unknown_class_is_rejected() -> None:
    with pytest.raises(OrdersError, match="invalid rule"):
        draft_to_rule("x", "abcd1234", {**DRAFT, "zone": None, "objects": ["dragon"]})


def test_presence_with_nothing_detectable_becomes_patrol() -> None:
    rule = draft_to_rule("Door left open", "abcd1234", {**DRAFT, "zone": None, "objects": []})
    assert rule.kind == "patrol"


def test_hand_written_rule_bypasses_the_model(tmp_path: Path) -> None:
    text = """\
orders:
  - text: Any dog in the yard.
    rule: {kind: presence, objects: [dog], question: "Is there a dog?"}
"""
    rules, _ = load_rules(write_orders(tmp_path, text), None)
    assert rules[0].objects == ["dog"]


def test_order_naming_an_undefined_zone_is_an_error(tmp_path: Path) -> None:
    rule = "{kind: presence, objects: [person], zone: roof, question: q}"
    text = f"orders:\n  - text: x\n    rule: {rule}\n"
    with pytest.raises(OrdersError, match="unknown zone"):
        load_rules(write_orders(tmp_path, text), None)


@pytest.mark.parametrize(
    "text",
    [
        "orders: []",
        "zones: {a: [[0, 0], [1, 1]]}\norders: [x]",
        "zones: {a: [[0,0],[2,0],[1,1]]}\norders: [x]",
    ],
)
def test_malformed_orders_files_are_rejected(tmp_path: Path, text: str) -> None:
    with pytest.raises(OrdersError):
        read_orders(write_orders(tmp_path, text))


def test_txt_orders_skip_blank_lines_and_comments(tmp_path: Path) -> None:
    path = tmp_path / "orders.txt"
    path.write_text("# night shift\n\nAlert on fire.\n  Alert on dogs.  \n")
    assert read_orders(path).texts == ["Alert on fire.", "Alert on dogs."]


def test_order_key_changes_with_text_and_zone_names() -> None:
    assert order_key("a", {}) != order_key("b", {})
    assert order_key("a", {}) != order_key("a", {"gate": []})
    assert order_key("a", {"gate": [(0, 0)]}) == order_key("a", {"gate": [(1, 1)]})


# -- verifier ----------------------------------------------------------------

FRAME = np.zeros((480, 640, 3), dtype=np.uint8)


def test_verifier_confirms_and_sends_every_frame() -> None:
    llm = FakeLLM(CONFIRM)
    result = Verifier(llm).verify(make_rule(), "person for 2s", [FRAME, FRAME, FRAME],
                                  [(10, 10, 50, 90)])  # fmt: skip
    assert (result.status, result.description, result.model) == (
        "confirmed", "A person walks in.", "fake",
    )  # fmt: skip
    prompt, n_images = llm.calls[0]
    assert n_images == 3
    assert "Alert if anyone is here." in prompt and "Is a person there?" in prompt
    assert "outlined in yellow" in prompt


def test_verifier_rejects() -> None:
    result = Verifier(FakeLLM(REJECT)).verify(make_rule(), "person for 2s", [FRAME])
    assert result.status == "rejected" and result.reason == "Not a person."


@pytest.mark.parametrize("answer", [LLMError("timeout"), {"verdict": "maybe"}])
def test_broken_model_means_unverified_not_silent(answer: object) -> None:
    result = Verifier(FakeLLM(answer)).verify(make_rule(), "person for 2s", [FRAME])  # type: ignore[arg-type]
    assert result.status == "unverified"
    assert "verifier unavailable" in result.reason


def test_confirmation_is_checked_again_on_a_close_up() -> None:
    llm = FakeLLM(CONFIRM, CONFIRM)
    result = Verifier(llm).verify(make_rule(), "person for 2s", [FRAME, FRAME], [(10, 10, 50, 90)])
    assert (result.status, result.second_look) == ("confirmed", "agreed")
    assert [n for _, n in llm.calls] == [2, 2]  # frames, then scene + close-up
    assert "close-up" in llm.calls[1][0]


def test_second_look_can_overturn_a_confirmation() -> None:
    llm = FakeLLM(CONFIRM, REJECT)
    result = Verifier(llm).verify(make_rule(), "person for 2s", [FRAME], [(10, 10, 50, 90)])
    assert (result.status, result.second_look) == ("rejected", "overturned")
    assert result.reason.startswith("Confirmed at first, rejected on a closer look")


def test_rejections_and_boxless_patrol_checks_get_one_look_only() -> None:
    llm = FakeLLM(REJECT)
    assert Verifier(llm).verify(make_rule(), "s", [FRAME], [(10, 10, 50, 90)]).second_look == "none"
    assert len(llm.calls) == 1
    llm = FakeLLM(CONFIRM)
    assert Verifier(llm).verify(make_rule(), "patrol", [FRAME]).second_look == "none"
    assert len(llm.calls) == 1
    llm = FakeLLM(CONFIRM)
    quick = Verifier(llm, second_look=False)
    assert quick.verify(make_rule(), "s", [FRAME], [(10, 10, 50, 90)]).status == "confirmed"
    assert len(llm.calls) == 1


def test_close_up_covers_the_subjects_and_stays_inside_the_frame() -> None:
    from nightwatchman.verify import close_up

    crop = close_up(FRAME, [(600, 400, 640, 480)])  # subject in the bottom-right corner
    h, w = crop.shape[:2]
    assert 0 < w <= 640 and 0 < h <= 480
    assert w >= 640 // 6 and h >= 480 // 6  # never a postage stamp
    both = close_up(FRAME, [(0, 0, 40, 80), (600, 400, 640, 480)])
    assert both.shape[:2] == (480, 640)  # two far-apart subjects: the whole frame


def test_verdict_schema_puts_description_before_verdict() -> None:
    assert list(VERDICT_SCHEMA["properties"]) == ["description", "reason", "verdict", "confidence"]


# -- store -------------------------------------------------------------------


def make_event(status: str, description: str) -> Event:
    return Event(at="2026-01-01T23:30:00", source="cam", rule_id="r1", order_text="Anyone here.",
                 kind="presence", status=status, trigger="person for 2s",
                 description=description, boxes=[[1.0, 2.0, 3.0, 4.0]])  # fmt: skip


def test_store_roundtrip_filter_and_counts(tmp_path: Path) -> None:
    store = Store(tmp_path / "events.db")
    a = store.add(make_event("confirmed", "A man in a red jacket climbs the fence."))
    b = store.add(make_event("rejected", "A cat walks along the wall."))
    assert (a.id, b.id) == (1, 2)
    assert [e.id for e in store.list()] == [2, 1]  # newest first
    assert [e.id for e in store.list(status="rejected")] == [2]
    assert [e.id for e in store.list(after_id=1)] == [2]
    assert [e.id for e in store.list(status="alert")] == [1]  # confirmed + unverified
    assert store.counts() == {"confirmed": 1, "rejected": 1, "unverified": 0}
    got = store.get(1)
    assert got is not None and got.boxes == [[1.0, 2.0, 3.0, 4.0]]
    store.set_clip(1, "clips/event-1.mp4")
    assert store.get(1).clip == "clips/event-1.mp4"  # type: ignore[union-attr]
    assert store.get(99) is None


def test_search_matches_stems_prefixes_and_survives_odd_input(tmp_path: Path) -> None:
    store = Store(tmp_path / "events.db")
    store.add(make_event("confirmed", "A man in a red jacket climbs the fence."))
    store.add(make_event("rejected", "A cat walks along the wall."))
    assert [e.id for e in store.list(query="red jacket")] == [1]
    assert [e.id for e in store.list(query="climbing")] == [1]  # stemming
    assert [e.id for e in store.list(query="jack")] == [1]  # prefix
    assert [e.id for e in store.list(query="cat", status="rejected")] == [2]
    assert store.list(query="helicopter") == []
    assert len(store.list(query='"); DROP TABLE events; --')) == 0  # quoted, not executed
    assert len(store.list(query="   ")) == 2  # empty query means no filter


# -- ollama backend ------------------------------------------------------------


def _ollama(capabilities: list[str], **kw: object):  # type: ignore[no-untyped-def]
    import httpx

    from nightwatchman.llm import OllamaLLM

    sent: list[dict] = []  # type: ignore[type-arg]

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/show":
            return httpx.Response(200, json={"capabilities": capabilities})
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"message": {"content": '{"ok": true}'}})

    client = httpx.Client(base_url="http://test", transport=httpx.MockTransport(handler))
    return OllamaLLM("m", client=client, **kw), sent  # type: ignore[arg-type]


def test_thinking_models_get_an_empty_think_block_prefilled() -> None:
    llm, sent = _ollama(["completion", "vision", "thinking"])
    assert llm.ask("hi", {"type": "object"}, [b"jpeg"]) == {"ok": True}
    roles = [m["role"] for m in sent[0]["messages"]]
    assert roles == ["user", "assistant"]
    assert sent[0]["messages"][1]["content"].startswith("<think>")
    assert sent[0]["messages"][0]["images"] == ["anBlZw=="]  # base64 of b"jpeg"
    assert sent[0]["format"] == {"type": "object"}


def test_ordinary_models_and_opt_in_thinking_are_left_alone() -> None:
    llm, sent = _ollama(["completion", "vision"])
    llm.ask("hi", {"type": "object"})
    assert [m["role"] for m in sent[0]["messages"]] == ["user"]

    llm, sent = _ollama(["thinking"], allow_thinking=True)
    llm.ask("hi", {"type": "object"})
    assert [m["role"] for m in sent[0]["messages"]] == ["user"]


def test_store_opens_a_database_from_before_the_second_look(tmp_path: Path) -> None:
    import sqlite3

    from nightwatchman.store import SCHEMA

    path = tmp_path / "old.db"
    old = sqlite3.connect(path)
    old.executescript(SCHEMA.replace("    second_look TEXT NOT NULL,", "   "))
    old.close()
    store = Store(path)
    saved = store.add(Event(at="2026-01-01T00:00:00", source="cam", rule_id="r", order_text="o",
                            kind="presence", status="confirmed", trigger="t"))  # fmt: skip
    assert saved.id is not None
    loaded = store.get(saved.id)
    assert loaded is not None and loaded.second_look == "none"


def test_recorded_llm_asks_once_and_replays_with_the_original_time(tmp_path: Path) -> None:
    from nightwatchman.llm import RecordedLLM

    inner = FakeLLM(CONFIRM)
    path = tmp_path / "answers.jsonl"
    llm = RecordedLLM(inner, path)
    first = llm.ask("Is it there?", VERDICT_SCHEMA, [b"jpeg-bytes"])
    first["verdict"] = "tampered with by the caller"
    assert llm.ask("Is it there?", VERDICT_SCHEMA, [b"jpeg-bytes"]) == CONFIRM
    assert (len(inner.calls), llm.hits, llm.misses) == (1, 1, 1)
    # A different image, prompt or schema is a different question.
    llm.ask("Is it there?", VERDICT_SCHEMA, [b"other-bytes"])
    llm.ask("Is it gone?", VERDICT_SCHEMA, [b"jpeg-bytes"])
    assert len(inner.calls) == 3

    # A new process reads the file and needs no model at all.
    later = RecordedLLM(FakeLLM(LLMError("model is not running")), path, offline=True)
    assert later.ask("Is it there?", VERDICT_SCHEMA, [b"jpeg-bytes"]) == CONFIRM
    assert later.replayed_ms == json.loads(path.read_text().splitlines()[0])["ms"]
    with pytest.raises(LLMError, match="no recorded answer"):
        later.ask("Never asked before?", VERDICT_SCHEMA)


def test_recorded_llm_never_records_a_failure(tmp_path: Path) -> None:
    from nightwatchman.llm import RecordedLLM

    llm = RecordedLLM(FakeLLM(LLMError("timeout"), CONFIRM), tmp_path / "a.jsonl")
    with pytest.raises(LLMError):
        llm.ask("q", VERDICT_SCHEMA)
    assert llm.ask("q", VERDICT_SCHEMA) == CONFIRM  # asked again, not replayed as an error


def test_a_replayed_verdict_reports_the_time_the_model_really_took(tmp_path: Path) -> None:
    from nightwatchman.llm import RecordedLLM

    path = tmp_path / "a.jsonl"
    llm = RecordedLLM(FakeLLM(REJECT), path)
    Verifier(llm).verify(make_rule(), "person for 2s", [FRAME], [(10, 10, 50, 90)])
    row = json.loads(path.read_text())
    row["ms"] = 4200  # as if the model had taken 4.2 s when it was recorded
    path.write_text(json.dumps(row) + "\n")
    replayed = Verifier(RecordedLLM(FakeLLM(LLMError("off")), path, offline=True))
    result = replayed.verify(make_rule(), "person for 2s", [FRAME], [(10, 10, 50, 90)])
    assert result.status == "rejected" and 4200 <= result.ms < 4300


def test_one_failed_download_is_retried_and_does_not_stop_the_others(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpx

    from nightwatchman import assets

    calls: list[str] = []

    def flaky(asset: assets.Asset, directory: Path) -> tuple[Path, bool]:
        calls.append(asset.name)
        if asset.name == "b.mp4" and calls.count("b.mp4") < 3:
            raise httpx.ReadTimeout("slow host")
        if asset.name == "c.mp4":
            raise httpx.ConnectError("host is down")
        return directory / asset.name, True

    monkeypatch.setattr(assets, "fetch", flaky)
    waits: list[float] = []
    wanted = [assets.Asset(f"{n}.mp4", f"https://example.com/{n}.mp4", "x", "y") for n in "abcd"]
    done, failed = assets.fetch_all(wanted, tmp_path, wait=waits.append)
    assert [a.name for a, _, _ in done] == ["a.mp4", "b.mp4", "d.mp4"]  # d came after the failure
    assert [(a.name, why) for a, why in failed] == [("c.mp4", "ConnectError: host is down")]
    assert calls.count("b.mp4") == 3 and calls.count("c.mp4") == 3
    assert waits == [2.0, 4.0, 2.0, 4.0]  # backs off, and does not wait after the last try
