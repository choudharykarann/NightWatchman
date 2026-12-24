from __future__ import annotations

from pathlib import Path

import pytest
from conftest import make_rule
from fastapi.testclient import TestClient

from nightwatchman.server import create_app
from nightwatchman.store import Event, Store


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    store = Store(tmp_path / "events.db")
    for status, said in [
        ("confirmed", "A man in a red jacket climbs the fence."),
        ("rejected", "A cat walks along the wall."),
        ("unverified", ""),
    ]:
        store.add(
            Event(
                at="2026-01-01T23:30:00",
                source="cam",
                rule_id="r1",
                order_text="Anyone at the fence.",
                kind="presence",
                status=status,
                trigger="person for 2s",
                description=said,
            )
        )
    app = create_app(
        store=store, media_dir=tmp_path, rules=[make_rule()], zones={}, model="fake-model"
    )
    return TestClient(app)


def test_status_reports_counts_rules_and_no_camera(client: TestClient) -> None:
    body = client.get("/api/status").json()
    assert body["live"] is False and body["stats"] is None
    assert body["counts"] == {"confirmed": 1, "rejected": 1, "unverified": 1}
    assert body["rules"][0]["question"] == "Is a person there?"
    assert body["model"] == "fake-model"


def test_events_filter_and_search(client: TestClient) -> None:
    assert [e["id"] for e in client.get("/api/events").json()] == [3, 2, 1]
    alerts = client.get("/api/events", params={"status": "alert"}).json()
    assert [e["status"] for e in alerts] == ["unverified", "confirmed"]
    rejected = client.get("/api/events", params={"status": "rejected"}).json()
    assert [e["description"] for e in rejected] == ["A cat walks along the wall."]
    found = client.get("/api/events", params={"q": "red jacket"}).json()
    assert [e["id"] for e in found] == [1]
    assert client.get("/api/events", params={"after": 2}).json()[0]["id"] == 3


def test_bad_input_is_rejected_not_executed(client: TestClient) -> None:
    assert client.get("/api/events", params={"status": "'; DROP TABLE events"}).status_code == 422
    assert client.get("/api/events", params={"limit": 100000}).status_code == 422
    assert client.get("/api/events/999").status_code == 404
    assert client.get("/api/events/1").json()["status"] == "confirmed"


def test_live_view_is_404_without_a_camera_and_dashboard_is_served(client: TestClient) -> None:
    assert client.get("/live.mjpg").status_code == 404
    page = client.get("/")
    assert page.status_code == 200 and "Nightwatchman" in page.text
    assert client.get("/static/app.js").status_code == 200


def test_media_cannot_escape_its_directory(client: TestClient) -> None:
    assert client.get("/media/../../etc/passwd").status_code == 404
    assert client.get("/media/%2e%2e/%2e%2e/etc/passwd").status_code == 404


def test_feedback_is_saved_cleared_and_validated(client: TestClient) -> None:
    assert client.post("/api/events/1/feedback", json={"verdict": "wrong"}).json() == {
        "id": 1,
        "feedback": "wrong",
    }
    assert client.get("/api/events/1").json()["feedback"] == "wrong"
    assert client.post("/api/events/1/feedback", json={"verdict": None}).status_code == 200
    assert client.get("/api/events/1").json()["feedback"] is None
    assert client.post("/api/events/1/feedback", json={"verdict": "maybe"}).status_code == 422
    assert client.post("/api/events/999/feedback", json={"verdict": "right"}).status_code == 404
    # A form post from another site (no JSON body) must not be able to change anything.
    assert client.post("/api/events/1/feedback", data={"verdict": "wrong"}).status_code == 422
