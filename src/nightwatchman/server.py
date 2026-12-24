"""Dashboard server: a small JSON API, a live MJPEG view, and static files."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import __version__
from .orders.schema import Rule, Zones
from .pipeline import Watcher
from .store import Store

WEB_DIR = Path(__file__).parent / "web"


class Feedback(BaseModel):
    verdict: Literal["right", "wrong"] | None


def create_app(
    *,
    store: Store,
    media_dir: Path,
    rules: list[Rule],
    zones: Zones,
    model: str,
    watcher: Callable[[], Watcher | None] = lambda: None,
) -> FastAPI:
    app = FastAPI(title="Nightwatchman", version=__version__, docs_url="/api/docs")
    media_dir.mkdir(parents=True, exist_ok=True)

    @app.get("/api/status")
    def status() -> dict[str, Any]:
        live = watcher()
        return {
            "version": __version__,
            "model": model,
            "live": live is not None,
            "source": live.source if live else None,
            "stats": live.stats.summary() if live else None,
            "counts": store.counts(),
            "zones": zones,
            "rules": [r.model_dump(mode="json") for r in rules],
        }

    @app.get("/api/events")
    def events(
        status: str | None = Query(None, pattern="^(alert|confirmed|rejected|unverified)$"),
        q: str | None = Query(None, max_length=200),
        after: int = Query(0, ge=0),
        limit: int = Query(100, ge=1, le=500),
    ) -> list[dict[str, Any]]:
        found = store.list(status=status, query=q, after_id=after, limit=limit)
        return [e.to_dict() for e in found]

    @app.get("/api/events/{event_id}")
    def event(event_id: int) -> dict[str, Any]:
        found = store.get(event_id)
        if found is None:
            raise HTTPException(404, "no such event")
        return found.to_dict()

    @app.post("/api/events/{event_id}/feedback")
    def feedback(event_id: int, body: Feedback) -> dict[str, Any]:
        """The owner says whether a verdict was right. Reviewed events become eval cases."""
        if not store.set_feedback(event_id, body.verdict):
            raise HTTPException(404, "no such event")
        return {"id": event_id, "feedback": body.verdict}

    @app.get("/live.mjpg")
    async def live_view() -> StreamingResponse:
        if watcher() is None:
            raise HTTPException(404, "no live camera attached")

        async def frames() -> AsyncIterator[bytes]:
            last: bytes | None = None
            while True:
                current = watcher()
                jpeg = current.latest_jpeg if current else None
                if jpeg is not None and jpeg is not last:
                    last = jpeg
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                await asyncio.sleep(0.08)

        return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html")

    app.mount("/media", StaticFiles(directory=media_dir), name="media")
    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")
    return app
