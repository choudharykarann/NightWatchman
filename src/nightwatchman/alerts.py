"""Alert channels. A failing channel must never stop the watch loop."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Protocol

import httpx
from rich.console import Console

from .store import Event

log = logging.getLogger("nightwatchman.alerts")


class Notifier(Protocol):
    def notify(self, event: Event, thumb: Path | None) -> None: ...


def headline(event: Event) -> str:
    text = event.description or event.trigger
    if event.status == "unverified":
        return f"UNVERIFIED (model unavailable): {event.trigger}"
    return text


class ConsoleNotifier:
    def __init__(self, console: Console | None = None) -> None:
        self.console = console or Console()

    def notify(self, event: Event, thumb: Path | None) -> None:
        colour = "red" if event.status == "confirmed" else "yellow"
        self.console.print(
            f"[bold {colour}]ALERT[/] {event.at[11:19]}  {headline(event)}\n"
            f"      [dim]order: {event.order_text}[/]"
        )


class WebhookNotifier:
    """POSTs the event as JSON. Works with Home Assistant, n8n, Slack-style relays."""

    def __init__(self, url: str) -> None:
        self.url = url

    def notify(self, event: Event, thumb: Path | None) -> None:
        try:
            httpx.post(self.url, json=event.to_dict(), timeout=10.0).raise_for_status()
        except httpx.HTTPError as exc:
            log.warning("webhook alert failed: %s", exc)


class TelegramNotifier:
    def __init__(self, token: str, chat_id: str) -> None:
        self._base = f"https://api.telegram.org/bot{token}"
        self.chat_id = chat_id

    def notify(self, event: Event, thumb: Path | None) -> None:
        caption = f"{headline(event)}\n\nOrder: {event.order_text}\n{event.at[:19]}"
        try:
            if thumb is not None and thumb.exists():
                with thumb.open("rb") as fh:
                    response = httpx.post(
                        f"{self._base}/sendPhoto",
                        data={"chat_id": self.chat_id, "caption": caption[:1024]},
                        files={"photo": ("alert.jpg", fh, "image/jpeg")},
                        timeout=20.0,
                    )
            else:
                response = httpx.post(
                    f"{self._base}/sendMessage",
                    data={"chat_id": self.chat_id, "text": caption[:4096]},
                    timeout=20.0,
                )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            # Never log the URL: it contains the bot token.
            log.warning("telegram alert failed: %s", type(exc).__name__)
