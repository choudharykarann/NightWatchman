"""``nwm``: the command-line entry point."""

from __future__ import annotations

import datetime as dt
import json
import logging
import shutil
import threading
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from . import __version__
from .alerts import ConsoleNotifier, Notifier, TelegramNotifier, WebhookNotifier
from .assets import CLIPS, DETECTOR, fetch_all
from .config import Settings
from .llm import LLM, OllamaLLM, RecordedLLM
from .orders import OrdersError, Rule, load_rules
from .pipeline import Watcher
from .sources import is_live, open_source
from .store import Event, Store

app = typer.Typer(
    help="Nightwatchman: brief your cameras in plain English.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()

OrdersOpt = Annotated[Path, typer.Option("--orders", "-o", help="Orders file (.yaml or .txt).")]


def _fail(message: str) -> typer.Exit:
    console.print(f"[bold red]error:[/] {message}")
    return typer.Exit(1)


def _rules_table(rules: list[Rule]) -> Table:
    table = Table(show_lines=True, title="Compiled standing orders")
    for column in ("Order", "Kind", "Watches for", "Where / when", "Verifier is asked"):
        table.add_column(column, overflow="fold")
    for r in rules:
        if r.kind == "patrol":
            watches = f"scene, every {r.patrol_every_s:g}s"
        elif r.kind == "sense":
            watches = f"{r.sense} sensor" + (f" in zone '{r.zone}'" if r.zone else "")
            if r.min_seconds:
                watches += f", for {r.min_seconds:g}s"
        elif r.kind == "crossing":
            heading = "" if r.direction == "any" else f", heading {r.direction}"
            watches = f"{', '.join(r.objects)} crossing line '{r.line}'{heading}"
        else:
            count = f"{r.min_count}+ " if r.min_count > 1 else ""
            watches = f"{count}{', '.join(r.objects)} for {r.min_seconds:g}s"
        where = r.zone or "anywhere"
        if r.hours:
            where += f"\n{r.hours.start:%H:%M}-{r.hours.end:%H:%M}"
        table.add_row(r.text, r.kind, watches, where, r.question)
    return table


def _load(orders: Path, settings: Settings, llm: LLM | None) -> tuple[list[Rule], dict]:  # type: ignore[type-arg]
    try:
        return load_rules(orders, llm)
    except OrdersError as exc:
        raise _fail(str(exc)) from exc


def _notifiers(settings: Settings, quiet: bool) -> list[Notifier]:
    out: list[Notifier] = []
    if settings.telegram_token and settings.telegram_chat_id:
        out.append(TelegramNotifier(settings.telegram_token, settings.telegram_chat_id))
    if settings.webhook_url:
        out.append(WebhookNotifier(settings.webhook_url))
    if not quiet:
        out.append(ConsoleNotifier(console))
    return out


def _detector(settings: Settings):  # type: ignore[no-untyped-def]
    from .detect import YoloxDetector

    try:
        return YoloxDetector(settings.detector_path)
    except FileNotFoundError as exc:
        raise _fail(str(exc)) from exc


def _print_rejected(event: Event) -> None:
    if event.status == "rejected":
        console.print(
            f"[dim]rejected {event.at[11:19]}  {event.trigger} -> {event.description} "
            f"({event.reason})[/]"
        )


FreshOpt = Annotated[
    bool, typer.Option("--fresh", help="Ask the model again instead of replaying its answers.")
]


def _recorded(settings: Settings, path: Path, fresh: bool, offline: bool = False) -> LLM:
    """The model, behind a recording of its past answers unless ``fresh``."""
    llm = settings.make_llm()
    return llm if fresh else RecordedLLM(llm, path, offline=offline)


def _replay_note(llm: LLM | None) -> None:
    if isinstance(llm, RecordedLLM) and llm.hits:
        console.print(
            f"[dim]{llm.hits} answers replayed from {llm.path}, {llm.misses} asked of the "
            "model. Times shown are what the model originally took. --fresh asks again.[/]"
        )


def _parse_at(at: str | None) -> dt.datetime | None:
    if at is None:
        return None
    try:
        clock = dt.time.fromisoformat(at)
    except ValueError as exc:
        raise _fail(f"--at expects HH:MM, got {at!r}") from exc
    return dt.datetime.combine(dt.date.today(), clock)


@app.command()
def setup(
    clips: Annotated[bool, typer.Option(help="Also fetch the sample clips (about 95 MB).")] = False,
    assets_only: Annotated[
        bool, typer.Option(help="Only download; skip the check that a vision model is ready.")
    ] = False,
) -> None:
    """Download the detector weights and check the vision model is ready."""
    settings = Settings.from_env()
    done, failed = fetch_all([DETECTOR], settings.detector_path.parent)
    for _, path, fetched in done:
        console.print(f"detector   {path}  [{'downloaded' if fetched else 'already present'}]")
    if clips:
        got, missing = fetch_all(CLIPS, Path("data/clips"))
        failed += missing
        for clip, path, _ in got:
            console.print(f"clip       {path}  [{clip.licence}; {clip.credit}]")
    for asset, error in failed:
        console.print(f"[red]FAILED[/]     {asset.name} from {asset.url}: {error}")
    if failed:
        raise _fail(f"{len(failed)} download(s) failed after 3 tries each. Run it again.")
    if not assets_only:
        doctor()


@app.command()
def doctor() -> None:
    """Check that everything a watch needs is in place."""
    settings = Settings.from_env()
    ok = True

    def line(name: str, good: bool, detail: str) -> None:
        nonlocal ok
        ok = ok and good
        mark = "[green]ok[/]  " if good else "[red]FAIL[/]"
        console.print(f"{mark} {name:<10} {detail}")

    line("detector", settings.detector_path.exists(), str(settings.detector_path))
    llm = settings.make_llm()
    if isinstance(llm, OllamaLLM):
        up = llm.available()
        hint = "" if up else f"  (run `ollama serve`, then `ollama pull {settings.model}`)"
        line("model", up, f"{settings.model} via Ollama{hint}")
    else:
        line("model", True, f"{settings.model} via {settings.openai_base_url} (not probed)")
    has_ffmpeg = shutil.which("ffmpeg") is not None
    console.print(
        f"{'[green]ok[/]  ' if has_ffmpeg else '[yellow]warn[/]'} {'ffmpeg':<10} "
        f"{'found' if has_ffmpeg else 'missing: events keep a thumbnail but no video clip'}"
    )
    telegram = bool(settings.telegram_token and settings.telegram_chat_id)
    console.print(f"[dim]info[/] {'telegram':<10} {'configured' if telegram else 'not configured'}")
    if not ok:
        raise typer.Exit(1)


@app.command("compile")
def compile_cmd(
    orders: Annotated[Path, typer.Argument(help="Orders file (.yaml or .txt).")],
    force: Annotated[bool, typer.Option(help="Recompile even if the lock file is fresh.")] = False,
) -> None:
    """Turn English orders into rules, show them, and write the lock file."""
    settings = Settings.from_env()
    try:
        rules, _ = load_rules(orders, settings.make_llm(), force=force)
    except OrdersError as exc:
        raise _fail(str(exc)) from exc
    console.print(_rules_table(rules))
    console.print(f"[dim]Wrote {orders.with_suffix('.lock.json')}. Review it; the watch loop "
                  "runs exactly these rules.[/]")  # fmt: skip


@app.command()
def replay(
    clip: Annotated[Path, typer.Argument(help="A recorded video file.")],
    orders: OrdersOpt = Path("orders.yaml"),
    at: Annotated[str | None, typer.Option(help="Pretend the clip starts at HH:MM.")] = None,
    fps: Annotated[float, typer.Option(help="Frames per second to analyse.")] = 8.0,
    verify: Annotated[bool, typer.Option(help="Use the vision model.")] = True,
    save: Annotated[bool, typer.Option(help="Store events for the dashboard.")] = True,
    json_out: Annotated[Path | None, typer.Option("--json", help="Write events here.")] = None,
    render: Annotated[
        Path | None, typer.Option(help="Also write an annotated video of the run (.mp4).")
    ] = None,
    fresh: FreshOpt = False,
) -> None:
    """Run the orders over a recorded clip. Same clip in, same events out."""
    settings = Settings.from_env()
    answers = settings.data_dir / "model-answers.jsonl"
    llm = _recorded(settings, answers, fresh) if verify else None
    rules, zones = _load(orders, settings, llm)
    from .verify import Verifier

    store = Store(settings.data_dir / "events.db") if save else None
    watcher = Watcher(
        source=clip.name, rules=rules, zones=zones, detector=_detector(settings),
        verifier=Verifier(llm) if llm else None, store=store,
        notifiers=[ConsoleNotifier(console)], media_dir=settings.data_dir if save else None,
        start_time=_parse_at(at) or dt.datetime.now().replace(microsecond=0),
        sync=True, on_event=_print_rejected,
    )  # fmt: skip
    renderer = None
    if render is not None:
        from .render import DemoRenderer

        try:
            renderer = DemoRenderer(watcher, render, fps)
        except RuntimeError as exc:
            raise _fail(str(exc)) from exc
        watcher.on_frame = renderer.frame
    try:
        stats = watcher.run(open_source(str(clip), fps=fps))
    except FileNotFoundError as exc:
        raise _fail(str(exc)) from exc
    if renderer is not None and renderer.close():
        console.print(f"[dim]Rendered {render}.[/]")

    s = stats.summary()
    console.print(
        f"\n{s['frames']} frames, detector ran on {s['detector_runs']}, "
        f"vision model called {s['model_calls']} times "
        f"(median {int(s['verify_ms_median']) / 1000:.1f}s).\n"
        f"[bold]{s['confirmed'] + s['unverified']} alerts[/] "
        f"({s['unverified']} unverified), {s['rejected']} rejected by the vision model, "
        f"{s['patrol_clear']} patrol checks clear."
    )
    _replay_note(llm)
    if json_out is not None:
        json_out.write_text(json.dumps([e.to_dict() for e in watcher.events], indent=2) + "\n")
    if save:
        console.print("[dim]Saved. Browse with `nwm serve`.[/]")


def _serve(app_obj, host: str, port: int) -> None:  # type: ignore[no-untyped-def]
    import uvicorn

    console.print(f"Dashboard: [bold]http://{host}:{port}[/]")
    uvicorn.run(app_obj, host=host, port=port, log_level="warning")


@app.command()
def watch(
    source: Annotated[str, typer.Argument(help='Webcam index ("0"), RTSP URL, or video file.')],
    orders: OrdersOpt = Path("orders.yaml"),
    fps: Annotated[float, typer.Option(help="Frames per second to analyse.")] = 8.0,
    port: Annotated[int, typer.Option(help="Dashboard port.")] = 8000,
    host: Annotated[str, typer.Option(help="Dashboard bind address.")] = "127.0.0.1",
    serve: Annotated[bool, typer.Option(help="Run the dashboard alongside.")] = True,
) -> None:
    """Watch a camera live and alert on violated orders."""
    settings = Settings.from_env()
    llm = settings.make_llm()
    rules, zones = _load(orders, settings, llm)
    console.print(_rules_table(rules))
    from .server import create_app
    from .verify import Verifier

    store = Store(settings.data_dir / "events.db")
    watcher = Watcher(
        source=source if is_live(source) else Path(source).name,
        rules=rules, zones=zones, detector=_detector(settings), verifier=Verifier(llm),
        store=store, notifiers=_notifiers(settings, quiet=False), media_dir=settings.data_dir,
        memory_dir=settings.data_dir / "senses",
        sync=False, want_live_view=serve, on_event=_print_rejected,
    )  # fmt: skip

    def loop() -> None:
        try:
            watcher.run(open_source(source, fps=fps, realtime=True))
        except (ConnectionError, FileNotFoundError) as exc:
            console.print(f"[bold red]error:[/] {exc}")
        console.print("[dim]Source ended.[/]")

    if not serve:
        loop()
        return
    threading.Thread(target=loop, name="nwm-watch", daemon=True).start()
    api = create_app(store=store, media_dir=settings.data_dir, rules=rules, zones=zones,
                     model=settings.model, watcher=lambda: watcher, llm=llm)  # fmt: skip
    _serve(api, host, port)


@app.command()
def serve(
    orders: OrdersOpt = Path("orders.yaml"),
    port: Annotated[int, typer.Option(help="Dashboard port.")] = 8000,
    host: Annotated[str, typer.Option(help="Dashboard bind address.")] = "127.0.0.1",
) -> None:
    """Browse stored events without a camera attached."""
    settings = Settings.from_env()
    rules, zones = load_rules(orders, None) if orders.exists() else ([], {})
    from .server import create_app

    store = Store(settings.data_dir / "events.db")
    api = create_app(store=store, media_dir=settings.data_dir, rules=rules, zones=zones,
                     model=settings.model, llm=settings.make_llm())  # fmt: skip
    _serve(api, host, port)


@app.command()
def habits(
    source: Annotated[str, typer.Argument(help='Webcam index ("0"), RTSP URL, or video file.')],
    out: Annotated[Path, typer.Option(help="Where to save the picture.")] = Path("habits.jpg"),
    fps: Annotated[float, typer.Option(help="Frames per second to look at.")] = 8.0,
    seconds: Annotated[float, typer.Option(help="Stop after this long (0: to the end).")] = 0.0,
) -> None:
    """Watch a source and show what the `unusual` sense learns about it. No model."""
    import cv2

    from .annotate import habits_picture
    from .senses import View
    from .senses.unusual import BINS, COLS, ROWS, Unusual
    from .track import Tracker

    detector, tracker, sense = _detector(Settings.from_env()), Tracker(), Unusual()
    last = None
    for item in open_source(source, fps=fps):
        sense.update(View(item.frame, tracker.update(detector(item.frame), item.t), item.t))
        last = item
        if seconds and item.t >= seconds:
            break
    if last is None:
        raise _fail(f"No frames could be read from {source}.")
    sense.flush()
    if not sense.habits:
        raise _fail("Nothing was tracked, so there is nothing to show.")

    table = Table(title=f"What was learned in {last.t:.0f}s", show_lines=True)
    for column in ("Kind", "Seen", "Usual top speed", "Usual longest stop", "Rarest it can call"):
        table.add_column(column)
    for group, learned in sorted(sense.habits.items(), key=lambda kv: -kv[1].tracks):
        speed = sorted(learned.speeds)[len(learned.speeds) // 2] if learned.speeds else 0.0
        stay = sorted(learned.stays)[len(learned.stays) // 2] if learned.stays else 0.0
        table.add_row(group, str(learned.tracks), f"{speed:.1f} heights/s", f"{stay:.0f}s",
                      f"1 in {learned.tracks + 2}")  # fmt: skip
    console.print(table)

    group, learned = max(sense.habits.items(), key=lambda kv: kv[1].tracks)
    came = [n / max(learned.tracks, 1) for n in learned.place]
    ways: list[int | None] = []
    for cell in range(COLS * ROWS):
        moved, best = learned.moving[cell], max(range(BINS), key=lambda b: learned.heading[cell][b])
        agree = learned.heading[cell][best]
        ways.append(best if moved >= 2 and agree >= 0.5 * moved else None)
    caption = (
        f"{learned.tracks} x {group} in {last.t:.0f}s. Bright: where they go. Arrows: which way."
    )
    cv2.imwrite(str(out), habits_picture(last.frame, came, ways, COLS, ROWS, caption))
    console.print(
        f"Saved {out}. It reports what fewer than 1 in {sense.rarity:.0f} did, so it stays "
        f"quiet until it has seen about {sense.rarity:.0f} of a kind."
    )


@app.command(name="senses")
def list_senses() -> None:
    """List the installed senses: the events an order can ask for by name."""
    from . import senses

    table = Table(show_lines=True, title="Installed senses")
    for column in ("Sense", "Watches for", "Owners say", "Looks at"):
        table.add_column(column, overflow="fold")
    for name, plugin in senses.available().items():
        looks_at = ", ".join(plugin.objects) + " tracks" if plugin.objects else "pixels"
        table.add_row(name, plugin.watches_for, ", ".join(plugin.phrases), looks_at)
    console.print(table)
    for broken in senses.BROKEN_PLUGINS:
        console.print(f"[yellow]Plug-in {broken!r} failed to load and was skipped.[/]")
    console.print(
        "[dim]An order that describes one of these compiles to it. Other packages add "
        "senses through the `nightwatchman.senses` entry point.[/]"
    )


@app.command()
def grid(
    source: Annotated[str, typer.Argument(help='Webcam index ("0"), RTSP URL, or video file.')],
    out: Annotated[Path, typer.Option(help="Where to save the image.")] = Path("zone-grid.jpg"),
    at: Annotated[float, typer.Option(help="Seconds into the source to grab.")] = 1.0,
) -> None:
    """Save a frame with a coordinate grid, to read zone corners off it."""
    import cv2

    from .annotate import coordinate_grid

    frame = None
    try:
        for item in open_source(source, fps=4.0):
            frame = item.frame
            if item.t >= at:
                break
    except (ConnectionError, FileNotFoundError) as exc:
        raise _fail(str(exc)) from exc
    if frame is None:
        raise _fail(f"No frames read from {source}")
    cv2.imwrite(str(out), coordinate_grid(frame))
    console.print(
        f"Saved {out}. Read the corners of your zone off the grid as \\[x, y] pairs "
        "and put them under `zones:` in the orders file."
    )


def _print_answer(answer) -> None:  # type: ignore[no-untyped-def]
    console.print(f"\n{answer.text}\n")
    for e in answer.events:
        mark = "[dim]no alert[/]" if e.status == "rejected" else "[bold red]ALERT[/]   "
        console.print(f"  {mark} #{e.id} {e.at.replace('T', ' ')}  {e.description or e.trigger}")
    if answer.considered:
        console.print(
            f"[dim]Answered from {answer.considered} log entries; no footage was re-watched. "
            "Open an event in the dashboard to check its clip.[/]"
        )


@app.command()
def ask(
    question: Annotated[str, typer.Argument(help="What you want to know, in plain English.")],
) -> None:
    """Ask what the cameras saw. Answered from the event log, with the events cited."""
    from .ask import ask as ask_log
    from .llm import LLMError

    settings = Settings.from_env()
    store = Store(settings.data_dir / "events.db")
    try:
        _print_answer(ask_log(store, settings.make_llm(), question))
    except LLMError as exc:
        raise _fail(str(exc)) from exc


@app.command()
def report(
    hours: Annotated[float, typer.Option(help="How far back the shift goes.")] = 12.0,
) -> None:
    """The handover: what happened while you were away."""
    from .ask import report as shift_report
    from .ask import shift_counts
    from .llm import LLMError

    settings = Settings.from_env()
    store = Store(settings.data_dir / "events.db")
    since = dt.datetime.now() - dt.timedelta(hours=hours)
    events = store.list(since=since.isoformat(timespec="seconds"), limit=500)
    c = shift_counts(events)
    console.print(
        f"[bold]Last {hours:g} hours:[/] {c['alerts']} alerts ({c['unverified']} unverified), "
        f"{c['rejected']} false alarms stopped by the verifier, {c['tamper']} tamper alarms."
    )
    for order, n in sorted(c["by_order"].items(), key=lambda kv: -kv[1]):
        console.print(f"  {n:>3} x  {order}")
    try:
        _print_answer(shift_report(store, settings.make_llm(), since))
    except LLMError as exc:
        console.print(f"[yellow]No written summary: {exc}[/]")


@app.command()
def feedback(
    orders: OrdersOpt = Path("orders.yaml"),
    out: Annotated[Path, typer.Option(help="Where to write the cases.")] = Path("evals/feedback"),
) -> None:
    """Turn the alerts you marked right or wrong into eval cases."""
    from .feedback import export_cases, summary

    settings = Settings.from_env()
    store = Store(settings.data_dir / "events.db")
    reviewed = store.reviewed()
    if not reviewed:
        console.print("Nothing reviewed yet. Open an event in the dashboard and mark it "
                      "right or wrong.")  # fmt: skip
        return
    s = summary(reviewed)
    judged = s["alerts_right"] + s["alerts_wrong"]
    console.print(
        f"You reviewed {len(reviewed)} events. Alerts: {s['alerts_right']} right, "
        f"{s['alerts_wrong']} false alarms"
        + (f" ({s['alerts_right'] / judged:.0%} precision on what you checked)" if judged else "")
        + f". Rejections: {s['rejections_right']} right, {s['rejections_wrong']} missed events."
    )
    rules, zones = load_rules(orders, None) if orders.exists() else ([], {})
    written, skipped = export_cases(store, settings.data_dir, out, rules, zones)
    cases = out / "cases.yaml"
    console.print(
        f"Wrote {written} cases to {cases}"
        + (f" ({skipped} skipped: no clip)" if skipped else "")
        + f". Replay them with `nwm eval {cases} --out {out / 'results'}`."
    )


@app.command()
def bench(
    clip: Annotated[Path | None, typer.Argument(help="Also measure on this clip.")] = None,
    fps: Annotated[float, typer.Option(help="Frames per second to analyse.")] = 8.0,
) -> None:
    """Measure tracker identity on known scenarios, and stage speed on a clip."""
    from .bench import clip_tracks, compare_trackers

    table = Table(title="Tracker identity, synthetic scenarios with known truth (20 seeds)")
    for column in ("Scenario", "Tracker", "Objects", "Ids given", "Id swaps", "Tracked"):
        table.add_column(column)
    for name, result in compare_trackers().items():
        for label, r in result.items():
            table.add_row(name, label.replace("_", " "), f"{r['objects']:g}", f"{r['ids']:.1f}",
                          f"{r['swaps']:.1f}", f"{r['tracked']:.0%}")  # fmt: skip
    console.print(table)
    if clip is None:
        return
    settings = Settings.from_env()
    try:
        m = clip_tracks(open_source(str(clip), fps=fps), _detector(settings))
    except FileNotFoundError as exc:
        raise _fail(str(exc)) from exc
    console.print(
        f"\n{clip.name}: {m['frames']} frames. Median per frame on this machine: "
        f"motion gate {m['motion_gate_ms']} ms, detector {m['detector_ms']} ms, "
        f"tracker {m['tracker_ms']} ms."
    )
    for label in ("iou_only", "motion_model"):
        console.print(
            f"  {label.replace('_', ' '):<13} {m[label]['person_tracks']} person tracks, "
            f"median {m[label]['median_seconds']} s each"
        )
    console.print("[dim]No ground truth on a clip: fewer, longer tracks from the same "
                  "detections means less fragmentation, not proof of correctness.[/]")  # fmt: skip


@app.command("eval")
def eval_cmd(
    manifest: Annotated[Path, typer.Argument(help="Eval cases file.")] = Path("evals/cases.yaml"),
    out: Annotated[Path, typer.Option(help="Where to write results.")] = Path("evals/results"),
    fresh: FreshOpt = False,
    offline: Annotated[
        bool, typer.Option(help="Never call the model: recorded answers only.")
    ] = False,
) -> None:
    """Measure false alarms with and without the vision verifier."""
    from .evals import run_eval, to_markdown

    settings = Settings.from_env()

    def progress(o) -> None:  # type: ignore[no-untyped-def]
        mark = "[green]ok[/]   " if o.alerted == o.expect else "[red]WRONG[/]"
        got = "alert" if o.alerted else "quiet"
        console.print(f"{mark} {o.id:<20} {got:<6} ({o.model_calls} model calls)")

    llm = _recorded(settings, manifest.parent / "model-answers.jsonl", fresh, offline)
    result = run_eval(manifest, _detector(settings), llm, on_case=progress)
    if isinstance(llm, RecordedLLM):
        result["answers_replayed"], result["answers_asked"] = llm.hits, llm.misses
    out.mkdir(parents=True, exist_ok=True)
    (out / "latest.json").write_text(json.dumps(result, indent=2) + "\n")
    markdown = to_markdown(result)
    (out / "latest.md").write_text(markdown)
    console.print(markdown)
    _replay_note(llm)


@app.callback(invoke_without_command=True)
def main(
    version: Annotated[bool, typer.Option("--version", help="Show version and exit.")] = False,
) -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    if version:
        console.print(f"nightwatchman {__version__}")
        raise typer.Exit()
