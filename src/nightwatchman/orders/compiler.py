"""Compile plain-English standing orders into typed rules.

The model is used once, at compile time. Its output is validated, shown to
the user and written to a lock file next to the orders file. The watch loop
only ever reads the lock file, so what runs at 3am is exactly what was
reviewed, and replays of recorded footage are deterministic.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from .. import senses
from ..detect import COCO_CLASSES
from ..llm import LLM, LLMError
from .schema import Hours, Rule, Zones, is_line

# Bump when the prompt or schema changes meaning, to invalidate old lock entries.
COMPILER_VERSION = 2


class OrdersError(ValueError):
    """The orders file is malformed or an order could not be compiled."""


@dataclass(frozen=True)
class OrdersFile:
    path: Path
    zones: Zones
    texts: list[str]
    explicit: dict[str, dict[str, Any]]  # order text -> hand-written rule fields

    @property
    def lock_path(self) -> Path:
        return self.path.with_suffix(".lock.json")


def read_orders(path: str | Path) -> OrdersFile:
    """Read ``orders.yaml`` (zones + orders) or a ``.txt`` with one order per line."""
    p = Path(path)
    if not p.exists():
        raise OrdersError(f"Orders file not found: {p}")
    if p.suffix == ".txt":
        lines = [ln.strip() for ln in p.read_text().splitlines()]
        return OrdersFile(p, {}, [ln for ln in lines if ln and not ln.startswith("#")], {})

    try:
        data = yaml.safe_load(p.read_text()) or {}
    except yaml.YAMLError as exc:
        raise OrdersError(f"{p}: not valid YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise OrdersError(f"{p}: expected a mapping with `orders:` and optional `zones:`")
    zones: Zones = {}
    for name, points in (data.get("zones") or {}).items():
        try:
            polygon = [(float(x), float(y)) for x, y in points]
        except (TypeError, ValueError) as exc:
            raise OrdersError(f"zone {name!r}: expected a list of [x, y] pairs") from exc
        if len(polygon) < 3 or not all(0 <= x <= 1 and 0 <= y <= 1 for x, y in polygon):
            raise OrdersError(f"zone {name!r}: need 3+ points with coordinates in 0..1")
        zones[str(name)] = polygon

    for name, points in (data.get("lines") or {}).items():
        try:
            ends = [(float(x), float(y)) for x, y in points]
        except (TypeError, ValueError) as exc:
            raise OrdersError(f"line {name!r}: expected two [x, y] pairs") from exc
        if len(ends) != 2 or not all(0 <= x <= 1 and 0 <= y <= 1 for x, y in ends):
            raise OrdersError(f"line {name!r}: need exactly 2 points with coordinates in 0..1")
        if str(name) in zones:
            raise OrdersError(f"{name!r} is used for both a zone and a line")
        zones[str(name)] = ends

    texts: list[str] = []
    explicit: dict[str, dict[str, Any]] = {}
    for item in data.get("orders") or []:
        if isinstance(item, str):
            texts.append(item.strip())
        elif isinstance(item, dict) and "text" in item:
            text = str(item["text"]).strip()
            texts.append(text)
            if "rule" in item:
                explicit[text] = dict(item["rule"])
        else:
            raise OrdersError(f"{p}: each order is a string or a mapping with `text:`")
    if not texts:
        raise OrdersError(f"{p}: no orders found")
    return OrdersFile(p, zones, texts, explicit)


def order_key(text: str, zones: Zones) -> str:
    """Stable identity of an order: changes when its text or the zone names do."""
    payload = json.dumps([COMPILER_VERSION, text, sorted(zones)], separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


def _rule_id(text: str, key: str) -> str:
    words = re.findall(r"[a-z0-9]+", text.lower())[:4]
    return "-".join(words + [key[:4]])


def draft_schema(zones: Zones) -> dict[str, Any]:
    """JSON schema the model must fill in. Enums make invalid classes and zones impossible."""
    areas = sorted(name for name, points in zones.items() if not is_line(points))
    lines = sorted(name for name, points in zones.items() if is_line(points))
    zone: dict[str, Any] = {"type": ["string", "null"], "enum": [*areas, None]}
    line: dict[str, Any] = {"type": ["string", "null"], "enum": [*lines, None]}
    plugins = list(senses.available())
    kinds = ["presence", "unattended", "patrol"]
    kinds += (["crossing"] if lines else []) + (["sense"] if plugins else [])
    hhmm = {"type": ["string", "null"], "pattern": "^([01][0-9]|2[0-3]):[0-5][0-9]$"}
    return {
        "type": "object",
        "properties": {
            "kind": {"type": "string", "enum": kinds},
            "objects": {"type": "array", "items": {"type": "string", "enum": list(COCO_CLASSES)}},
            "zone": zone,
            "line": line,
            "direction": {"type": "string", "enum": ["any", "up", "down", "left", "right"]},
            "sense": {"type": ["string", "null"], "enum": [*plugins, None]},
            "hours_start": hhmm,
            "hours_end": hhmm,
            "min_seconds": {"type": "number", "minimum": 0},
            "min_count": {"type": "integer", "minimum": 1},
            "question": {"type": "string"},
        },
        "required": [
            "kind", "objects", "zone", "line", "direction", "sense", "hours_start", "hours_end",
            "min_seconds", "min_count", "question",
        ],
    }  # fmt: skip


PROMPT = """\
You convert a security camera owner's standing order into a machine rule.

The camera has a cheap object detector that only recognises these classes:
{classes}

It cannot see colours, clothing, actions, or anything not in that list. A slower
vision model checks each trigger by looking at the frames and answering `question`.

Choose `kind`:
- "presence": the order is about people, vehicles, animals or objects in the class
  list. Fires when at least `min_count` of `objects` are present for `min_seconds`.
  Put every attribute or action the detector cannot see into `question`.
- "unattended": a bag or luggage left behind with nobody near it.
- "crossing": something crosses one of the named lines (a tripwire): "crosses",
  "comes through", "goes past", "enters through". Only if the order names a line.
- "sense": the order is about one of the events below. Each has its own sensor
  that notices it as it happens; set `sense` to its name and leave `objects` empty.
{senses}
- "patrol": the order is about something with no class in the list and no sensor
  above, such as smoke, flooding, a door left open, or a light left on. `objects`
  must be empty.

Fill the fields:
- objects: only classes the order is about. "anyone"/"someone" means ["person"].
  "vehicle" means ["car", "truck", "bus", "motorcycle"].
- zone: one of {zones} if the order names that place, otherwise null.
- line: for "crossing" only, one of {lines}; otherwise null.
- sense: for "sense" only, one of the sensor names above; otherwise null.
- direction: for "crossing" only, which way the object is moving in the picture
  as it crosses: "left", "right", "up" (away from the camera, towards the top) or
  "down" (towards the bottom). "any" if the order does not say.
- hours_start / hours_end: 24-hour "HH:MM" if the order limits the time of day,
  otherwise null. "after 11pm" means 23:00 to 06:00. "at night" means 22:00 to 06:00.
- min_seconds: how long the condition must last. 0 if the order gives no duration.
- min_count: how many objects are needed. "more than 3 people" means 4. Default 1.
- question: one yes/no question, answerable by looking at a few frames, that is YES
  exactly when the order is violated. It must repeat every detail of the order
  that the detector cannot see: colours, clothing, what someone is doing. Never
  drop a detail: "a red car" must stay "a red car", not "a car".

Examples:
Order: Alert me if anyone is in the parking lot after 11pm for more than 2 minutes.
{{"kind":"presence","objects":["person"],"zone":null,"line":null,"direction":"any","sense":null,"hours_start":"23:00","hours_end":"06:00","min_seconds":120,"min_count":1,"question":"Is there a person in the parking lot?"}}
Order: Tell me if someone is not wearing a helmet.
{{"kind":"presence","objects":["person"],"zone":null,"line":null,"direction":"any","sense":null,"hours_start":null,"hours_end":null,"min_seconds":0,"min_count":1,"question":"Is any person visible who is not wearing a helmet?"}}
Order: Tell me if a red truck parks here.
{{"kind":"presence","objects":["truck"],"zone":null,"line":null,"direction":"any","sense":null,"hours_start":null,"hours_end":null,"min_seconds":0,"min_count":1,"question":"Is there a red truck parked in the scene?"}}
Order: Tell me when a car crosses the gate line going left.
{{"kind":"crossing","objects":["car"],"zone":null,"line":"gate","direction":"left","sense":null,"hours_start":null,"hours_end":null,"min_seconds":0,"min_count":1,"question":"Is a car crossing the marked line?"}}
Order: Smoke or fire anywhere, immediately.
{{"kind":"patrol","objects":[],"zone":null,"line":null,"direction":"any","sense":null,"hours_start":null,"hours_end":null,"min_seconds":0,"min_count":1,"question":"Is there visible fire or smoke in the scene?"}}
Order: A bag left alone for a minute.
{{"kind":"unattended","objects":["backpack","handbag","suitcase"],"zone":null,"line":null,"direction":"any","sense":null,"hours_start":null,"hours_end":null,"min_seconds":60,"min_count":1,"question":"Is there a bag or piece of luggage with no person next to it?"}}
{sense_examples}

Order: {order}
"""


def _sense_prompt() -> tuple[str, str]:
    """The part of the prompt that is written by whichever senses are installed."""
    lines, examples = [], []
    for name, plugin in senses.available().items():
        said = ", ".join(f'"{p}"' for p in plugin.phrases)
        lines.append(f'  - "{name}": {plugin.watches_for}. Owners say: {said}.')
        order, question = plugin.example
        draft: dict[str, Any] = {"kind": "sense", "objects": [], "zone": None, "line": None, "direction": "any",
                 "sense": name, "hours_start": None, "hours_end": None, "min_seconds": 0,
                 "min_count": 1, "question": question}  # fmt: skip
        examples.append(f"Order: {order}\n{json.dumps(draft, separators=(',', ':'))}")
    return "\n".join(lines) or "  (no sensors installed)", "\n".join(examples)


def draft_to_rule(text: str, key: str, draft: dict[str, Any]) -> Rule:
    """Validate a model draft (or hand-written rule fields) into a Rule."""
    fields = dict(draft)
    start, end = fields.pop("hours_start", None), fields.pop("hours_end", None)
    if start and end and "hours" not in fields:
        fields["hours"] = Hours(start=start, end=end)
    if fields.get("kind") == "presence" and not fields.get("objects"):
        # Nothing the detector can trigger on: let the vision model patrol instead.
        fields["kind"] = "patrol"
    kind = fields.get("kind")
    if kind == "unattended" and not fields.get("min_seconds"):
        fields["min_seconds"] = 10.0
    if kind == "presence" and not fields.get("min_seconds"):
        fields["min_seconds"] = 1.0  # debounce single-frame detector blips
    if kind == "sense":
        fields.setdefault("min_seconds", 0.0)  # a sense does its own debouncing
        plugin = senses.get(str(fields.get("sense") or ""))
        if plugin is not None and not fields.get("question"):
            fields["question"] = plugin.example[1]
    try:
        return Rule(id=_rule_id(text, key), text=text, **fields)
    except ValidationError as exc:
        raise OrdersError(f"Order {text!r} compiled to an invalid rule: {exc}") from exc


def compile_order(text: str, zones: Zones, llm: LLM) -> Rule:
    sense_lines, sense_examples = _sense_prompt()
    prompt = PROMPT.format(
        classes=", ".join(COCO_CLASSES),
        senses=sense_lines,
        sense_examples=sense_examples,
        zones=", ".join(f'"{z}"' for z in sorted(zones) if not is_line(zones[z]))
        or "(no zones defined)",
        lines=", ".join(f'"{z}"' for z in sorted(zones) if is_line(zones[z]))
        or "(no lines defined)",
        order=text,
    )
    key = order_key(text, zones)
    last_error: Exception | None = None
    for _ in range(2):
        try:
            return draft_to_rule(text, key, llm.ask(prompt, draft_schema(zones)))
        except (LLMError, OrdersError) as exc:
            last_error = exc
    raise OrdersError(f"Could not compile order {text!r}: {last_error}")


def load_rules(
    path: str | Path, llm: LLM | None = None, *, force: bool = False
) -> tuple[list[Rule], Zones]:
    """Return the rules for an orders file, compiling only what the lock file lacks.

    With ``llm=None`` nothing is compiled: a missing lock entry is an error. This
    is how the watch loop and the tests guarantee no model call at start-up.
    """
    orders = read_orders(path)
    locked: dict[str, Any] = {}
    if orders.lock_path.exists() and not force:
        locked = json.loads(orders.lock_path.read_text()).get("rules", {})

    rules: list[Rule] = []
    entries: dict[str, Any] = {}
    for text in orders.texts:
        key = order_key(text, orders.zones)
        if text in orders.explicit:
            rule = draft_to_rule(text, key, orders.explicit[text])
        elif key in locked:
            rule = Rule.model_validate(locked[key])
        elif llm is not None:
            rule = compile_order(text, orders.zones, llm)
        else:
            raise OrdersError(
                f"Order not compiled yet: {text!r}. Run `nwm compile {orders.path}` first."
            )
        if rule.zone is not None and len(orders.zones.get(rule.zone, [])) < 3:
            raise OrdersError(f"Order {text!r} refers to unknown zone {rule.zone!r}")
        if rule.line is not None and not is_line(orders.zones.get(rule.line, [])):
            raise OrdersError(f"Order {text!r} refers to unknown line {rule.line!r}")
        rules.append(rule)
        entries[key] = rule.model_dump(mode="json")

    if entries != locked:
        lock = {"compiler_version": COMPILER_VERSION, "rules": entries}
        orders.lock_path.write_text(json.dumps(lock, indent=2) + "\n")
    return rules, orders.zones
