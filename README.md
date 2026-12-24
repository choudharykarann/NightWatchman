# Nightwatchman

[![CI](https://github.com/choudharykarann/NightWatchman/actions/workflows/ci.yml/badge.svg)](https://github.com/choudharykarann/NightWatchman/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

**A night watchman for your cameras. It learns what normal looks like on each
one, takes orders in plain English, and has a vision model check every alarm
before it reaches you.**

![A replay of the warehouse example: one alert, and one alarm the vision model turned down](docs/demo.gif)

*Rendered by `nwm replay --render` from a real run. The sentences, verdicts and
checking times are the model's own.*

Most camera alerts get muted within a week, because "motion detected" and
"person detected" are not what anyone asked for. You asked whether someone is
climbing the fence, whether a worker is missing a helmet, whether something is
on fire. Nightwatchman takes orders written the way you would brief a guard:

```yaml
orders:
  - Alert me if anyone on the floor is not wearing a hard hat.
  - Tell me when two or more workers are on the floor together.
  - Smoke or fire anywhere, immediately.
```

and answers with one sentence and a clip, only when the order was actually
violated:

> **ALERT 14:00:35** Two workers in orange vests and yellow hard hats are
> standing together on the concrete floor.

On the same clip the hard-hat order triggered six times. It said no six
times, and kept each refusal with its reason so you can check its work.

## It learns the place

Every camera system finds what it was told to look for. A watchman who has
worked a site for a month does something else: he knows where people walk,
which way, how fast, where nobody ever stands, and that nobody is here at 3am.
He notices what is *off* without a rule for it.

![What Nightwatchman learned from 139 seconds of one camera: where people walk and which way](docs/habits.jpg)

*`nwm habits` on a sample clip: bright is where people go, arrows are the way
they move there. Nobody told it any of this.*

One order turns it on:

```yaml
orders:
  - Tell me about anything out of the ordinary.
```

and what it reports comes with the reason, counted from its own memory
(these five are its actual output on the simulated corridor described below):

```text
person where 0 of 160 seen before came
person heading left where 0 of 160 that moved through here went that way
person moving at 2.6 body heights per second, faster than all but 0 of 160 seen before
person in one spot for 6s, longer than all but 0 of 160 seen before
person at 03:00, an hour when 0 of 201 seen before were here
```

There is no neural network in it and nothing to train. For everything a track
is doing it asks one question: what share of the tracks seen before did this?
The share is the rule of succession, `(k + 1) / (n + 2)`, which gives two
things for free. It cannot call anything rarer than 1 in 100 until it has seen
about a hundred, so there is no warm-up period to configure. And it gets used
to things: once people start using the side door, the side door stops being
news. A busy scene does not flood you either, because the alarm level is never
lower than what 99% of earlier tracks on that camera reached.

Measured, with the limits:

- **Simulated corridor with known truth** (people walk one way along one
  path). After 160 walkers it caught someone in the unused corner, someone
  walking against the flow, a runner and a loiterer: 20 of 20 random seeds
  each. Of 300 further ordinary walkers it reported none, on each of 5 seeds;
  the same on a simulated square where everyone wanders differently.
- **Real clips.** The ten fixed-camera sample clips hold 7 to 35 tracks each,
  so at the default 1 in 100 it reports nothing on any of them, which is the
  design working. Set to 1 in 20 it reports two people on one clip, 56 seconds
  in, in a part of the picture none of the 18 before them had entered, and
  nothing on the other nine.
- **Not tested:** a real camera over days, which is what this is for, and so
  the hour-of-day habit on real data. The sample clips are too short.

## What it does

- **Orders in plain English**, compiled once into typed rules you can read.
- **A vision model checks every alarm** before you hear about it, and looks
  twice before it alerts.
- **Zones, tripwires and dwell times**: "at the gate for 20 seconds", "crosses
  the door line going left".
- **It learns what is normal** on each camera and reports what is not, with
  the reason, and no rules written by anyone.
- **Senses**: plug-in detectors for events instead of objects. Falls, flames
  and running are built in; a new one is a single class, and the English
  compiler learns it the moment it is registered.
- **Patrol** for what no detector has a class for: smoke, an open door.
- **Tamper detection**: a covered, smeared or turned camera raises its own
  alarm, with no model involved.
- **Ask your cameras**: "Was anyone on the floor without a hard hat?" is
  answered from the log, with the events it relied on.
- **Your corrections become tests**: mark an alert right or wrong and it turns
  into a regression case.
- **Runs on your machine.** Frames never leave it. Measured, with the failures
  written down.

## How it works

```mermaid
flowchart LR
    C[Camera / RTSP / file] --> M[Motion gate<br/>&lt;1 ms]
    M -->|scene changed| D[Detector + Kalman tracker<br/>~40 ms, CPU]
    D --> R[Rule engine<br/>zones, tripwires, dwell, hours]
    R -->|trigger| V[Vision model<br/>seconds, local]
    V -->|confirm| A[Alert + clip<br/>Telegram / webhook]
    V -->|reject| L[Rejected log<br/>with the reason]
    O[Orders in English] -->|compiled once| K[(orders.lock.json)] --> R
    C --> T[Tamper watch<br/>covered, blurred, moved] --> A
    A & L --> Q[Event log<br/>search, ask, report]
```

Each stage is cheaper than the next and decides what the next one sees, so the
slow model looks at a handful of moments instead of at video. Three ideas carry
the design; the full reasoning is in [DESIGN.md](DESIGN.md).

- **Orders are compiled, not interpreted.** English becomes a typed rule in a
  lock file you can read and commit. The watch loop runs exactly that file, so
  the same footage always gives the same triggers.
- **The detector proposes, the vision model disposes.** A class detector can
  say "person". Only the model can say "person without a helmet". Things with
  no detector class at all (fire, smoke) are handled by a periodic patrol look.
- **Nothing is hidden.** Rejected alarms are stored with the model's sentence
  and reason. If the model is down, the alert still goes out, marked unverified.

## Quick start

Needs Python 3.11 to 3.13, [uv](https://docs.astral.sh/uv/) and
[Ollama](https://ollama.com). `ffmpeg` is optional (without it events keep a
thumbnail but no video clip).

```bash
git clone https://github.com/choudharykarann/NightWatchman.git
cd NightWatchman
uv sync
ollama pull qwen3-vl:4b          # 3.3 GB vision model, runs locally
uv run nwm setup --clips         # detector weights (35 MB) + sample clips (95 MB)

uv run nwm compile examples/warehouse.yaml
uv run nwm replay data/clips/worker-zone-detection.mp4 --orders examples/warehouse.yaml
uv run nwm serve --orders examples/warehouse.yaml      # http://127.0.0.1:8000
```

Watch a live camera, with the dashboard alongside:

```bash
uv run nwm watch 0 --orders my-orders.yaml                    # webcam
uv run nwm watch rtsp://user:pass@camera/stream --orders my-orders.yaml
```

Phone alerts: copy `.env.example` to `.env` and fill in a Telegram bot token,
or a webhook URL for Home Assistant and similar.

## Writing orders

```yaml
zones:                       # optional; polygons in 0..1 frame coordinates
  gate: [[0.05, 0.4], [0.45, 0.4], [0.45, 0.95], [0.05, 0.95]]
lines:                       # optional; tripwires, two points each
  door: [[0.5, 0.1], [0.5, 1.0]]

orders:
  - Alert me if anyone is at the gate after 11pm for more than 20 seconds.
  - Tell me if a bag is left unattended for a minute.
  - Smoke or fire anywhere, immediately.
  - Tell me when someone wearing a hat crosses the door line.

  # Or skip the model and write the rule yourself:
  - text: Any dog in the yard.
    rule: {kind: presence, objects: [dog], question: "Is there a dog?"}
```

To find zone corners, `nwm grid 0` saves a frame with a labelled coordinate
grid.

`nwm compile` prints what each order became and writes `orders.lock.json`:

| Order | Kind | Watches for | Verifier is asked |
|---|---|---|---|
| Alert me if anyone on the floor is not wearing a hard hat. | presence | person for 1s | Is there a person on the floor who is not wearing a hard hat? |
| Tell me when two or more workers are on the floor together. | presence | 2+ person for 1s | Are there two or more people visible together on the floor? |
| Smoke or fire anywhere, immediately. | patrol | scene, every 10s | Is there visible fire or smoke in the scene? |
| Tell me when anyone crosses the hallway line going left. | crossing | person crossing line 'hallway', heading left | Is a person crossing the marked hallway line going left? |

The last row is from [`examples/hallway.yaml`](examples/hallway.yaml). For a
tripwire the rule engine decides the crossing and its direction from the
track's path; the vision model is only asked about what geometry cannot see,
such as the hat.

## Senses: detectors for events, as plug-ins

A class detector knows things: person, car, bag. Most of what people want to
be told about is an event: someone fell, something is burning, someone ran.
Each of those is a **sense**: a small piece of signal processing over what the
cascade already has (tracks and pixels), which only decides when the vision
model should look.

| Sense | What it measures | Needs |
|---|---|---|
| `fall` | A person's outline goes from upright to lying down, the head drops by a third of their height within 1.5 s, and they stay down | person tracks |
| `flame` | A fire-coloured area with a yellow-white core that keeps changing shape without moving away | pixels only |
| `running` | A person covering more than 1.6 of their own heights per second, measured over 0.8 s | person tracks |
| `unusual` | What fewer than 1 in 100 earlier tracks on this camera did: place, direction, speed, standing time, hour | tracks, and its own memory |

A sense is one class. This is a complete one:

```python
from nightwatchman.senses import Sense, Signal, View, register


@register
class Crowding(Sense):
    name = "crowding"
    watches_for = "more people in view than the room is meant to hold"
    phrases = ("too crowded", "overcrowding", "too many people")
    example = ("Tell me if it gets too crowded.", "Are there more than ten people here?")
    objects = ("person",)
    verifier_note = "A counter saw more than ten person outlines at once."

    def update(self, view: View) -> list[Signal]:
        people = [t for t in view.tracks if t.label == "person"]
        if len(people) <= 10:
            return []
        return [
            Signal(
                self.name,
                view.t,
                f"{len(people)} people in view",
                tuple(t.box for t in people),
                tuple(t.id for t in people),
            )
        ]
```

Nothing else changes. The compiler's prompt and its JSON schema are generated
from the registry, so "tell me if it gets too crowded" can now compile to
`crowding`. The watch loop runs a sense only while some order uses it. The
vision model is told what the sense measured and what it tends to mistake.
Zones, hours, hold times, cooldowns, clips, feedback and `ask` all apply
without the sense knowing they exist. Another package can ship a sense through
the `nightwatchman.senses` entry point, and `nwm senses` lists what is
installed.

Measured on the sample clips, with no vision model involved:

- **Ten fixed-camera clips (11 minutes): no signal from `fall`, `flame` or
  `running`.**
  That includes the warehouse clip, where orange vests and yellow hard hats
  are the colour of fire, and people passing close to each other.
- **The real house fire: `flame` signals 2.9 s in.** In the recorded eval the
  fire *patrol* order spent 24 vision-model calls on the four clips with no
  fire, to say "nothing" each time. `flame` raised nothing on those clips, so
  it would have spent none.
- **That same house-fire clip is hand-held news footage, and on it `fall`
  and `running` misfire** (71 and 7 signal frames). Senses assume a camera
  that does not move.

What is not tested: `fall` and `running` have only seen synthetic positives
(outlines moved the way the event moves, through the real tracker), because no
sample clip contains a real fall or a runner. Compiling an English order to a
sense is tested with a stand-in model and has not been run with the real one;
[`examples/senses.yaml`](examples/senses.yaml) uses explicit rules and needs
no model. `flame` sees flames, not smoke.

A fight sense was built twice (share of pixels changing around two people,
then optical flow with the pair's common motion removed) and is not included:
neither measure separated a struggle from two people walking. Fights are still
covered the slower way, as "two or more people" with the vision model judging
each time.

## Ask your cameras

![The dashboard answering a question from the event log](docs/dashboard.jpg)

```text
$ nwm ask "Was anyone on the floor without a hard hat?"
No, no one was on the floor without a hard hat. At 14:00:04, 14:00:13, 14:00:35,
14:00:38, 14:00:49, and 14:00:59, all individuals seen were wearing orange vests
and yellow hard hats.

$ nwm ask "Did a dog come in?"
No dog was seen in the log. The log shows only workers in orange vests and
yellow hard hats on the floor, with no mention of a dog.
```

Every time the vision model looks, it writes a sentence, including when it
rejects an alarm. That makes the log a description of the footage. A question
is answered from those sentences in one short text-only call, and the answer
lists the events it used so you can open their clips. `nwm report` writes the
same kind of summary for a whole shift. Nothing here re-watches video, so it
only knows about moments that were flagged.

## Tamper detection

A hand over the lens, spray paint, or a shove so the camera faces a wall gives
the detector nothing to detect. A separate check compares each frame's
contrast, sharpness and layout with that camera's own recent normal, so a dim
car park is fine and dusk raises nothing, but an office going black in a
second does. It needs no model and keeps the seconds before the view was lost.

On the 11 sample clips (14 minutes) it raised no false alarm. With tampering
simulated on each clip (blacked out, heavily blurred, swapped for another
scene) it caught 33 of 33, labelling 30 correctly; the other three were
swapped-in scenes flat or soft enough to read as covered or blurred.

## Your corrections become tests

Open any alert or rejected alarm in the dashboard and mark it right or wrong.
`nwm feedback` exports everything you reviewed as eval cases: the clip, the
order, the exact rule that ran, and now the correct answer. `nwm eval` replays
them, so a prompt or model change that brings an old mistake back is caught
before it reaches a camera. It also reports precision on what you checked.

## Model answers are recorded

A replay over recorded footage asks the vision model exactly the same
questions every time. So every answer is saved, keyed by the model, the
prompt and the image bytes, and the next run reads it back:

```text
$ nwm eval --offline        # never calls the model; fails on a question it has not seen
$ nwm replay CLIP -o ORDERS # asks only what it has not asked before
$ nwm replay ... --fresh    # ask again anyway
```

A replayed verdict reports the time the model originally took, not zero. The
recording for the eval lives next to the cases, so once it is committed the
results table can be re-derived on a machine with no model at all. The
published `v0.1.0` numbers were measured before this existed, so they have no
recording yet.

## Tracking

Dwell timers and "already alerted" state hang off a track's identity, so losing
it means a repeated alarm or a timer that restarts. The tracker predicts where
each object will be with a Kalman filter and matches against that. Measured
with `nwm bench` against the plain overlap tracker it replaced:

| Scenario (known truth, 20 noise seeds) | Overlap only | With motion model |
|---|---|---|
| One person hidden behind a pillar for a second | 2 ids | 1 id |
| Two people cross paths | 3.9 ids, 1.8 swaps | 2 ids, 0 swaps |
| Cyclist moving 0.7 of its width per frame | never tracked | tracked 15% of the time |
| `vtest.avi`, a busy path, same detections | 59 tracks, median 5.5 s | 32 tracks, median 10.3 s |

The last row has no ground truth, so it shows less fragmentation, not proof of
correctness. The third row is a real limit: raise `--fps` for fast subjects.

## Results

Measured with `nwm eval` on 29 hand-labelled cases across 10 clips, on a
fanless MacBook Air with a 4B local model (`qwen3-vl:4b`). Labels were written
before the first run and not changed afterwards.

These numbers are from the `v0.1.0` tag. The motion-model tracker came after
it, and the full eval has not been rerun since; the verifier's prompt for
these orders is unchanged.

| Stage | Correct alerts | False alarms | Missed | Precision | Recall |
|---|---|---|---|---|---|
| Detector + rules only | 12 | 11 | 0 | 0.52 | 1.00 |
| + vision verifier, single look | 12 | 3 | 0 | 0.80 | 1.00 |
| + second look on confirmations | 12 | 1 | 0 | 0.92 | 1.00 |

The detector alone alerts on almost everything, because "a person is here" is
all it can say. The verifier removed 10 of its 11 false alarms and dropped no
real alert. The five fire/smoke patrol cases (one real fire, four scenes with
none, including a warehouse full of orange vests) were all correct.

What it cost: 145 model calls over 14,806 frames. Median verification time was
17 s in this run, with calls back to back on a laptop that was thermally
throttling; single calls on a cool machine took 2 to 5 s.

Read these numbers for what they are:

- **It is a small test, and not a held-out one.** The first run
  ([run 1](evals/results/run1-baseline.md)) had two false alarms with a single
  look. The second look and a prompt fix were added after seeing those errors,
  then measured on the same 29 cases ([run 2](evals/results/run2-second-look.md)).
- **The model is not perfectly repeatable.** Single-look false alarms were 2 in
  run 1 and 3 in run 2, on different cases.
- **One case is still wrong.** On a low-resolution, top-down view of a path, the
  model twice said a small standing figure was "lying on the grass", and said so
  again on the close-up. Small, blurry people are where it breaks.
- **A bug the eval found.** The compiler turned "a red car drives in" into the
  question "is there a car in motion?". The verifier still rejected the white
  car, but only by luck. The compiler prompt now forbids dropping attributes.

Every case, with the order, the expected answer and what each stage did, is in
[`evals/results/`](evals/results/). The cases are in
[`evals/cases.yaml`](evals/cases.yaml); add your own clips and rerun.

## Commands

| Command | What it does |
|---|---|
| `nwm setup [--clips]` | Download detector weights (and sample clips), check the model |
| `nwm doctor` | Check detector, model, ffmpeg and alert channels |
| `nwm grid SOURCE` | Save a frame with a 0..1 coordinate grid, for writing zones |
| `nwm compile ORDERS` | Compile English orders, show the rules, write the lock file |
| `nwm replay CLIP -o ORDERS` | Run orders over a recording, deterministically; `--render` writes an annotated video |
| `nwm watch SOURCE -o ORDERS` | Watch a webcam, RTSP stream or file live, with the dashboard |
| `nwm serve` | Browse stored alerts and rejected alarms |
| `nwm ask "QUESTION"` | Answer a question from the event log, citing events |
| `nwm report` | Write the handover for the last shift |
| `nwm feedback` | Export the events you marked right or wrong as eval cases |
| `nwm senses` | List the installed senses |
| `nwm habits SOURCE` | Show and draw what the `unusual` sense learns about a camera |
| `nwm eval` | Score the system on the labelled cases in `evals/cases.yaml`; `--offline` uses recorded answers only |
| `nwm bench [CLIP]` | Measure tracker identity and per-stage speed |

## Tests

```bash
uv run pytest              # 151 unit tests, no model or weights needed (about two seconds)
uv run pytest -m assets    # real footage: golden replay, tamper, senses
uv run ruff check . && uv run mypy
```

The vision model is faked in unit tests and the whole cascade runs on synthetic
frames, so CI needs no GPU and no downloads. A second CI job fetches the
weights and one clip and replays real footage: if a change moves the moment an
order fires, it fails.

## Limits

Single camera per process. COCO classes at the trigger stage. A rejection
takes 2 to 5 seconds on a laptop; a confirmed alert takes two looks, which took
between 4 and 20 seconds in the runs here depending on how hot the laptop was.
An object moving more than half its own width per frame is not tracked.
Senses assume a fixed camera, and only `flame` has seen a real positive. No dashboard login and no retention
policy yet. The full list, including what has not been tested, is in
[DESIGN.md](DESIGN.md#known-limits).

There is deliberately no face recognition and no emotion, age, gender or
ethnicity inference. See [the privacy position](DESIGN.md#privacy-position).

## Contributing

Bug reports, new senses and eval cases are welcome: see
[CONTRIBUTING.md](CONTRIBUTING.md). Security reports go through
[SECURITY.md](SECURITY.md). Changes by version are in
[CHANGELOG.md](CHANGELOG.md).

## Credits

- Detector: [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) (Apache-2.0)
- Sample clips, fetched by `nwm setup --clips`. They are not redistributed here,
  except for the frames in the demo images above, which come from Intel's
  `worker-zone-detection` clip:
  [Intel IoT DevKit sample-videos](https://github.com/intel-iot-devkit/sample-videos)
  (CC BY 4.0), OpenCV's `vtest.avi`, and
  ["House fire on Jlagran Street, Yogyakarta"](https://commons.wikimedia.org/wiki/File:House_fire_on_Jlagran_Street,_Yogyakarta.webm)
  from Wikimedia Commons (CC BY-SA 4.0)

## Licence

Apache-2.0. See [LICENSE](LICENSE).
