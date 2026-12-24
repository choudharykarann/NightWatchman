# Nightwatchman

**A night watchman for your cameras. Brief it in plain English; a vision model
checks every alarm before it reaches you.**

![The dashboard: live view, standing orders, and the alert feed](docs/dashboard.jpg)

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

## How it works

```mermaid
flowchart LR
    C[Camera / RTSP / file] --> M[Motion gate<br/>&lt;1 ms]
    M -->|scene changed| D[Detector + tracker<br/>~40 ms, CPU]
    D --> R[Rule engine<br/>zones, dwell, counts, hours]
    R -->|trigger| V[Vision model<br/>seconds, local]
    V -->|confirm| A[Alert + clip<br/>Telegram / webhook]
    V -->|reject| L[Rejected log<br/>with the reason]
    O[Orders in English] -->|compiled once| K[(orders.lock.json)] --> R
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

orders:
  - Alert me if anyone is at the gate after 11pm for more than 20 seconds.
  - Tell me if a bag is left unattended for a minute.
  - Smoke or fire anywhere, immediately.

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

## Results

Measured with `nwm eval` on 29 hand-labelled cases across 10 clips, on a
fanless MacBook Air with a 4B local model (`qwen3-vl:4b`). Labels were written
before the first run and not changed afterwards.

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
| `nwm replay CLIP -o ORDERS` | Run orders over a recording, deterministically |
| `nwm watch SOURCE -o ORDERS` | Watch a webcam, RTSP stream or file live, with the dashboard |
| `nwm serve` | Browse stored alerts and rejected alarms |
| `nwm eval` | Score the system on the labelled cases in `evals/cases.yaml` |

## Tests

```bash
uv run pytest              # 75 unit tests, no model or weights needed (under a second)
uv run pytest -m assets    # replays real footage against a golden file
uv run ruff check . && uv run mypy
```

The vision model is faked in unit tests and the whole cascade runs on synthetic
frames, so CI needs no GPU and no downloads. A second CI job fetches the
weights and one clip and replays real footage: if a change moves the moment an
order fires, it fails.

## Limits

Single camera per process. COCO classes at the trigger stage. A rejection
takes 2 to 5 seconds on a laptop; a confirmed alert takes two looks, about 20
seconds, and longer under load. No dashboard login and no retention
policy yet. The full list, including what has not been tested, is in
[DESIGN.md](DESIGN.md#known-limits).

There is deliberately no face recognition and no emotion, age, gender or
ethnicity inference. See [the privacy position](DESIGN.md#privacy-position).

## Credits

- Detector: [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) (Apache-2.0)
- Sample clips, fetched by `nwm setup --clips` and not redistributed here:
  [Intel IoT DevKit sample-videos](https://github.com/intel-iot-devkit/sample-videos)
  (CC BY 4.0), OpenCV's `vtest.avi`, and
  ["House fire on Jlagran Street, Yogyakarta"](https://commons.wikimedia.org/wiki/File:House_fire_on_Jlagran_Street,_Yogyakarta.webm)
  from Wikimedia Commons (CC BY-SA 4.0)

## Licence

Apache-2.0. See [LICENSE](LICENSE).
