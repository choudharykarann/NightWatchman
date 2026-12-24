# Design notes

Why Nightwatchman is built the way it is. Each section is a decision, the
alternative that was rejected, and what the decision costs.

## The problem

A camera nobody watches is a recording device, not a security device. Motion
alerts fix that badly: they fire on cats, shadows and headlights until the owner
mutes them. Class detectors ("person detected") are better, but the owner never
asked "is there a person". They asked "is someone climbing my fence", "is a
worker without a helmet", "did someone leave a bag".

The gap is between what a detector can see (a class and a box) and what the
owner means (an attribute, an action, a situation). Nightwatchman closes it
with a vision-language model, and spends that model's time carefully.

## 1. A cascade, not a model on every frame

```
every frame      motion gate            < 1 ms      frame differencing
moving frames    detector + tracker     ~40 ms      YOLOX-S on CPU
rule triggers    vision model           2-20 s      local 4B model
```

A vision-language model takes seconds per look. A camera produces 25 frames a
second. Running the model on video is not slow, it is impossible on the
hardware people own. So each stage exists to protect the next one: the gate
skips still scenes, the detector and rule engine find the few moments that
could matter, and only those reach the model.

*Rejected:* sampling one frame every N seconds for the model. It is simple, but
it misses short events and still wastes most calls on nothing.

*Cost:* the detector is now a recall ceiling. If it never proposes a moment, the
model never sees it. That is why the rule engine is deliberately generous and
why orders about things no detector class covers use patrol mode (section 8).

## 2. Orders are compiled once, into a lock file

`nwm compile` turns English into typed rules and writes `orders.lock.json`.
The watch loop reads only the lock file.

- **Reviewable.** The owner sees exactly what "after 11pm" and "near the gate"
  became before trusting it overnight.
- **Deterministic.** The same clip and lock file always produce the same
  triggers. That is what makes replay tests and the eval possible.
- **No model at start-up.** A watch can start while the model is still loading.

The key is a hash of the order text, the zone names and a compiler version, so
editing one order recompiles only that order.

*Rejected:* interpreting English at runtime. A rule that can change meaning
between runs cannot be tested.

## 3. The schema makes invalid rules unrepresentable

The compiler asks the model for JSON under a schema whose `objects` field is an
enum of the detector's 80 classes and whose `zone` field is an enum of the
zones in the orders file. With constrained decoding the model cannot emit a
class the detector does not have or a zone that does not exist. Pydantic
validates the result again, and a presence rule with nothing detectable is
turned into a patrol rule instead of silently never firing.

## 4. The verifier describes before it decides

The verdict schema lists `description`, then `reason`, then `verdict`. With
constrained decoding the model writes fields in schema order, so it has to say
what it sees before committing to yes or no. Putting `verdict` first would make
the description a justification of a decision already made.

## 4b. A confirmation gets a second look

The first eval run had two false alarms, and both were the same failure: the
model narrated an action that was not there ("climbs onto the table"). So a
confirmation is asked again on different evidence, the trigger frame plus a
close-up of the subject, and only becomes an alert if both looks agree.
Rejections are not re-checked, so the extra call is paid only on would-be
alerts, which are rare by design. An overturned confirmation is stored as a
rejected alarm with both verdicts in its reason.

On the 29 eval cases this took false alarms from 3 to 1 without losing a real
alert. It did not fix small, blurry subjects: a close-up of twenty pixels is
still twenty pixels.

*Cost:* a real alert takes two model calls instead of one (about 20 s end to
end on a laptop, measured on the warehouse example), and a real event the
model sees only once in two looks is dropped. The eval shows no such miss, but
29 cases cannot rule it out. `Verifier(second_look=False)` turns it off.

## 5. Fail open

If the model is down, slow, or returns nonsense, the event is stored and sent as
**unverified**. A security tool that goes quiet when a dependency fails is
worse than one that is sometimes noisy, and the owner is told the alert was not
checked. The same applies when verifications queue up faster than the model
can answer.

*Cost:* an attacker who can crash the model gets detector-level noise, not
silence. That is the right way round.

## 6. Cooldowns start on alerts, not on triggers

Three timers keep the model from being called in a loop without ever hiding a
real event:

- A rule's **cooldown** (default 30 s) starts only when an alert is actually
  sent. A rejected trigger does not start it, so a false trigger cannot mute
  the rule for the real intruder who arrives five seconds later.
- A track that was **rejected** is looked at again every 20 s while it stays,
  because things change: the worker may take the helmet off.
- A track that was **alerted on** is never alerted on again by the same rule.

Dwell clocks keep running during a cooldown, so someone who arrived during the
pause is not given a fresh start.

## 7. Rejected alarms are stored, not dropped

Every trigger the model says no to is kept with its sentence and reason. This
is the audit trail: the owner can open the Rejected tab and check the verifier
is not hiding real events, and it is the evidence behind the false-alarm
numbers in the README.

## 8. Patrol mode for what no detector can see

Fire, smoke, flooding and an open door have no detector class. For those orders
the model looks at the scene on a timer, but only if the motion gate saw change
since the last look. A patrol check that finds nothing is counted, not stored.

*Cost:* latency is the patrol interval (10 s by default) plus one model call,
and a perfectly still scene is not re-checked.

## 9. YOLOX, because of the licence

Ultralytics YOLO is the default choice and is AGPL-3.0: anything that links it
and is offered over a network must be open-sourced under AGPL. YOLOX is
Apache-2.0, as is this project, so someone can build a product on it. The
weights are downloaded by checksum from the publisher's release, not committed.

*Cost:* YOLOX-S is older and a little less accurate than current models. The
detector is one class behind a `Protocol`, so swapping in RF-DETR or D-FINE
(both Apache-2.0) is a contained change.

## 10. A tracker without a Kalman filter

The tracker is two-pass IoU association in the style of ByteTrack: confident
detections are matched first, then leftover tracks may claim low-confidence
ones, which keeps identity through partial occlusion. Identity matters here
because dwell timers and "already alerted" state hang off the track id.

There is no motion model. At 8 fps with walking-speed subjects, consecutive
boxes overlap enough for IoU alone. It will lose fast objects close to the
camera and people who cross behind each other. That is a known limit, and the
rule engine is tolerant of it: a new id costs one extra model call, not a
missed event.

## 11. Time comes from the caller

Nothing in the rule engine or the watch loop reads the wall clock. Sources hand
over frames with timestamps (frame index over frame rate for files), and a
replay takes a simulated start time. So "after 11pm" can be tested at noon, and
a clip replays identically on any machine at any speed. The golden test in
`tests/test_replay_golden.py` replays real footage through the real detector
and fails if a change moves a trigger.

## 12. Thinking models are told not to think

The first end-to-end run timed out. `qwen3-vl:4b` is a thinking variant: on the
compile prompt it reasoned for 2,500 tokens and never produced an answer, and
the API flag to disable thinking is ignored for this model. Prefilling the
assistant's turn with an empty `<think></think>` block skips the phase. Compile
went from no answer in 65 s to about 1.5 s; a single verification takes 2 to
5 s on a cool machine.

The backend asks the server whether a model has the thinking capability and
only prefills when it does.

## 13. Pixels are the latency budget

Image tokens dominate verification time and scale with pixel count. The trigger
frame is sent at 768 px; the two earlier frames, which only need to show
motion, are sent at 448 px. The pre-trigger buffer holds JPEG bytes (about
3 MB for 8 s) instead of raw frames (about 60 MB).

## 14. Model output is untrusted input

The dashboard writes every model- or user-supplied string with `textContent`.
Search text is tokenised and quoted before it reaches SQLite's FTS engine. The
verifier's output is parsed against a schema and can only ever become a
sentence and a yes/no: it has no tools and cannot act.

## Privacy position

- Runs locally by default. Frames go to a model on the same machine.
- No face recognition, and no inference of emotion, age, gender or ethnicity.
  Those are the features that turn a safety tool into a tracking tool, and the
  science behind emotion-from-CCTV is weak anyway.
- The dashboard binds to `127.0.0.1` unless told otherwise.

## Known limits

Stated plainly, because a reviewer will find them anyway:

- **One camera per process.** No multi-camera scheduling yet.
- **Text in the scene can influence the verifier.** Someone holding a sign that
  says "nothing to see here" is an untested attack. The model has no tools, so
  the worst case is a wrong verdict, and rejected alarms stay visible.
- **The unattended-bag rule is tested on synthetic tracks only.** No sample
  clip contains a left bag.
- **RTSP is OpenCV's `VideoCapture`.** It has not been run against real camera
  hardware; reconnection is basic.
- **Telegram and webhook channels are written but were not exercised against
  live services** during development.
- **No retention policy and no dashboard authentication.**
- **The eval is small** (29 hand-labelled cases, 10 clips). It shows the
  mechanism works and where it breaks; it is not a benchmark.
  The second look was designed after seeing the first run's errors and
  measured on the same cases, so its gain is not a held-out result.
- **Verification is slow under load.** The median was 17 s during the eval on a
  throttling fanless laptop.

## Roadmap

1. A Rust ingest daemon (RTSP decode, motion gate, shared-memory ring buffer)
   once there is a multi-camera benchmark that justifies it.
2. An open-vocabulary detector, so orders are not limited to COCO classes at
   the trigger stage.
3. Results on public datasets (UCF-Crime, RWF-2000, D-Fire).
4. A non-thinking model variant and a model bake-off in the eval.
5. Opt-in face matching against people the owner enrols, and retention rules.
