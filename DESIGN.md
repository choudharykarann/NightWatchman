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

## 10. A tracker with a motion model, measured against the one it replaced

Identity matters more here than in most trackers, because dwell timers and
"already alerted" state hang off the track id. A person who gets a new id
behind a pillar restarts the clock and can raise the same alarm twice.

The first version matched boxes by overlap alone, in two passes in the style of
ByteTrack (confident detections first, then leftover tracks may claim weak
ones). It was replaced, not because Kalman filters are standard, but because
`nwm bench` showed where overlap alone loses identity:

| Scenario | Overlap only | With motion model |
|---|---|---|
| Hidden for one second while walking | 2 ids | 1 id |
| Two people cross paths | 3.9 ids, 1.8 swaps | 2 ids, 0 swaps |
| Busy path (`vtest.avi`), same detections | 59 tracks | 32 tracks |

Two details did most of the work:

- **Prediction uses elapsed time, not frame count.** The motion gate skips
  still frames and live sources drop frames under load, so "one step per frame"
  would be wrong most of the time.
- **A contested detection steers nobody.** When two tracks both overlap one
  detection, two objects are being seen as one box. That box is a blend, so it
  keeps a track alive but does not correct either track's velocity. Without
  this the crossing case still swapped ids 1.2 times on average.

*Still true:* there are no appearance features, so two similar people who stop
together and leave in swapped directions can swap ids. And an object moving
more than about half its width per frame never gets a track at all, because
its first two boxes do not overlap and there is no velocity yet to predict
from. The scenarios are synthetic because only there is the true identity
known; the clip row has no ground truth.

## 10b. Tripwires: geometry decides, the model is told so

A crossing is the track's anchor point (feet, for a person) moving from one
side of a line to the other between two frames. Direction comes from the
tracker's velocity estimate, because a single frame-to-frame step is mostly
detector jitter.

A still frame cannot show a path, so the vision model is not asked to confirm
the crossing. For these rules its prompt says the crossing is already
established and asks only about the rest of the order ("wearing a hat"). On
the hallway example it confirmed "going left" for the two people who did and
rejected "wearing a hat" for people without one.

A crossing that happens while the rule may not fire (inside the gap after
another trigger) is held for up to ten seconds instead of being lost.

## 10c. Tamper detection compares a camera with itself

Covered, blurred and moved are detected from contrast, sharpness and a 32x18
layout thumbnail. Each is compared with that camera's own slowly adapting
normal, never with a fixed threshold, which is what lets the same code watch a
bright office and a dark yard. Slow change moves the normal with it. A
condition has to hold for 1.5 to 4 seconds, and after an alarm the current
view becomes the new normal, so one incident is one alarm.

It deliberately uses no model: it is the one check that has to work when the
camera is blind. Measured on the sample clips: no false alarm in 14 minutes,
33 of 33 simulated tamperings caught, 30 labelled correctly.

*Limits:* those clips are short and well lit. The closest call was a car
filling the frame, where the layout match briefly went negative; a vehicle
that parks against the lens for four seconds would be reported as "moved".
Real tampering was simulated, not filmed.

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

## 15. The log is the memory: ask, report, feedback

Every look the model takes leaves a sentence, including the looks that end in
a rejection. Three features are built on that log and none of them re-watches
video.

- **Ask** retrieves events by word match plus the most recent, then has the
  model answer from those lines only. The answer schema restricts cited ids to
  ids that were in the prompt, and anything else is dropped, so an answer can
  always be checked against clips. Log lines are passed as data with an
  instruction to treat them as such; they were written by a model looking at a
  scene, which makes them untrusted.
- **Report** is the same call over one shift, with the counts computed without
  the model so the numbers are never the model's.
- **Feedback** stores the owner's judgement of a verdict. Exported, each
  reviewed event is an eval case carrying the exact rule that ran. This is how
  the eval set is meant to grow: from real mistakes on the owner's own cameras
  instead of from clips chosen by the author.

*Limits:* ask only knows about flagged moments; "was anyone here at all" is
answered by the triggers of whatever orders were running. A feedback case
replays the few seconds around the trigger, so an order needing minutes of
dwell will not trigger again on its own clip. The endpoints that change state
accept JSON only, which a cross-site form cannot send, but there is still no
login.

## 16. Senses: events are plug-ins, and the compiler reads the registry

The detector's vocabulary is fixed at eighty classes of object. Every request
beyond that used to mean one of two things: a patrol order (the vision model
looks every ten seconds whether or not anything happened) or a new `kind` wired
through the schema, the compiler prompt, the engine and the verifier. Tripwires
were added that way and touched six files.

A sense is the third option. It is a class with an `update(view)` method that
returns signals, plus four strings: what it watches for, how owners say it, an
example order, and what to tell the verifier. Three things read the registry
instead of being edited:

- **The compiler.** The list of senses in the prompt, their worked examples
  and the `sense` enum in the JSON schema are all generated. A sense that is
  not installed cannot be named by the model, because it is not in the enum.
- **The watch loop.** It instantiates the senses that the loaded rules name and
  no others, so an unused sense costs nothing per frame.
- **The verifier.** Each sense states what it measured and what fools it, and
  that goes into the prompt, so the model is not asked to re-derive a speed
  from still frames or to trust a colour sensor.

The rule engine does not know what a fall is. It sees a signal with a subject
and applies what it applies to everything: zone, hours, hold time, one check
per subject, cooldown on a confirmed alert. A subject is a track id, or for
something with no track (a flame) a number made from the part of the frame it
is in, so "already checked this" works the same for both.

Choices inside the built-ins that were forced by measurements:

- **`fall` measures how fast the head came down, not only the change of
  shape.** Lying down slowly passes through the same shapes; the first version
  called a 4.5-second lie-down a fall.
- **`fall` reconnects identities.** A tall box and a wide box barely overlap,
  so the tracker often gives a falling person a new id half way down. A lying
  person with no history is matched to a standing track that has just ended
  within a body height of them.
- **`flame` needs a hot core and a centre that stays put.** Colour and flicker
  alone fired on the warehouse clip's orange vests.
- **`running` uses body heights per second and net displacement**, so distance
  from the camera and a jittering box both cancel.

*What did not work:* a fight sense. Share of changed pixels around two people
is high for anyone walking. Optical flow with the pair's median motion removed
was better, but synthetic chaotic motion scored 0.20 to 0.28 body heights per
second and real pairs walking reached 0.29 sustained, so there is no threshold
to set. It needs either pose keypoints or a learned clip classifier, wrapped as
a sense, and footage of real fights to measure it on.

*Limits:* senses assume a fixed camera. `fall` and `running` have not seen a
real positive. `fall` depends on the detector still seeing a person who is
lying down, which is where class detectors are weakest. The compiler's new
prompt has only been exercised with a stand-in model.

## 16b. Unusual: a sense with a memory

Every other order names what to look for. `unusual` does not; it is the part
of a watchman's job that cannot be written as a rule. It was built as a sense,
which is the test of that design: no other file knows it exists.

**The model is a table of counts.** Per camera and per kind of object, over a
12 by 8 grid of the frame: how many tracks came near each cell, how many moved
through it, in which of eight directions; each track's usual top speed in body
heights per second and its longest time standing still; how many tracks were
seen in each hour of the day. A track is counted once per cell however long it
stays, because a hundred seconds of one person is one observation, not a
hundred.

**One question, one unit.** For each thing a live track is doing: what share
of earlier tracks did the same? The estimate is the rule of succession,
`(k + 1) / (n + 2)`. Surprise is its negative logarithm, and a track is
reported when its surprise has held for 1.5 seconds above the alarm level.
Because every reason is a share of past tracks, a place, a direction, a speed
and an hour can be compared directly and the rarest one is the reason given.

**Why not an autoencoder or an isolation forest.** They would need training
data and tuning per camera, give a score nobody can read, and hide the amount
of evidence behind it. Counts say exactly why: "0 of 160 seen before came
here". With too little evidence the formula cannot produce a small share at
all, so the warm-up is a property of the arithmetic, not a setting.

**Calibration against the scene.** A track crosses many cells, so on a varied
scene most tracks do *something* rare. Before a track is learned, the largest
surprise it sustained is recorded against the habits as they stood without it.
The alarm level is the larger of ln(100) and the 99th percentile of those
records. That is the same idea as a conformal threshold: if tomorrow looks
like yesterday, about one track in a hundred is reported, whatever the scene.

**Learning happens when a track leaves,** so nothing is compared with itself,
and every track is learned, reported or not. That is deliberate: it is how the
side door stops being news once people use it. The cost is that something bad
which keeps happening also becomes normal; a standing order is the tool for
things that must always be reported.

**A live watch remembers; a replay does not.** Habits are saved per camera
when a watch ends and restored when it starts. Replays are given no memory, so
replaying a clip twice gives the same triggers.

*Limits.* Simulation supplies the ground truth; real validation needs a camera
left running for days and has not been done. Habits are per grid cell, so a
camera that is moved has to learn again (tamper detection will say it moved,
but nothing resets the habits yet). Identity is the tracker's: a person who
gets a new id half way is learned as two tracks. Hours need three calendar
days before they count, and there is no notion of weekdays.

## 17. The model's answers are recorded

Replays are deterministic up to the model: same frames, same triggers, same
prompts, same image bytes. `RecordedLLM` wraps any backend, hashes the model
name, prompt, schema and images into a key, and appends each new answer to a
JSON-lines file. A later run with the same inputs never reaches the model.

This exists because the eval took 35 minutes on a fanless laptop and every
change to an unrelated part of the system meant paying that again. It also
makes the results reproducible by someone with no GPU and no model: with the
recording committed, `nwm eval --offline` re-derives the table and fails loudly
on any question it has not seen, which is itself a signal that a prompt or a
frame changed.

Failures are never recorded, so an outage cannot be replayed as a verdict. A
replayed verification reports the model's original duration. A changed prompt
or a different model is a different key, so stale answers cannot leak across.

*Limit:* live cameras never repeat a frame, so this helps development, evals
and demos, not a running watch.

## Privacy position

- Runs locally by default. Frames go to a model on the same machine.
- No face recognition, and no inference of emotion, age, gender or ethnicity.
  Those are the features that turn a safety tool into a tracking tool, and the
  science behind emotion-from-CCTV is weak anyway.
- The dashboard binds to `127.0.0.1` unless told otherwise.

## Known limits

Stated plainly, because a reviewer will find them anyway:

- **One camera per process.** No multi-camera scheduling yet.
- **`unusual` has not watched a real camera for days.** Its positives are
  simulated; the sample clips are too short to teach it anything (section 16b).
- **Senses assume a fixed camera**, and `fall` and `running` are tested on
  synthetic positives only. There is no fight sense (section 16).
- **The eval predates the tracker change.** The 29-case results are from the
  `v0.1.0` tag and have not been rerun on the motion-model tracker.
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

1. Several cameras in one process, sharing the detector and one verifier queue
   with a priority order, then a Rust ingest daemon (RTSP decode, motion gate,
   shared-memory ring buffer) if a multi-camera benchmark justifies it.
2. An open-vocabulary detector, so orders are not limited to COCO classes at
   the trigger stage.
3. Results on public datasets (UCF-Crime, RWF-2000, D-Fire), and with them a
   fight sense built on pose keypoints or a clip classifier, and real falls
   and runners to measure `fall` and `running` on.
4. A non-thinking model variant and a model bake-off in the eval.
5. Opt-in face matching against people the owner enrols, and retention rules.
