# Changelog

## 0.4.0 (2026-12-25)

- `unusual` sense: learns what is normal on a camera (place, direction, speed,
  standing time, hour) and reports what fewer than about 1 in 100 earlier
  tracks did, with the reason in words.
- `nwm habits` shows and draws what was learned.
- A live watch keeps what a sense has learned between runs.

## 0.3.0 (2026-12-25)

- Senses: plug-in detectors for events. `fall`, `flame` and `running` built
  in; the orders compiler builds its prompt and schema from the registry.
- Model answers are recorded and replayed; `nwm eval --offline`.
- `nwm senses` lists what is installed.

## 0.2.0 (2026-12-25)

- Tracker with a Kalman motion model, and `nwm bench` to measure it.
- Tripwire orders with direction.
- Camera tamper detection (covered, blurred, moved).
- Feedback on alerts, exported as eval cases with `nwm feedback`.
- `nwm ask` and `nwm report` answer from the event log.
- `nwm replay --render` writes an annotated video.

## 0.1.0 (2026-12-25)

- Orders in plain English, compiled once to typed rules in a lock file.
- Cascade: motion gate, YOLOX detector, tracker, rule engine, vision-model
  verifier with a second look, alerts with clips.
- Patrol orders, SQLite event store, dashboard, deterministic replay.
- Eval on 29 hand-labelled cases; results in `evals/results/`.
