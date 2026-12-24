# Contributing

Thanks for looking. Bug reports, new senses, eval cases and documentation
fixes are all welcome.

## Set up

```bash
uv sync                    # Python 3.11 to 3.13, dependencies and dev tools
uv run pytest              # unit tests: no model, no weights, a few seconds
```

Tests that replay real footage need the detector weights and the sample
clips, and skip themselves without them:

```bash
uv run nwm setup --clips
uv run pytest -m assets
```

Nothing in the test suite calls a vision model. If you need one for manual
checks, `nwm replay` records every answer and replays it on the next run, and
`nwm eval --offline` never calls the model at all.

## Before you open a pull request

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest
```

CI runs the same four. Commit messages follow
[Conventional Commits](https://www.conventionalcommits.org): `feat:`, `fix:`,
`docs:`, `test:`, `refactor:`, `chore:`.

## What makes a change easy to accept

- **A test that fails without it.** Timing comes from the caller everywhere,
  so rules, senses and the tracker can be tested without video.
- **Numbers you measured.** If a change claims to reduce false alarms or model
  calls, say on which clips and how you counted. Eval labels are written
  before a run and not edited afterwards.
- **Limits written down.** DESIGN.md ends most sections with what was not
  tested or does not work. Keep doing that.

## Adding a sense

A sense is one class in `src/nightwatchman/senses/`. The README has a complete
example. Registering it is enough for the compiler, the watch loop and the
verifier to pick it up; if you find yourself editing any of those, the plug-in
contract is missing something, and that is worth an issue of its own.

A new sense needs: synthetic positives and negatives as unit tests, and a
check that it stays quiet on the sample clips (see
`test_every_sense_stays_quiet_on_people_walking_and_working`).

## What will not be merged

Face recognition, and inference of emotion, age, gender or ethnicity. See the
privacy position in DESIGN.md.
