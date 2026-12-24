# Security

## Reporting a vulnerability

Please use GitHub's private reporting: the **Security** tab of this
repository, then **Report a vulnerability**. Do not open a public issue for
something that could expose someone's cameras.

## What to know before you deploy it

- **The dashboard has no login.** It binds to `127.0.0.1` by default. Do not
  expose it to a network you do not control; put it behind a reverse proxy
  with authentication if you need remote access.
- **Camera credentials** in an RTSP URL are passed on the command line and are
  visible to other users of the same machine.
- **Secrets** (Telegram token, webhook URL, API key) are read from `.env`,
  which is git-ignored. The Telegram notifier never logs its URL.
- **Text in the scene is untrusted input.** A sign held up to the camera can
  try to talk the vision model into a verdict. The model's output is
  schema-constrained and validated, and it can only confirm or reject a
  trigger, but a rejection it was talked into is still a missed alert.
- **Plug-in senses run with full privileges.** A package that registers a
  sense through the `nightwatchman.senses` entry point is imported at start-up.
  Install only ones you trust.
- **Stored footage has no retention policy yet.** Clips and thumbnails stay in
  the data directory until you delete them.
