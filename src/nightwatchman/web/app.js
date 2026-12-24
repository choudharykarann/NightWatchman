// Nightwatchman dashboard. No framework, no build step.
//
// Every string that came from the vision model or an orders file is written
// with textContent, never innerHTML: model output is untrusted input.

const $ = (id) => document.getElementById(id);
const state = { status: "alert", query: "", shown: "", events: new Map() };

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function clock(iso) {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  const sameDay = d.toDateString() === new Date().toDateString();
  const time = d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  return sameDay ? time : `${d.toLocaleDateString([], { day: "numeric", month: "short" })} ${time}`;
}

function headline(event) {
  if (event.status === "unverified") return `Unverified: ${event.trigger}`;
  return event.description || event.trigger;
}

// ---- status, funnel, orders ------------------------------------------------

function renderStatus(s) {
  $("status").classList.toggle("live", s.live);
  $("status-text").textContent = s.live ? `Watching ${s.source}` : "No camera attached";
  $("tally").textContent = `${s.model} · v${s.version}`;
  $("n-confirmed").textContent = s.counts.confirmed + s.counts.unverified || "";
  $("n-rejected").textContent = s.counts.rejected || "";

  const live = $("live");
  if (s.live && live.hidden) {
    live.src = "/live.mjpg";
    live.hidden = false;
    $("no-live").hidden = true;
  } else if (!s.live && !live.hidden) {
    live.removeAttribute("src");
    live.hidden = true;
    $("no-live").hidden = false;
  }

  const funnel = $("funnel");
  funnel.hidden = !s.stats;
  if (s.stats) {
    const stages = [
      ["", s.stats.frames, "frames watched"],
      ["", s.stats.detector_runs, "needed the detector"],
      ["model", s.stats.model_calls, "shown to the vision model"],
      ["alert", s.stats.confirmed + s.stats.unverified, "became alerts"],
    ];
    funnel.replaceChildren(
      ...stages.map(([cls, n, label]) => {
        const box = el("div", `stage ${cls}`);
        box.append(el("b", "", n.toLocaleString()), el("span", "", label));
        return box;
      }),
    );
  }
}

function renderOrders(rules) {
  const key = JSON.stringify(rules);
  if (renderOrders.last === key) return;
  renderOrders.last = key;
  if (!rules.length) {
    $("orders").replaceChildren(el("li", "empty", "No orders file loaded."));
    return;
  }
  $("orders").replaceChildren(
    ...rules.map((r) => {
      const item = el("li", "order");
      item.append(el("div", "order-text", r.text));
      const chips = el("div", "chips");
      const facts = [r.kind];
      if (r.kind === "patrol") facts.push(`look every ${r.patrol_every_s}s`);
      else if (r.kind === "sense") {
        facts.push(`${r.sense} sensor`);
        if (r.min_seconds) facts.push(`for ${r.min_seconds}s`);
      } else if (r.kind === "crossing") {
        facts.push(r.objects.join(" / "));
        facts.push(`line: ${r.line}` + (r.direction === "any" ? "" : ` → ${r.direction}`));
      } else {
        facts.push((r.min_count > 1 ? `${r.min_count}+ ` : "") + r.objects.join(" / "));
        facts.push(`for ${r.min_seconds}s`);
      }
      if (r.zone) facts.push(`zone: ${r.zone}`);
      if (r.hours) facts.push(`${r.hours.start.slice(0, 5)}–${r.hours.end.slice(0, 5)}`);
      chips.append(...facts.map((f) => el("span", "chip", f)));
      item.append(chips, el("div", "order-q", r.question));
      return item;
    }),
  );
}

// ---- event feed ------------------------------------------------------------

function card(event) {
  const button = el("button", `card ${event.status}`);
  button.type = "button";
  if (event.thumb) {
    const img = el("img");
    img.src = `/media/${event.thumb}`;
    img.alt = "";
    img.loading = "lazy";
    button.append(img);
  } else {
    button.append(el("div", "no-thumb"));
  }
  const body = el("div");
  const meta = el("div", "meta");
  const when = el("time", "", clock(event.at));
  when.dateTime = event.at;
  meta.append(el("span", `badge ${event.status}`, event.status), when, el("span", "src", event.source));
  body.append(meta, el("p", "said", headline(event)));
  const why = event.status === "rejected" ? event.reason : event.order_text;
  body.append(el("p", "why", why));
  button.append(body);
  button.addEventListener("click", () => openDetail(event.id));
  const item = el("li");
  item.append(button);
  return item;
}

// The owner's judgement of a verdict. Reviewed events become regression cases
// (`nwm feedback`), so every correction makes the next change safer.
function feedbackRow(event) {
  const row = el("div", "feedback");
  row.append(el("span", "", "Was this the right call?"));
  const buttons = { right: el("button", "", "Right"), wrong: el("button", "", "Wrong") };
  const note = el("span", "feedback-note");
  const paint = () => {
    for (const [verdict, button] of Object.entries(buttons)) {
      button.setAttribute("aria-pressed", String(event.feedback === verdict));
    }
    note.textContent = event.feedback ? "Saved. It becomes a test case with `nwm feedback`." : "";
  };
  for (const [verdict, button] of Object.entries(buttons)) {
    button.type = "button";
    button.addEventListener("click", async () => {
      const next = event.feedback === verdict ? null : verdict;
      const response = await fetch(`/api/events/${event.id}/feedback`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ verdict: next }),
      });
      if (response.ok) {
        event.feedback = next;
        paint();
      }
    });
    row.append(button);
  }
  row.append(note);
  paint();
  return row;
}

async function refreshFeed() {
  const params = new URLSearchParams({ limit: "150" });
  if (state.status) params.set("status", state.status);
  if (state.query) params.set("q", state.query);
  let events;
  try {
    events = await (await fetch(`/api/events?${params}`)).json();
  } catch {
    return;
  }
  const signature = JSON.stringify(events.map((e) => [e.id, e.clip]));
  if (signature === state.shown) return;
  state.shown = signature;
  state.events = new Map(events.map((e) => [e.id, e]));
  $("feed").replaceChildren(...events.map(card));
  const empty = $("feed-empty");
  empty.hidden = events.length > 0;
  if (!events.length) {
    empty.textContent = state.query
      ? `Nothing matches "${state.query}".`
      : state.status === "rejected"
        ? "No rejected alarms yet. Triggers the vision model says no to appear here, with its reason."
        : "Nothing to report. Alerts appear here the moment an order is violated.";
  }
}

function openDetail(id) {
  const event = state.events.get(id);
  if (!event) return;
  const body = $("detail-body");
  const nodes = [];
  if (event.clip) {
    const video = el("video");
    video.src = `/media/${event.clip}`;
    video.controls = true;
    video.autoplay = true;
    video.loop = true;
    video.muted = true;
    video.playsInline = true;
    nodes.push(video);
  } else if (event.thumb) {
    const img = el("img");
    img.src = `/media/${event.thumb}`;
    img.alt = "Frame at the moment of the trigger";
    nodes.push(img);
  }
  const text = el("div", "detail-text");
  const meta = el("div", "meta");
  meta.append(el("span", `badge ${event.status}`, event.status), el("time", "", clock(event.at)));
  text.append(meta, el("p", "said", headline(event)));
  const facts = el("dl", "facts");
  const rows = [
    ["Order", event.order_text],
    ["Detector saw", event.trigger],
    ["Verifier's reason", event.reason || "—"],
    ["Confidence", event.status === "unverified" ? "—" : `${Math.round(event.confidence * 100)}%`],
    ["Checked by", event.model ? `${event.model} in ${(event.verify_ms / 1000).toFixed(1)}s` : "—"],
    ["Second look", { agreed: "Confirmed again on a close-up", overturned: "Overturned the first verdict" }[event.second_look] || "Not needed"],
    ["Camera", event.source],
  ];
  for (const [k, v] of rows) facts.append(el("dt", "", k), el("dd", "", v));
  text.append(facts);
  if (event.kind !== "tamper") text.append(feedbackRow(event));
  nodes.push(text);
  body.replaceChildren(...nodes);
  $("detail").showModal();
}

$("detail").addEventListener("close", () => $("detail-body").replaceChildren());
$("detail").addEventListener("click", (e) => {
  if (e.target === $("detail")) $("detail").close();
});

// ---- wiring ----------------------------------------------------------------

for (const tab of document.querySelectorAll(".tab")) {
  tab.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t === tab));
    state.status = tab.dataset.status;
    state.shown = "";
    refreshFeed();
  });
}

let typing;
$("search").addEventListener("input", (e) => {
  clearTimeout(typing);
  typing = setTimeout(() => {
    state.query = e.target.value.trim();
    state.shown = "";
    refreshFeed();
  }, 200);
});

// Ask the watchman: answered by the server from the event log. The answer and
// everything in it is model output, so it only ever goes in as text.
$("ask").addEventListener("submit", async (e) => {
  e.preventDefault();
  const question = $("ask-input").value.trim();
  if (question.length < 3) return;
  const out = $("ask-answer");
  out.hidden = false;
  out.textContent = "Checking the log…";
  $("ask-events").replaceChildren();
  try {
    const response = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "no answer");
    out.textContent = data.answer;
    $("ask-events").replaceChildren(
      ...data.events.map((event) => {
        state.events.set(event.id, event);
        const button = el("button", "", `${clock(event.at)}  ${headline(event)}`);
        button.type = "button";
        button.addEventListener("click", () => openDetail(event.id));
        const item = el("li");
        item.append(button);
        return item;
      }),
    );
  } catch (err) {
    out.textContent = `Could not answer: ${err.message}`;
  }
});

async function refreshStatus() {
  try {
    const s = await (await fetch("/api/status")).json();
    renderStatus(s);
    renderOrders(s.rules);
  } catch {
    $("status").classList.remove("live");
    $("status-text").textContent = "Server unreachable";
  }
}

async function tick() {
  await Promise.all([refreshStatus(), refreshFeed()]);
  setTimeout(tick, 2000);
}
tick();
