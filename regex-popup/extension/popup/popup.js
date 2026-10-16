const API = "http://localhost:8000";
const $ = (id) => document.getElementById(id);
const pad = (n) => String(n).padStart(2, "0");

const toLocalIso = (d) =>
  `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}` +
  `T${pad(d.getHours())}:${pad(d.getMinutes())}:00`;

function setStatus(message, kind = "") {
  const el = $("status");
  el.textContent = message;
  el.dataset.kind = kind;
}

async function createDraft() {
  const text = $("input").value.trim();
  if (!text) return setStatus("Type or paste an event first.", "error");
  setStatus("Reading…");
  try {
    const res = await fetch(`${API}/parse-text`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text,
        now: toLocalIso(new Date()),
        prefer_evening: $("flyer").checked,
      }),
    });
    if (!res.ok) throw new Error(`server returned ${res.status}`);
    renderDraft(await res.json());
    setStatus("");
  } catch (err) {
    setStatus(`Can't reach the helper at ${API}. Is the backend running? (${err.message})`, "error");
  }
}

function renderDraft(d) {
  $("title").value = d.title || "";
  $("date").value = d.start ? d.start.slice(0, 10) : "";
  $("allDay").checked = d.all_day;
  $("startTime").value = d.start && !d.all_day ? d.start.slice(11, 16) : "";
  $("endTime").value = d.end && !d.all_day ? d.end.slice(11, 16) : "";
  $("location").value = d.location || "";
  $("recurrence").value = d.recurrence || "";
  syncAllDay();

  document.querySelectorAll(".field").forEach((f) => f.classList.remove("ask", "note"));
  const list = $("flags");
  list.replaceChildren();
  for (const flag of d.flags) {
    const li = document.createElement("li");
    li.className = flag.severity;
    li.textContent = flag.message + (flag.assumed ? ` Using ${flag.assumed}.` : "");
    list.append(li);
    document.querySelectorAll(`.field[data-field="${flag.field}"]`).forEach((f) => {
      if (flag.severity === "ask") f.classList.add("ask");
      else if (!f.classList.contains("ask")) f.classList.add("note");
    });
  }
  $("draft").hidden = false;
}

function syncAllDay() {
  const off = $("allDay").checked;
  $("startTime").disabled = off;
  $("endTime").disabled = off;
}

function collect() {
  const date = $("date").value;
  if (!date) {
    setStatus("Pick a date first.", "error");
    return null;
  }
  const allDay = $("allDay").checked;
  const start = `${date}T${allDay ? "00:00" : $("startTime").value || "09:00"}:00`;
  const endTime = $("endTime").value;
  return {
    title: $("title").value.trim() || "New event",
    start,
    end: !allDay && endTime ? `${date}T${endTime}:00` : null,
    all_day: allDay,
    location: $("location").value.trim() || null,
    description: $("input").value.trim() || null,
    recurrence: $("recurrence").value.trim() || null,
  };
}

async function downloadIcs() {
  const ev = collect();
  if (!ev) return;
  try {
    const res = await fetch(`${API}/export/ics`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(ev),
    });
    if (!res.ok) throw new Error(`server returned ${res.status}`);
    const url = URL.createObjectURL(await res.blob());
    const a = document.createElement("a");
    a.href = url;
    a.download = `${ev.title.toLowerCase().replace(/[^a-z0-9]+/g, "-") || "event"}.ics`;
    a.click();
    URL.revokeObjectURL(url);
    setStatus("Downloaded.");
  } catch (err) {
    setStatus(`Couldn't create the .ics file (${err.message}).`, "error");
  }
}

const compact = (iso) => iso.replace(/[-:]/g, "");

function openGoogleCalendar() {
  const ev = collect();
  if (!ev) return;
  let dates;
  if (ev.all_day) {
    const [y, m, d] = ev.start.slice(0, 10).split("-").map(Number);
    const next = new Date(y, m - 1, d + 1);
    dates = `${compact(ev.start.slice(0, 10))}/${next.getFullYear()}${pad(next.getMonth() + 1)}${pad(next.getDate())}`;
  } else {
    const end = ev.end || toLocalIso(new Date(new Date(ev.start).getTime() + 3600_000));
    dates = `${compact(ev.start)}/${compact(end)}`;
  }
  const params = new URLSearchParams({ action: "TEMPLATE", text: ev.title, dates });
  if (ev.location) params.set("location", ev.location);
  if (ev.description) params.set("details", ev.description);
  if (ev.recurrence) params.set("recur", `RRULE:${ev.recurrence}`);
  window.open(`https://calendar.google.com/calendar/render?${params}`, "_blank");
}

// Pasting an image sends it to /parse-image, which is not built yet (501).
document.addEventListener("paste", async (e) => {
  const item = [...(e.clipboardData?.items || [])].find((i) => i.type.startsWith("image/"));
  if (!item) return;
  e.preventDefault();
  setStatus("Reading flyer…");
  try {
    const res = await fetch(`${API}/parse-image`, {
      method: "POST",
      headers: { "Content-Type": item.type },
      body: item.getAsFile(),
    });
    if (res.status === 501) {
      return setStatus("Flyer reading isn't built yet. Paste the flyer's text for now.", "error");
    }
    if (!res.ok) throw new Error(`server returned ${res.status}`);
    renderDraft(await res.json());
    setStatus("");
  } catch (err) {
    setStatus(`Couldn't read the flyer (${err.message}).`, "error");
  }
});

$("parse").addEventListener("click", createDraft);
$("allDay").addEventListener("change", syncAllDay);
$("ics").addEventListener("click", downloadIcs);
$("gcal").addEventListener("click", openGoogleCalendar);
