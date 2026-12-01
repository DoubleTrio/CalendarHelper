function eventWhen(form) {
    const date = new Date(form.start.slice(0, 10) + "T00:00:00Z");
    if (!Number.isFinite(date.getTime())) return "Choose a date";
    const day = new Intl.DateTimeFormat("en-US", {
        weekday: "short", month: "short", day: "numeric", timeZone: "UTC"
    }).format(date);
    if (form.allDay) return `${day} · All day`;
    const instant = new Date(form.start + "Z");
    if (!Number.isFinite(instant.getTime())) return day;
    const time = new Intl.DateTimeFormat("en-US", {
        hour: "numeric", minute: "2-digit", hour12: true, timeZone: "UTC"
    }).format(instant);
    return `${day} · ${time}`;
}

export function EventList({ forms, selected, onSelect, disabled }) {
    return <nav aria-label="Detected events" className="min-w-0 border-b border-slate-200 bg-slate-50/60 lg:border-r lg:border-b-0">
        <p className="px-5 pt-5 pb-3 text-xs font-semibold tracking-wide text-slate-500 uppercase">Detected events</p>
        <ul className="max-h-64 overflow-y-auto pb-3 lg:max-h-none">
            {forms.map((form, index) => <li key={index}>
                <button type="button" disabled={disabled} aria-current={selected === index ? "true" : undefined}
                    onClick={() => onSelect(index)}
                    className={`w-full min-w-0 border-l-4 px-5 py-4 text-left transition-colors disabled:opacity-60 ${selected === index
                        ? "border-blue-600 bg-blue-50" : "border-transparent hover:bg-slate-100"}`}>
                    <span className="block break-words text-sm font-semibold text-slate-900">{form.summary.trim() || "Untitled event"}</span>
                    <span className="mt-1 block text-xs text-slate-500">{eventWhen(form)}</span>
                </button>
            </li>)}
        </ul>
    </nav>;
}
