import { useMemo, useState } from "react";

function zoneLabel(zone, date) {
    try {
        const parts = new Intl.DateTimeFormat("en-US", {
            timeZone: zone, timeZoneName: "shortOffset"
        }).formatToParts(date);
        const offset = parts.find(part => part.type === "timeZoneName").value;
        return `(${offset}) ${zone.replaceAll("_", " ").replaceAll("/", " / ")}`;
    } catch { return zone; }
}

export function TimeZoneSelect({ id, value, date, onChange }) {
    const [open, setOpen] = useState(false);
    const [search, setSearch] = useState("");
    const options = useMemo(() => {
        const instant = new Date(`${date.slice(0, 10)}T12:00:00Z`);
        const zones = [...new Set([value, "UTC", ...Intl.supportedValuesOf("timeZone")])];
        return zones.map(zone => ({ zone, label: zoneLabel(zone, instant) }));
    }, [value, date]);
    const matches = options.filter(option => option.label.toLowerCase().includes(search.toLowerCase().trim()));
    const selected = options.find(option => option.zone === value);
    return <div className="relative text-sm" onKeyDown={event => {
        if (event.key === "Escape") { setOpen(false); document.getElementById(id)?.focus(); }
    }}>
        <label id={`${id}-label`} className="block font-medium">Timezone</label>
        <button id={id} type="button" aria-labelledby={`${id}-label ${id}-value`}
            aria-expanded={open} aria-controls={`${id}-options`}
            className="mt-1 flex w-full items-center justify-between gap-2 rounded-lg border border-slate-300 bg-white px-3 py-2 text-left"
            onClick={() => { setOpen(!open); setSearch(""); }}>
            <span id={`${id}-value`}>{selected?.label || value}</span><span aria-hidden="true">▾</span>
        </button>
        {open && <div className="mt-1 space-y-2 rounded-lg border border-slate-300 bg-white p-3 shadow-lg">
            <input autoFocus type="search" aria-label="Search timezones" placeholder="Search city, region, or UTC offset"
                className="w-full rounded border border-slate-300 px-3 py-2" value={search}
                onChange={event => setSearch(event.target.value)} />
            {matches.length ? <select id={`${id}-options`} aria-label="Matching timezones" size={Math.min(8, Math.max(2, matches.length))}
                className="w-full rounded border border-slate-200 bg-white p-1" value={value}
                onChange={event => { onChange(event.target.value); setOpen(false); document.getElementById(id)?.focus(); }}>
                {matches.map(option => <option key={option.zone} value={option.zone} className="p-2">{option.label}</option>)}
            </select> : <p role="status" className="p-2 text-slate-500">No matching timezones</p>}
        </div>}
    </div>;
}
