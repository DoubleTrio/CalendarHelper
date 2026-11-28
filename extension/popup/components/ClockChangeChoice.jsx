import CalendarEvents from "../../shared/calendarEvents.js";

// Ordinary events never show this control. Only duplicated wall-clock times
// need a choice; retain an already unambiguous instant from the original event.
export function ClockChangeChoice({ value, side, onChange }) {
    let candidates;
    try { candidates = CalendarEvents.possibleInstants(value[side], value.timeZone); }
    catch { return null; }
    if (candidates.length < 2) return null;
    const formatter = new Intl.DateTimeFormat("en-US", {
        timeZone: value.timeZone, hour: "numeric", minute: "2-digit", hour12: true
    });
    const clock = formatter.format(new Date(candidates[0]));
    const selected = value[`${side}Occurrence`] || (Date.parse(value.original[side].dateTime) === candidates[0] ? "earlier" :
        Date.parse(value.original[side].dateTime) === candidates[1] ? "later" : "");
    return <label className="block space-y-2 rounded-lg bg-amber-50 p-3 text-sm text-amber-900">
        <span>Clocks go back on this date, so {clock} happens twice. Which {side === "start" ? "start" : "end"} time do you mean?</span>
        <select aria-label={`Which ${side} time?`} required value={selected}
            className="w-full rounded-lg border border-amber-300 bg-white px-3 py-2"
            onChange={event => onChange(event.target.value)}>
            <option value="">Choose a time</option>
            <option value="earlier">First {clock} (before clocks go back)</option>
            <option value="later">Second {clock} (after clocks go back)</option>
        </select>
    </label>;
}
