const inputClass = "w-full min-w-0 rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm";

// Native datetime-local fields follow the OS clock format. Explicit AM/PM
// controls keep the review readable even on devices using a 24-hour clock.
export function EventDateTime({ id, label, value, allDay, onChange }) {
    const [day, clock = "09:00:00"] = value.split("T");
    const [hourText, minutes = "00", seconds = "00"] = clock.split(":");
    const hour24 = Number(hourText);
    const hour12 = hour24 % 12 || 12;
    const period = hour24 >= 12 ? "PM" : "AM";

    function setTime(hour = hour12, minute = minutes, meridiem = period) {
        const hourValue = Number(hour) % 12 + (meridiem === "PM" ? 12 : 0);
        onChange(`${day}T${String(hourValue).padStart(2, "0")}:${minute}:${seconds}`);
    }

    return <fieldset className="min-w-0 space-y-2">
        <legend className="mb-1 text-sm font-medium">{label}</legend>
        <input id={id} aria-label={`${label} date`} required type="date" className={inputClass}
            value={day} onChange={event => onChange(allDay ? event.target.value : `${event.target.value}T${clock}`)} />
        {!allDay && <div className="flex items-center gap-2">
            <select aria-label={`${label} hour`} className={inputClass} value={hour12}
                onChange={event => setTime(event.target.value)}>
                {Array.from({ length: 12 }, (_, index) => index + 1).map(hour => <option key={hour} value={hour}>{hour}</option>)}
            </select>
            <span aria-hidden="true">:</span>
            <select aria-label={`${label} minute`} className={inputClass} value={minutes}
                onChange={event => setTime(hour12, event.target.value)}>
                {Array.from({ length: 60 }, (_, index) => String(index).padStart(2, "0")).map(minute => <option key={minute} value={minute}>{minute}</option>)}
            </select>
            <select aria-label={`${label} AM or PM`} className={inputClass} value={period}
                onChange={event => setTime(hour12, minutes, event.target.value)}>
                <option value="AM">AM</option><option value="PM">PM</option>
            </select>
        </div>}
    </fieldset>;
}
