import { changeAllDay, changeEventField, getDateNotice } from "../utils/eventForms.js";
import { EventDateTime } from "./EventDateTime.jsx";
import { RecurrenceEditor } from "./RecurrenceEditor.jsx";
import { ClockChangeChoice } from "./ClockChangeChoice.jsx";
import { TimeZoneSelect } from "./TimeZoneSelect.jsx";

const fieldClass = "mt-1 w-full min-w-0 rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm";

// All source/model strings are ordinary React text or input values, never HTML.
export function EventEditor({ value, onChange, index, referenceTime }) {
    const set = (key, next) => onChange(changeEventField(value, key, next));
    const prefix = `event-${index}`;
    const dateNotice = getDateNotice(value, referenceTime);
    return <fieldset className="min-w-0 space-y-4">
        <legend className="mb-4 font-semibold">Event {index + 1} details</legend>
        <label className="block text-sm font-medium" htmlFor={`${prefix}-title`}>Title (optional)
            <input id={`${prefix}-title`} maxLength={200} className={fieldClass}
                value={value.summary} onChange={event => set("summary", event.target.value)} />
        </label>
        <label className="flex items-center gap-2 text-sm">
            <input type="checkbox" checked={value.allDay} onChange={event => onChange(changeAllDay(value, event.target.checked))} /> All day
        </label>
        <div className="grid min-w-0 gap-4 sm:grid-cols-2">
            {["start", "end"].map(side => <EventDateTime key={side} id={`${prefix}-${side}`}
                label={side === "start" ? "Starts" : value.allDay ? "Last day (included)" : "Ends"}
                value={value[side]} allDay={value.allDay} onChange={next => set(side, next)} />)}
        </div>
        {dateNotice && <p role="note" className="rounded-lg border border-amber-200 bg-amber-50 p-3 text-sm text-amber-900">{dateNotice}</p>}
        {!value.allDay && <>
            <TimeZoneSelect id={`${prefix}-zone`} value={value.timeZone} date={value.start}
                onChange={next => set("timeZone", next)} />
            {["start", "end"].map(side => <ClockChangeChoice key={side} side={side} value={value}
                onChange={next => set(`${side}Occurrence`, next)} />)}
        </>}
        <label className="block text-sm font-medium" htmlFor={`${prefix}-location`}>Location (optional)
            <input id={`${prefix}-location`} maxLength={500} className={fieldClass} value={value.location} onChange={event => set("location", event.target.value)} />
        </label>
        <label className="block text-sm font-medium" htmlFor={`${prefix}-description`}>Description (optional)
            <textarea id={`${prefix}-description`} rows={3} maxLength={5000} className={fieldClass} value={value.description}
                placeholder="Add notes for this event" onChange={event => set("description", event.target.value)} />
        </label>
        <RecurrenceEditor id={prefix} value={value} onChange={onChange} />
        <div className="space-y-2">
            <p className="text-sm font-medium">Notifications</p>
            {!value.reminders.length && <p className="text-xs text-slate-500">No notifications.</p>}
            {value.reminders.map((item, reminderIndex) => <div key={reminderIndex} className="flex flex-wrap items-center gap-2 text-sm">
                <select aria-label={`Event ${index + 1} notification ${reminderIndex + 1} method`} className="rounded border border-slate-300 p-2" value={item.method}
                    onChange={event => set("reminders", value.reminders.map((row, i) => i === reminderIndex ? { ...row, method: event.target.value } : row))}>
                    <option value="popup">Notification</option><option value="email">Email reminder</option>
                </select>
                <input aria-label={`Event ${index + 1} notification ${reminderIndex + 1} minutes`} className="w-24 rounded border border-slate-300 p-2" type="number" min="0" max="40320" step="1" required
                    value={item.minutes} onChange={event => set("reminders", value.reminders.map((row, i) => i === reminderIndex ? { ...row, minutes: event.target.value === "" ? "" : Number(event.target.value) } : row))} />
                <span>minutes before</span>
                <button type="button" className="underline" onClick={() => set("reminders", value.reminders.filter((_, i) => i !== reminderIndex))}>Remove</button>
            </div>)}
            {value.reminders.length < 5 && <button type="button" className="text-sm text-blue-700 underline" onClick={() => set("reminders", [...value.reminders, { method: "popup", minutes: 30 }])}>Add notification</button>}
        </div>
    </fieldset>;
}
