import { chooseRepeat, repeatSummary, startPattern, WEEKDAYS } from "../utils/recurrence.js";

const fieldClass = "mt-1 w-full min-w-0 rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm";

export function RecurrenceEditor({ value, onChange, id }) {
    let pattern;
    try { pattern = startPattern(value); }
    catch { return <p className="text-sm text-slate-500">Choose a valid start date to set repeat options.</p>; }
    const repeat = value.repeat;
    const set = changes => onChange({ ...value, repeat: { ...repeat, ...changes, dirty: true } });
    const options = [
        ["none", "Does not repeat"], ["daily", "Daily"], ["weekly", `Weekly on ${pattern.weekdayName}`],
        ["monthly-day", `Monthly on day ${pattern.day}`],
        ["monthly-nth", `Monthly on the ${pattern.ordinalName} ${pattern.weekdayName}`],
        ["monthly-last", `Monthly on the last ${pattern.weekdayName}`],
        ["yearly", `Annually on ${pattern.monthName} ${pattern.day}`],
        ["weekdays", "Every weekday (Monday to Friday)"], ["custom", "Custom..."]
    ];
    return <section className="space-y-3">
        <label className="block text-sm font-medium" htmlFor={`${id}-repeat`}>Repeat
            <select id={`${id}-repeat`} className={fieldClass} value={repeat.preset}
                onChange={event => onChange({ ...value, repeat: chooseRepeat(event.target.value, value,
                    repeat.unsupported ? {} : repeat) })}>
                {repeat.unsupported && <option value="preserve">Custom schedule from your text (unchanged)</option>}
                {options.map(([key, label]) => <option key={key} value={key}>{label}</option>)}
            </select>
        </label>
        {repeat.preset === "custom" && <div className="space-y-4 rounded-lg border border-slate-200 bg-slate-50 p-4">
            <div className="grid grid-cols-2 items-end gap-3">
                <label className="text-sm" htmlFor={`${id}-interval`}>Repeat every
                    <input id={`${id}-interval`} type="number" min="1" max="999" step="1" required className={fieldClass}
                        value={repeat.interval} onChange={event => set({ interval: event.target.value === "" ? "" : Number(event.target.value) })} />
                </label>
                <select aria-label="Repeat unit" className={fieldClass} value={repeat.frequency} onChange={event => set({ frequency: event.target.value })}>
                    <option value="DAILY">day(s)</option><option value="WEEKLY">week(s)</option>
                    <option value="MONTHLY">month(s)</option><option value="YEARLY">year(s)</option>
                </select>
            </div>
            {repeat.frequency === "WEEKLY" && <fieldset>
                <legend className="mb-2 text-sm">Repeat on</legend>
                <div className="flex flex-wrap gap-2">{WEEKDAYS.map(([day, name]) => <button key={day} type="button" aria-label={name}
                    aria-pressed={repeat.days.includes(day)}
                    className={`rounded-lg border px-3 py-2 text-xs ${repeat.days.includes(day) ? "border-blue-600 bg-blue-600 text-white" : "border-slate-300 bg-white text-slate-700"}`}
                    onClick={() => set({ days: repeat.days.includes(day) ? repeat.days.filter(item => item !== day) : [...repeat.days, day] })}>{name.slice(0, 3)}</button>)}</div>
            </fieldset>}
            {repeat.frequency === "MONTHLY" && <label className="block text-sm">Monthly pattern
                <select aria-label="Monthly pattern" className={fieldClass} value={repeat.monthly} onChange={event => set({ monthly: event.target.value })}>
                    <option value="day">On day {pattern.day}</option>
                    <option value="nth">On the {pattern.ordinalName} {pattern.weekdayName}</option>
                    <option value="last">On the last {pattern.weekdayName}</option>
                    <option value="last-day">On the last day of the month</option>
                </select>
            </label>}
            <label className="block text-sm" htmlFor={`${id}-repeat-end`}>Ends
                <select id={`${id}-repeat-end`} className={fieldClass} value={repeat.endMode} onChange={event => set({ endMode: event.target.value })}>
                    <option value="never">Never</option><option value="until">On a date</option><option value="count">After a number of occurrences</option>
                </select>
            </label>
            {repeat.endMode === "until" && <label className="block text-sm">Last repeat date (included)
                <input aria-label="Last repeat date" type="date" min={pattern.date} required className={fieldClass} value={repeat.until}
                    onChange={event => set({ until: event.target.value })} />
            </label>}
            {repeat.endMode === "count" && <label className="block text-sm">Occurrences, including the first event
                <input aria-label="Repeat occurrences" type="number" min="1" max="9999" step="1" required className={fieldClass} value={repeat.count}
                    onChange={event => set({ count: event.target.value === "" ? "" : Number(event.target.value) })} />
            </label>}
        </div>}
        {repeat.preset !== "none" && <p className="text-sm text-slate-500" role="status">{repeatSummary(repeat, value)}</p>}
    </section>;
}
