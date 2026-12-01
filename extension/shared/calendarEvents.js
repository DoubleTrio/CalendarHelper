// Shared by the background (manifest script) and the bundled React review form.
const CalendarEvents = (() => {
    function date(value) {
        if (typeof value !== "string" || !/^\d{4}-\d{2}-\d{2}$/.test(value) ||
            !Number.isFinite(Date.parse(value)) || new Date(value).toISOString().slice(0, 10) !== value) {
            throw new Error("Enter a valid date.");
        }
        return value;
    }

    function zone(value) {
        if (typeof value !== "string" || !value || value.length > 100) throw new Error("Enter a valid timezone.");
        try { new Intl.DateTimeFormat("en", { timeZone: value }).format(); }
        catch { throw new Error("Enter a valid timezone, such as America/Chicago."); }
        return value;
    }

    function localTime(instant, timeZone) {
        const parts = new Intl.DateTimeFormat("en-CA", {
            timeZone: zone(timeZone), year: "numeric", month: "2-digit", day: "2-digit",
            hour: "2-digit", minute: "2-digit", second: "2-digit", hourCycle: "h23"
        }).formatToParts(new Date(instant));
        const fields = Object.fromEntries(parts.map(part => [part.type, part.value]));
        return `${fields.year}-${fields.month}-${fields.day}T${fields.hour}:${fields.minute}:${fields.second}`;
    }

    // Resolve wall-clock input in its named zone, including daylight saving changes.
    // A repeated time needs an explicit earlier/later choice; a skipped time is invalid.
    function possibleInstants(value, timeZone) {
        zone(timeZone);
        if (!/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(:\d{2})?$/.test(value)) throw new Error("Enter a date and time.");
        date(value.slice(0, 10));
        const wall = value.length === 16 ? value + ":00" : value;
        const nominal = Date.parse(wall + "Z");
        if (!Number.isFinite(nominal) || new Date(nominal).toISOString().slice(0, 19) !== wall) throw new Error("Enter a valid time.");
        const offsets = new Set();
        for (let hours = -36; hours <= 36; hours += 6) {
            const instant = nominal + hours * 3600000;
            offsets.add(Date.parse(localTime(instant, timeZone) + "Z") - instant);
        }
        return [...offsets].map(offset => nominal - offset)
            .filter(instant => localTime(instant, timeZone) === wall).sort((a, b) => a - b);
    }

    function toInstant(value, timeZone, occurrence = "", original = "") {
        const candidates = possibleInstants(value, timeZone);
        if (!candidates.length) throw new Error("This local time does not exist because clocks change. Choose another time.");
        if (candidates.length > 1) {
            if (occurrence === "earlier") return new Date(candidates[0]).toISOString();
            if (occurrence === "later") return new Date(candidates[candidates.length - 1]).toISOString();
            if (original && candidates.includes(Date.parse(original))) return new Date(original).toISOString();
            throw new Error("This time occurs twice when clocks change. Choose the earlier or later occurrence.");
        }
        return new Date(candidates[0]).toISOString();
    }

    function shiftDate(value, days) {
        const instant = new Date(date(value) + "T00:00:00Z");
        instant.setUTCDate(instant.getUTCDate() + days);
        return instant.toISOString().slice(0, 10);
    }

    function text(value, label, limit, required = false) {
        if (value == null && !required) return undefined;
        if (typeof value !== "string" || value.length > limit || (required && !value.trim())) {
            throw new Error(`${label} ${required ? "is required and " : ""}must be at most ${limit} characters.`);
        }
        return value;
    }

    function boundary(value) {
        if (!value || typeof value !== "object" || !!value.date === !!value.dateTime) throw new Error("Enter a start and end date or time.");
        if (value.date) return { date: date(value.date) };
        if (typeof value.dateTime !== "string" || !/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(:\d{2}(\.\d+)?)?(Z|[+-]\d{2}:\d{2})$/.test(value.dateTime) ||
            !Number.isFinite(Date.parse(value.dateTime))) throw new Error("Enter a valid time with a UTC offset.");
        date(value.dateTime.slice(0, 10));
        return { dateTime: value.dateTime, timeZone: zone(value.timeZone) };
    }

    function validateEvents(events) {
        if (!Array.isArray(events) || !events.length || events.length > 10) throw new Error("Review between 1 and 10 events.");
        return events.map(event => {
            const summary = text(event?.summary, "Title", 200).trim();
            const start = boundary(event.start), end = boundary(event.end);
            if (!!start.date !== !!end.date || (start.date ? end.date <= start.date : Date.parse(end.dateTime) <= Date.parse(start.dateTime))) {
                throw new Error("The event must end after it starts, using matching date/time fields.");
            }
            if (start.timeZone !== end.timeZone) throw new Error("Use the same timezone for the start and end.");
            const result = { summary, start, end };
            for (const [key, limit] of [["location", 500], ["description", 5000]]) {
                const value = text(event[key], key === "location" ? "Location" : "Description", limit);
                if (value) result[key] = value;
            }
            if (event.recurrence?.length) {
                if (!Array.isArray(event.recurrence) || event.recurrence.length > 5 || event.recurrence.some(rule =>
                    typeof rule !== "string" || rule.length > 500 || !/^RRULE:[A-Z]+=[A-Z0-9,+-]+(;[A-Z]+=[A-Z0-9,+-]+)*$/.test(rule) ||
                    !rule.slice(6).split(";").some(part => /^FREQ=(DAILY|WEEKLY|MONTHLY|YEARLY)$/.test(part)))) {
                    throw new Error("Repeat rules must be RRULE lines with FREQ=DAILY, WEEKLY, MONTHLY, or YEARLY.");
                }
                result.recurrence = [...event.recurrence];
            }
            const reminders = event.reminders || { useDefault: false, overrides: [{ method: "popup", minutes: 30 }] };
            if (reminders.useDefault !== false || !Array.isArray(reminders.overrides) || reminders.overrides.length > 5 || reminders.overrides.some(item =>
                !["popup", "email"].includes(item.method) || !Number.isInteger(item.minutes) || item.minutes < 0 || item.minutes > 40320)) {
                throw new Error("Use up to 5 notifications, each between 0 and 40,320 minutes before the event.");
            }
            result.reminders = { useDefault: false, overrides: reminders.overrides.map(({ method, minutes }) => ({ method, minutes })) };
            // Only these fields can reach Google. Guests and model-supplied actions are excluded.
            return result;
        });
    }
    return { date, zone, localTime, possibleInstants, toInstant, shiftDate, validateEvents };
})();
if (typeof module !== "undefined") module.exports = CalendarEvents;
