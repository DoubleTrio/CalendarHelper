import CalendarEvents from "../../shared/calendarEvents.js";
import { readRepeat, repeatRules, startPattern } from "./recurrence.js";

export function eventToForm(event) {
    const allDay = !!event.start.date;
    const timeZone = event.start.timeZone || Intl.DateTimeFormat().resolvedOptions().timeZone;
    const form = {
        summary: event.summary, location: event.location || "", description: event.description || "",
        allDay, timeZone, original: event,
        start: allDay ? event.start.date : CalendarEvents.localTime(event.start.dateTime, timeZone),
        end: allDay ? CalendarEvents.shiftDate(event.end.date, -1) : CalendarEvents.localTime(event.end.dateTime, timeZone),
        startOccurrence: "", endOccurrence: "",
        reminders: event.reminders?.overrides || [{ method: "popup", minutes: 30 }]
    };
    return { ...form, repeat: readRepeat(event.recurrence || [], form) };
}

export function formToEvent(form) {
    const { allDay, timeZone, original } = form;
    const boundary = side => allDay ? { date: CalendarEvents.date(form[side]) } : {
        dateTime: CalendarEvents.toInstant(form[side], timeZone, form[`${side}Occurrence`], original[side].dateTime),
        timeZone
    };
    const start = boundary("start");
    const end = allDay ? { date: CalendarEvents.shiftDate(form.end, 1) } : boundary("end");
    return { summary: form.summary, location: form.location, description: form.description, start, end,
        recurrence: repeatRules(form.repeat, form),
        reminders: { useDefault: false, overrides: form.reminders } };
}

export function changeAllDay(form, allDay) {
    return { ...form, allDay,
        repeat: { ...form.repeat, dirty: form.repeat.dirty || !form.repeat.unsupported },
        start: allDay ? form.start.slice(0, 10) : form.start.slice(0, 10) + "T09:00:00",
        end: allDay ? form.end.slice(0, 10) : form.end.slice(0, 10) + "T10:00:00" };
}

export function changeEventField(form, key, value) {
    const next = { ...form, [key]: value };
    if (["start", "end"].includes(key)) next[`${key}Occurrence`] = "";
    if (key === "timeZone") { next.startOccurrence = ""; next.endOccurrence = ""; }
    if (["start", "timeZone"].includes(key) && !form.repeat.unsupported && form.repeat.preset !== "none") {
        next.repeat = { ...form.repeat, dirty: true };
        if (form.repeat.preset === "weekly") {
            try { next.repeat.days = [startPattern(next).weekday]; } catch { /* Date is still being edited. */ }
        }
    }
    return next;
}

// A past date is a warning, not a validation error: users can intentionally
// create historical events. Compare in the event's zone, not the device's zone.
export function getDateNotice(form, referenceTime = new Date().toISOString()) {
    try {
        const referenceDate = CalendarEvents.localTime(referenceTime, form.timeZone).slice(0, 10);
        const selectedDate = CalendarEvents.date(form.start.slice(0, 10));
        const startIsPast = form.allDay ? selectedDate < referenceDate :
            Date.parse(CalendarEvents.toInstant(form.start, form.timeZone, form.startOccurrence, form.original.start.dateTime)) < Date.parse(referenceTime);
        if (!startIsPast) return "";
        const label = new Intl.DateTimeFormat("en-US", { year: "numeric", month: "long", day: "numeric", timeZone: "UTC" })
            .format(new Date(selectedDate + "T00:00:00Z"));
        return selectedDate < referenceDate
            ? `${label} is in the past. The entered date has not been changed.`
            : "This start time has already passed. The entered date and time have not been changed.";
    } catch {
        // Incomplete or invalid edits get a validation error on submit instead.
        return "";
    }
}
