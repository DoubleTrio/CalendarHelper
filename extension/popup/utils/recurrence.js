import CalendarEvents from "../../shared/calendarEvents.js";

export const WEEKDAYS = [
    ["MO", "Monday"], ["TU", "Tuesday"], ["WE", "Wednesday"], ["TH", "Thursday"],
    ["FR", "Friday"], ["SA", "Saturday"], ["SU", "Sunday"]
];
const ORDINALS = ["", "first", "second", "third", "fourth", "fifth"];

export function startPattern(form) {
    const value = form.start.slice(0, 10);
    CalendarEvents.date(value);
    const date = new Date(value + "T00:00:00Z");
    const weekday = ["SU", "MO", "TU", "WE", "TH", "FR", "SA"][date.getUTCDay()];
    const day = date.getUTCDate(), ordinal = Math.ceil(day / 7);
    const monthName = new Intl.DateTimeFormat("en-US", { month: "long", timeZone: "UTC" }).format(date);
    return { date: value, day, month: date.getUTCMonth() + 1, weekday, ordinal,
        weekdayName: WEEKDAYS.find(([code]) => code === weekday)[1], ordinalName: ORDINALS[ordinal], monthName };
}

export function chooseRepeat(preset, form, current = {}) {
    const pattern = startPattern(form);
    if (preset === "custom") return { ...chooseRepeat("weekly", form), ...current, preset, dirty: true, unsupported: false };
    return { preset, frequency: preset === "weekdays" ? "WEEKLY" : preset.startsWith("monthly") ? "MONTHLY" :
        preset === "daily" ? "DAILY" : preset === "yearly" ? "YEARLY" : "WEEKLY",
        interval: 1, days: preset === "weekdays" ? ["MO", "TU", "WE", "TH", "FR"] : [pattern.weekday],
        monthly: preset === "monthly-nth" ? "nth" : preset === "monthly-last" ? "last" : "day",
        endMode: "never", until: "", count: 10, dirty: true, unsupported: false };
}

// Decode only rules represented by the controls. Anything more elaborate is
// kept byte-for-byte unless the user explicitly chooses a replacement schedule.
export function readRepeat(rules, form) {
    const base = { ...chooseRepeat(rules.length ? "custom" : "none", form), dirty: false, originalRules: rules };
    if (!rules.length) return base;
    const preserve = { ...base, preset: "preserve", unsupported: true };
    if (rules.length !== 1 || !rules[0].startsWith("RRULE:")) return preserve;
    const pairs = rules[0].slice(6).split(";").map(part => part.split("="));
    const rule = Object.fromEntries(pairs);
    if (new Set(pairs.map(([key]) => key)).size !== pairs.length ||
        Object.keys(rule).some(key => !["FREQ", "INTERVAL", "BYDAY", "BYMONTHDAY", "BYMONTH", "COUNT", "UNTIL"].includes(key)) ||
        !["DAILY", "WEEKLY", "MONTHLY", "YEARLY"].includes(rule.FREQ) || (rule.COUNT && rule.UNTIL)) return preserve;
    const pattern = startPattern(form);
    const repeat = { ...base, frequency: rule.FREQ, interval: Number(rule.INTERVAL || 1) };
    if (!Number.isInteger(repeat.interval) || repeat.interval < 1 || repeat.interval > 999) return preserve;
    if (rule.FREQ === "WEEKLY") {
        repeat.days = rule.BYDAY ? rule.BYDAY.split(",") : [pattern.weekday];
        if (repeat.days.some(day => !WEEKDAYS.some(([code]) => code === day)) || rule.BYMONTHDAY || rule.BYMONTH) return preserve;
    } else if (rule.FREQ === "MONTHLY") {
        if (rule.BYMONTH) return preserve;
        if (rule.BYDAY) {
            if (rule.BYMONTHDAY) return preserve;
            if (rule.BYDAY === `${pattern.ordinal}${pattern.weekday}`) repeat.monthly = "nth";
            else if (rule.BYDAY === `-1${pattern.weekday}`) repeat.monthly = "last";
            else return preserve;
        } else if (rule.BYMONTHDAY === "-1") repeat.monthly = "last-day";
        else if (rule.BYMONTHDAY && Number(rule.BYMONTHDAY) !== pattern.day) return preserve;
    } else if (rule.FREQ === "YEARLY") {
        if (rule.BYDAY || (rule.BYMONTH && Number(rule.BYMONTH) !== pattern.month) ||
            (rule.BYMONTHDAY && Number(rule.BYMONTHDAY) !== pattern.day)) return preserve;
    } else if (rule.BYDAY || rule.BYMONTHDAY || rule.BYMONTH) return preserve;
    if (rule.COUNT) {
        repeat.endMode = "count"; repeat.count = Number(rule.COUNT);
        if (!Number.isInteger(repeat.count) || repeat.count < 1 || repeat.count > 9999) return preserve;
    }
    if (rule.UNTIL) {
        repeat.endMode = "until";
        const raw = rule.UNTIL;
        try {
            if (/^\d{8}$/.test(raw)) repeat.until = `${raw.slice(0,4)}-${raw.slice(4,6)}-${raw.slice(6,8)}`;
            else if (/^\d{8}T\d{6}Z$/.test(raw)) {
                const instant = `${raw.slice(0,4)}-${raw.slice(4,6)}-${raw.slice(6,8)}T${raw.slice(9,11)}:${raw.slice(11,13)}:${raw.slice(13,15)}Z`;
                repeat.until = CalendarEvents.localTime(instant, form.timeZone).slice(0,10);
            } else return preserve;
            CalendarEvents.date(repeat.until);
        } catch { return preserve; }
    }
    if (repeat.interval === 1 && repeat.endMode === "never") {
        if (repeat.frequency === "DAILY") repeat.preset = "daily";
        if (repeat.frequency === "WEEKLY" && repeat.days.length === 1 && repeat.days[0] === pattern.weekday) repeat.preset = "weekly";
        if (repeat.frequency === "WEEKLY" && [...repeat.days].sort().join() === ["MO","TU","WE","TH","FR"].sort().join()) repeat.preset = "weekdays";
        if (repeat.frequency === "MONTHLY" && repeat.monthly !== "last-day") repeat.preset = `monthly-${repeat.monthly}`;
        if (repeat.frequency === "YEARLY") repeat.preset = "yearly";
    }
    return repeat;
}

export function repeatRules(repeat, form) {
    if (!repeat.dirty) return [...repeat.originalRules];
    if (repeat.preset === "none") return [];
    if (repeat.unsupported || repeat.preset === "preserve") throw new Error("Choose a repeat schedule.");
    const pattern = startPattern(form);
    if (!Number.isInteger(repeat.interval) || repeat.interval < 1 || repeat.interval > 999) throw new Error("Repeat interval must be between 1 and 999.");
    const parts = [`FREQ=${repeat.frequency}`];
    if (repeat.interval !== 1) parts.push(`INTERVAL=${repeat.interval}`);
    if (repeat.frequency === "WEEKLY") {
        if (!repeat.days.length) throw new Error("Choose at least one repeat weekday.");
        parts.push(`BYDAY=${WEEKDAYS.filter(([day]) => repeat.days.includes(day)).map(([day]) => day).join(",")}`);
    }
    if (repeat.frequency === "MONTHLY") {
        parts.push(repeat.monthly === "last-day" ? "BYMONTHDAY=-1" : repeat.monthly === "last" ? `BYDAY=-1${pattern.weekday}` :
            repeat.monthly === "nth" ? `BYDAY=${pattern.ordinal}${pattern.weekday}` : `BYMONTHDAY=${pattern.day}`);
    }
    if (repeat.frequency === "YEARLY") parts.push(`BYMONTH=${pattern.month}`, `BYMONTHDAY=${pattern.day}`);
    if (repeat.endMode === "count") {
        if (!Number.isInteger(repeat.count) || repeat.count < 1 || repeat.count > 9999) throw new Error("Choose between 1 and 9,999 occurrences.");
        parts.push(`COUNT=${repeat.count}`);
    }
    if (repeat.endMode === "until") {
        CalendarEvents.date(repeat.until);
        if (repeat.until < pattern.date) throw new Error("The repeat end date cannot be before the event starts.");
        // End-of-day in the event zone includes every occurrence on this date.
        const until = form.allDay ? repeat.until.replaceAll("-", "") :
            CalendarEvents.toInstant(repeat.until + "T23:59:59", form.timeZone).replaceAll(/[-:]/g, "").replace(".000", "");
        parts.push(`UNTIL=${until}`);
    }
    return ["RRULE:" + parts.join(";")];
}

export function repeatSummary(repeat, form) {
    if (repeat.preset === "none") return "Does not repeat";
    if (repeat.unsupported) return "Custom schedule from your text (kept unchanged)";
    const pattern = startPattern(form);
    const units = { DAILY: "day", WEEKLY: "week", MONTHLY: "month", YEARLY: "year" };
    let summary = `Every ${repeat.interval === 1 ? "" : `${repeat.interval} `}${units[repeat.frequency]}${repeat.interval === 1 ? "" : "s"}`;
    if (repeat.frequency === "WEEKLY") summary += " on " + WEEKDAYS.filter(([day]) => repeat.days.includes(day)).map(([, name]) => name).join(", ");
    if (repeat.frequency === "MONTHLY") summary += repeat.monthly === "last-day" ? " on the last day" : repeat.monthly === "last" ? ` on the last ${pattern.weekdayName}` :
        repeat.monthly === "nth" ? ` on the ${pattern.ordinalName} ${pattern.weekdayName}` : ` on day ${pattern.day}`;
    if (repeat.frequency === "YEARLY") summary += ` on ${pattern.monthName} ${pattern.day}`;
    if (repeat.endMode === "count") summary += `, ${repeat.count} occurrences total`;
    if (repeat.endMode === "until" && repeat.until) summary += `, through ${new Intl.DateTimeFormat("en-US", { month: "long", day: "numeric", year: "numeric", timeZone: "UTC" }).format(new Date(repeat.until + "T00:00:00Z"))}`;
    return summary;
}
