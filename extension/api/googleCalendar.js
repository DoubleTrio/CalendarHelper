const GOOGLE_CALENDAR_EVENTS_URL = "https://www.googleapis.com/calendar/v3/calendars/primary/events";

/**
 * @typedef {Object} CalendarEventInput
 * @property {string} summary
 * @property {string} [location]
 * @property {string} [description]
 * @property {{dateTime?: string, date?: string, timeZone?: string}} start
 * @property {{dateTime?: string, date?: string, timeZone?: string}} end
 * @property {string[]} [recurrence] e.g. ["RRULE:FREQ=WEEKLY;BYDAY=TH"]
 * @property {{useDefault: false, overrides: {method: "popup" | "email", minutes: number}[]}} [reminders]
 */

// "2027-07-05" + 1 day -> "2027-07-06" (done in UTC so daylight-saving changes cannot move the date)
/** @param {string} isoDate @param {number} days @returns {string} */
function addDaysToIsoDate(isoDate, days) {
    const d = new Date(`${isoDate}T00:00:00Z`);
    d.setUTCDate(d.getUTCDate() + days);
    return d.toISOString().slice(0, 10);
}

// Turns the backend's flyer event (see FlyerEvent in backend.js) into the body Google Calendar expects.
// Throws if the flyer had no readable date, so the caller can ask the user to fill it in.
/**
 * @param {FlyerEvent} flyer The `event` field of the /image response (the user may have edited it).
 * @returns {CalendarEventInput}
 */
function flyerEventToGoogleEvent(flyer) {
    const cal = flyer && flyer.calendar;
    if (!cal || !cal.start_date) throw new Error("No date was found on the flyer.");
    const event = { summary: flyer.title || "Event from flyer" };
    if (flyer.location) event.location = flyer.location;
    if (flyer.description) event.description = flyer.description;
    if (cal.all_day) {
        // Google's all-day end date is the day AFTER the last day.
        event.start = { date: cal.start_date };
        event.end = { date: addDaysToIsoDate(cal.last_date || cal.start_date, 1) };
    } else {
        if (!cal.start_time || !cal.end_time) throw new Error("No time was found on the flyer.");
        event.start = { dateTime: `${cal.start_date}T${cal.start_time}:00`, timeZone: flyer.timeZone };
        event.end = { dateTime: `${cal.end_date || cal.start_date}T${cal.end_time}:00`, timeZone: flyer.timeZone };
    }
    if (cal.rrule) event.recurrence = [`RRULE:${cal.rrule}`];
    return event;
}

// 'primary' selects the calendar belonging to the account represented by the token.
// The caller handles expired sessions and UI status; this helper only calls Google.
/**
 * @param {string} accessToken Google access token
 * @param {CalendarEventInput} event
 * @returns {Promise<import("axios").AxiosResponse>} A 401 is returned for the caller to clear the session.
 */
async function createGoogleCalendarEvent(accessToken, event) {
    try {
        return await axios.post(GOOGLE_CALENDAR_EVENTS_URL, event, {
            headers: { Authorization: `Bearer ${accessToken}` },
            timeout: 30000,
            // Return 401 so the background can clear its expired session.
            validateStatus: status => (status >= 200 && status < 300) || status === 401
        });
    } catch (error) {
        if (error.response) {
            throw new Error(error.response.data?.error?.message || `Calendar request failed (${error.response.status}).`);
        }
        throw new Error("Cannot reach Google Calendar. Check your connection and try again.");
    }
}
