const GOOGLE_CALENDAR_EVENTS_URL = "https://www.googleapis.com/calendar/v3/calendars/primary/events";

/**
 * @typedef {Object} CalendarEventInput
 * @property {string} summary
 * @property {{dateTime?: string, date?: string, timeZone?: string}} start
 * @property {{dateTime?: string, date?: string, timeZone?: string}} end
 * @property {string} [location]
 * @property {string} [description]
 * @property {string[]} [recurrence]
 * @property {{useDefault: false, overrides: {method: "popup" | "email", minutes: number}[]}} [reminders]
 */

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
