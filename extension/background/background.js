// Google's public application identifier, not a client secret.
const CLIENT_ID = "644377566646-mm3ji2f6k9sno32lq1igf7ita7giqur2.apps.googleusercontent.com";
const SELECTION_MENU_ID = "add-text-to-calendar";
const CALENDAR_SCOPE = "https://www.googleapis.com/auth/calendar.events";

/** @type {Promise<void> | null} */
let activeAuth = null;
/** @type {Promise<void> | null} */
let activeEvent = null;
/** @type {Promise<{ok: boolean, message: string}> | null} */
let activeText = null;

/** @returns {Promise<{accessToken: string, expiresAt: number} | null>} */
async function getSession() {
    const { calendarSession } = await browser.storage.session.get("calendarSession");
    if (!calendarSession) return null;
    if (calendarSession.expiresAt <= Date.now() + 30000) {
        await browser.storage.session.remove("calendarSession");
        return null;
    }
    return calendarSession;
}

async function connectGoogle() {
    const subdomain = new URL(browser.identity.getRedirectURL()).hostname.split(".")[0];
    // Example: subdomain "example123" -> http://127.0.0.1/mozoauth2/example123
    // Register the exact URI with Google
    const redirectURI = `http://127.0.0.1/mozoauth2/${subdomain}`;
    const state = crypto.randomUUID();
    const params = new URLSearchParams({
        client_id: CLIENT_ID,
        redirect_uri: redirectURI,
        // Google's browser token flow returns an access token directly. Unlike the previous response_type: "code", it needs no server-side exchange.
        response_type: "token",
        scope: CALENDAR_SCOPE,
        state
    });

    try {
        await browser.storage.session.remove("calendarSession");
        await browser.storage.local.set({
            authStatus: { pending: true, message: "Connecting to Google..." },
            eventStatus: null
        });
        console.log("[Auth background] Opening Google sign-in. Redirect URI:", redirectURI);
        const result = await browser.identity.launchWebAuthFlow({
            url: `https://accounts.google.com/o/oauth2/v2/auth?${params}`,
            interactive: true
        });
        const callback = new URL(result);
        if (callback.origin !== new URL(redirectURI).origin ||
            callback.pathname !== new URL(redirectURI).pathname) {
            throw new Error("Unexpected authorization redirect");
        }
        const fields = new URLSearchParams(callback.hash.slice(1));
        const returnedState = fields.get("state") || callback.searchParams.get("state");
        if (returnedState !== state) throw new Error("OAuth state mismatch");
        const oauthError = fields.get("error") || callback.searchParams.get("error");
        if (oauthError) throw new Error(`Google OAuth error: ${oauthError}`);

        /** @type {string | null} */
        const accessToken = fields.get("access_token");
        const expiresIn = Number(fields.get("expires_in"));
        if (!accessToken || !Number.isFinite(expiresIn) || expiresIn <= 30 ||
            fields.get("token_type")?.toLowerCase() !== "bearer") {
            throw new Error("Google did not return a usable access token");
        }
        // Google can return fewer permissions than requested.
        const grantedScopes = fields.get("scope");
        if (grantedScopes !== null && !grantedScopes.split(" ").includes(CALENDAR_SCOPE)) {
            throw new Error("Calendar event permission was not granted");
        }
        await browser.storage.session.set({
            calendarSession: { accessToken, expiresAt: Date.now() + expiresIn * 1000 }
        });
        await browser.storage.local.set({
            authStatus: { pending: false, message: "Google Calendar connected." }
        });
        console.log("[Auth background] Access token saved in session storage (value omitted).");
    } catch (error) {
        // Avoid logging provider responses or URLs that might contain credentials.
        console.log("[Auth background] Authorization failed.");
        await browser.storage.local.set({
            authStatus: { pending: false, message: `Sign-in failed: ${error.message}` }
        });
    }
}

// Send a random event!
/** @param {Date} [now] @param {number} [hour] @param {string} [title] @returns {{summary: string, start: {dateTime: string}, end: {dateTime: string}}} */
function buildTestingEvent(now = new Date(), hour = 14, title = "Testing Calendar") {
    const start = new Date(now);
    start.setDate(start.getDate() + 1);
    start.setHours(hour, 0, 0, 0);
    const end = new Date(start);
    end.setHours(hour + 1, 0, 0, 0);
    return {
        summary: title,
        // ISO UTC timestamps represent the local times above without ambiguity.
        start: { dateTime: start.toISOString() },
        end: { dateTime: end.toISOString() }
    };
}

// Recheck the session for every event: parsing can outlive the original token.
async function insertCalendarEvent(event) {
    const session = await getSession();
    if (!session) throw new Error("Please connect Google Calendar again.");
    const response = await createGoogleCalendarEvent(session.accessToken, event);
    if (response.status === 401) {
        await browser.storage.session.remove("calendarSession");
        await browser.storage.local.set({
            authStatus: { pending: false, message: "Google session expired. Please reconnect." }
        });
        throw new Error("Google session expired. Please reconnect.");
    }
}

async function createEventsFromText(text) {
    if (!await getSession()) throw new Error("Please connect Google Calendar first.");
    const schedule = await postTextToBackend(text);
    if (schedule?.status === SCHEDULING_STATUS.NO_EVENT) {
        return "No scheduling event found. Nothing was added to your calendar.";
    }
    if (schedule?.status === SCHEDULING_STATUS.NEEDS_CLARIFICATION) {
        throw new Error(schedule.clarifications?.join(" ") || "Please provide more scheduling details.");
    }
    if (schedule?.status !== SCHEDULING_STATUS.READY || !Array.isArray(schedule.events) || !schedule.events.length) {
        throw new Error("The backend did not return any calendar events.");
    }

    // Multiple events from one text prompt is possible!
    const events = schedule.events.map(event => {
        if (!event?.summary || !event.start || !event.end ||
            !(event.start.dateTime || event.start.date) || !(event.end.dateTime || event.end.date)) {
            throw new Error("The backend returned an incomplete calendar event.");
        }
        const { summary, start, end, description, location, recurrence, reminders } = event;
        return { summary, start, end, ...(description ? { description } : {}),
            ...(location ? { location } : {}), ...(recurrence ? { recurrence } : {}),
            ...(reminders ? { reminders } : {}) };
    });
    let added = 0;
    try {
        for (const event of events) {
            await insertCalendarEvent(event);
            added++;
        }
    } catch (error) {
        // Never retry the batch automatically: earlier events may already exist.
        throw new Error(`${added} of ${events.length} events added. ${error.message}`);
    }
    return events.length === 1
        ? `Added “${events[0].summary}” to Google Calendar.`
        : `Added ${events.length} events to Google Calendar.`;
}

async function sendTypedText(text) {
    let result;
    await browser.storage.local.set({ textStatus: { pending: true, message: "Creating calendar events..." } });
    try {
        result = { ok: true, pending: false, message: await createEventsFromText(text) };
    } catch (error) {
        result = { ok: false, pending: false, message: error.message };
    }
    await browser.storage.local.set({ textStatus: result });
    return result;
}

async function addSelectedText(text) {
    await browser.storage.local.set({ eventStatus: { pending: true, message: "Creating calendar events..." } });
    try {
        const message = await createEventsFromText(text);
        await browser.storage.local.set({ eventStatus: { pending: false, message } });
    } catch (error) {
        await browser.storage.local.set({ eventStatus: { pending: false, message: `Could not add event: ${error.message}` } });
    }
}

// Keep the explicit testing button separate from text scheduling.
async function addTestingEvent() {
    try {
        await browser.storage.local.set({ eventStatus: { pending: true, message: "Adding testing event..." } });
        const event = buildTestingEvent();
        await insertCalendarEvent(event);
        const when = new Date(event.start.dateTime).toLocaleString();
        await browser.storage.local.set({
            eventStatus: { pending: false, message: `Added “${event.summary}” for ${when} (one hour).` }
        });
    } catch (error) {
        await browser.storage.local.set({ eventStatus: { pending: false, message: `Could not add event: ${error.message}` } });
    }
}

// Example: sendMessage({ type: MESSAGE_TYPES.CONNECT_GOOGLE }) starts or joins one sign-in.
// Share each in-progress Promise to prevent duplicate windows or simultaneous POSTs.
browser.runtime.onMessage.addListener(
    /** @param {{type: string}} message */
    message => {
        console.log("[Background] Message type:", message.type);
        if (message.type === MESSAGE_TYPES.SEND_TEXT) {
            if (activeText || activeEvent || activeAuth) return Promise.resolve({ ok: false, message: "A calendar request is already running." });
            activeText = sendTypedText(message.text).finally(() => { activeText = null; });
            return activeText;
        }
        if (message.type === MESSAGE_TYPES.GET_CONNECTION) {
            return getSession().then(session => ({
                connected: !!session,
                expiresAt: session?.expiresAt || 0,
                authPending: !!activeAuth,
                eventPending: !!activeEvent || !!activeText
            }));
        }
        if (message.type === MESSAGE_TYPES.CONNECT_GOOGLE) {
            if (activeEvent || activeText) return activeEvent || activeText;
            if (!activeAuth) activeAuth = connectGoogle().finally(() => { activeAuth = null; });
            return activeAuth;
        }
        if (message.type === MESSAGE_TYPES.ADD_TESTING_EVENT) {
            if (activeAuth || activeText) return activeAuth || activeText;
            if (!activeEvent) activeEvent = addTestingEvent().finally(() => { activeEvent = null; });
            return activeEvent;
        }
    }
);


// Add to the context menu
browser.runtime.onInstalled.addListener(async () => {
    // Updates/reloads can retain an existing menu with this ID.
    await browser.menus.removeAll();
    browser.menus.create({
        id: IMAGE_MENU_ID,
        title: "Send image to backend",
        contexts: ["image"]
    });
    browser.menus.create({
        id: SELECTION_MENU_ID,
        title: "Add text to calendar",
        contexts: ["selection"],
        visible: false
    });
});

browser.menus.onShown.addListener(async () => {
    try {
        const connected = !!await getSession();
        await browser.menus.update(SELECTION_MENU_ID, {
            visible: connected,
            enabled: connected && !activeAuth && !activeEvent && !activeText
        });
        await browser.menus.refresh();
    } catch (error) {
        console.log("[Calendar background] Could not update the selection menu:", error.message);
    }
});

browser.menus.onClicked.addListener(info => {
    if (info.menuItemId !== SELECTION_MENU_ID || activeAuth || activeEvent || activeText) return;
    activeEvent = addSelectedText(info.selectionText || "").finally(() => { activeEvent = null; });
    return activeEvent;
});
