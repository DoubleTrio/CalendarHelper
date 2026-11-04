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

// A token stays in extension session storage, not on disk or in the popup.
// Treat it as expired slightly early to avoid sending a nearly expired token.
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

// Background ownership allows sign-in to continue when the toolbar popup closes.
async function connectGoogle() {
    const subdomain = new URL(browser.identity.getRedirectURL()).hostname.split(".")[0];
    // Example: subdomain "example123" -> http://127.0.0.1/mozoauth2/example123
    // Register this exact URI with Google; Firefox intercepts it without a server.
    const redirectURI = `http://127.0.0.1/mozoauth2/${subdomain}`;
    const state = crypto.randomUUID();
    const params = new URLSearchParams({
        client_id: CLIENT_ID,
        redirect_uri: redirectURI,
        // Google's browser token flow returns an access token directly. Unlike
        // the previous response_type: "code", it needs no server-side exchange.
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
        // Never log result: its fragment contains the access token.
        const callback = new URL(result);
        if (callback.origin !== new URL(redirectURI).origin ||
            callback.pathname !== new URL(redirectURI).pathname) {
            throw new Error("Unexpected authorization redirect");
        }
        // Token flow fields are in the fragment (#), not the query (?).
        // Hardcoded parsing example with fake credentials:
        // const fields = new URLSearchParams("state=demo&access_token=fake&expires_in=3600&token_type=Bearer");
        // fields.get("access_token") === "fake"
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

// Calendar-day arithmetic keeps tomorrow at 2 p.m. across daylight saving changes.
// Example (America/Chicago): Oct 27 -> Oct 28, 14:00–15:00 local time.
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

async function sendTypedText(text) {
    let result;
    try {
        await postTextToBackend(text);
        result = { ok: true, message: "Text sent to backend. Check the server terminal." };
    } catch (error) {
        result = { ok: false, message: error.message };
    }
    // Keep the result if the popup closes. Never persist the typed text here.
    await browser.storage.local.set({ textStatus: result });
    return result;
}

// With selectionText, first send the highlighted text to the local backend.
// The Google token is sent only to Google; the backend gets { text: "..." }.
/** @param {string | undefined} [selectionText] */
async function addTestingEvent(selectionText) {
    try {
        const session = await getSession();
        if (!session) throw new Error("Please connect Google Calendar again.");
        await browser.storage.local.set({
            eventStatus: { pending: true, message: "Adding testing event..." }
        });
        if (selectionText !== undefined) {
            await postTextToBackend(selectionText);
            console.log("[Calendar background] Backend accepted the selection (text omitted).");
        }
        // Popup keeps its existing 2 p.m. test; the context menu uses noon.
        const event = selectionText === undefined
            ? buildTestingEvent()
            : buildTestingEvent(new Date(), 12, "Test Event");
        // Recheck after the backend request in case the session expired while waiting.
        if (!await getSession()) throw new Error("Please reconnect Google Calendar.");
        console.log("[Calendar background] Creating event:", event.summary);
        const response = await createGoogleCalendarEvent(session.accessToken, event);
        if (response.status === 401) {
            await browser.storage.session.remove("calendarSession");
            await browser.storage.local.set({
                authStatus: { pending: false, message: "Google session expired. Please reconnect." }
            });
            throw new Error("Google session expired. Please reconnect.");
        }
        const when = new Date(event.start.dateTime).toLocaleString();
        await browser.storage.local.set({
            eventStatus: { pending: false, message: `Added “${event.summary}” for ${when} (one hour).` }
        });
        console.log("[Calendar background] Testing event created.");
    } catch (error) {
        console.log("[Calendar background] Could not create the testing event.");
        await browser.storage.local.set({
            eventStatus: { pending: false, message: `Could not add event: ${error.message}` }
        });
    }
}

// Example: sendMessage({ type: MESSAGE_TYPES.CONNECT_GOOGLE }) starts or joins one sign-in.
// Share each in-progress Promise to prevent duplicate windows or simultaneous POSTs.
browser.runtime.onMessage.addListener(
    /** @param {{type: string}} message */
    message => {
        console.log("[Background] Message type:", message.type);
        if (message.type === MESSAGE_TYPES.SEND_TEXT) {
            if (activeText) return Promise.resolve({ ok: false, message: "A text request is already running." });
            activeText = sendTypedText(message.text).finally(() => { activeText = null; });
            return activeText;
        }
        if (message.type === MESSAGE_TYPES.GET_CONNECTION) {
            return getSession().then(session => ({
                connected: !!session,
                expiresAt: session?.expiresAt || 0,
                authPending: !!activeAuth,
                eventPending: !!activeEvent
            }));
        }
        if (message.type === MESSAGE_TYPES.CONNECT_GOOGLE) {
            if (activeEvent) return activeEvent;
            if (!activeAuth) activeAuth = connectGoogle().finally(() => { activeAuth = null; });
            return activeAuth;
        }
        if (message.type === MESSAGE_TYPES.ADD_TESTING_EVENT) {
            if (activeAuth) return activeAuth;
            if (!activeEvent) activeEvent = addTestingEvent().finally(() => { activeEvent = null; });
            return activeEvent;
        }
    }
);


// Firefox persists menu registrations across background-page restarts.
// Create on installation/reload, rather than every time the background wakes up.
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

// Check the real session when opening the menu, including token expiry.
// No text is sent anywhere until the user clicks our item.
browser.menus.onShown.addListener(async () => {
    try {
        const connected = !!await getSession();
        await browser.menus.update(SELECTION_MENU_ID, {
            visible: connected,
            enabled: connected && !activeAuth && !activeEvent
        });
        await browser.menus.refresh();
    } catch (error) {
        console.log("[Calendar background] Could not update the selection menu:", error.message);
    }
});

browser.menus.onClicked.addListener(info => {
    if (info.menuItemId !== SELECTION_MENU_ID || activeAuth || activeEvent) return;
    // Example info.selectionText: "Movie night tomorrow at 7 p.m."
    // For now it is printed by FastAPI; event timing is deliberately hardcoded.
    activeEvent = addTestingEvent(info.selectionText || "").finally(() => { activeEvent = null; });
    return activeEvent;
});
