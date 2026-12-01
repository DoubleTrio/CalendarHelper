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

async function sendTypedText(text) {
    await browser.storage.local.set({ textStatus: { pending: true, message: "Preparing your review..." } });
    let result;
    try { result = await prepareReview(text); }
    catch (error) { result = { ok: false, message: error.message }; }
    await browser.storage.local.set({ textStatus: { ...result, pending: false } });
    return result;
}

async function addSelectedText(text) {
    const result = await sendTypedText(text);
    await browser.storage.local.set({ eventStatus: { pending: false, message: result.message } });
}

// Example: sendMessage({ type: MESSAGE_TYPES.CONNECT_GOOGLE }) starts or joins one sign-in.
// Share each in-progress Promise to prevent duplicate windows or simultaneous POSTs.
browser.runtime.onMessage.addListener(
    /** @param {{type: string}} message */
    (message, sender) => {
        const reviewTypes = [MESSAGE_TYPES.GET_REVIEW, MESSAGE_TYPES.ANSWER_CLARIFICATION,
            MESSAGE_TYPES.CONFIRM_EVENTS, MESSAGE_TYPES.CANCEL_REVIEW];
        if (reviewTypes.includes(message.type)) {
            // Only our extension pages may read drafts or confirm them.
            if (!sender?.url?.startsWith(browser.runtime.getURL("popup/"))) {
                return Promise.resolve({ ok: false, message: "Open this review from the extension." });
            }
            if (message.type === MESSAGE_TYPES.GET_REVIEW) {
                return getReview(message.id).then(draft => ({ ok: true, draft }))
                    .catch(error => ({ ok: false, message: error.message }));
            }
            if (activeText || activeEvent || activeAuth) return Promise.resolve({ ok: false, message: "Another calendar request is running. Please wait." });
            const action = message.type === MESSAGE_TYPES.CONFIRM_EVENTS ? confirmReview
                : message.type === MESSAGE_TYPES.CANCEL_REVIEW ? cancelReview : answerClarification;
            activeText = action(message).then(draft => ({ ok: true, draft }))
                .catch(error => ({ ok: false, message: error.message }))
                .finally(async () => { activeText = null; await updateSelectionMenu(); });
            return activeText;
        }
        console.log("[Background] Message type:", message.type);
        if (message.type === MESSAGE_TYPES.SEND_TEXT) {
            if (activeText || activeEvent || activeAuth) return Promise.resolve({ ok: false, message: "A calendar request is already running." });
            activeText = sendTypedText(message.text).finally(async () => {
                activeText = null;
                await updateSelectionMenu();
            });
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
            if (!activeAuth) activeAuth = connectGoogle().finally(async () => {
                activeAuth = null;
                await updateSelectionMenu();
            });
            return activeAuth;
        }

    }
);


function createMenu(options) {
    return new Promise((resolve, reject) => {
        browser.menus.create(options, () => {
            const error = browser.runtime.lastError;
            if (error) reject(new Error(error.message));
            else resolve();
        });
    });
}


async function initializeMenus() {
    // Updates/reloads can retain an existing menu with this ID.
    await browser.menus.removeAll();
    await createMenu({
        id: IMAGE_MENU_ID,
        title: "Send image to backend",
        contexts: ["image"]
    });
    await createMenu({
        id: SELECTION_MENU_ID,
        title: "Add text to calendar",
        contexts: ["selection"],
        visible: true,
        enabled: !!await getSession()
    });
}

let menusReady = Promise.resolve();
browser.runtime.onInstalled.addListener(() => {
    // Serialize repeated lifecycle events so remove/create operations cannot race.
    menusReady = menusReady.then(initializeMenus).catch(error => {
        console.log("[Calendar background] Could not create context menus:", error.message);
    });
    return menusReady;
});

async function updateSelectionMenu() {
    try {
        await menusReady;
        const connected = !!await getSession();
        await browser.menus.update(SELECTION_MENU_ID, {
            visible: true,
            title: connected ? "Add text to calendar" : "Add text to calendar (connect Google first)",
            enabled: connected && !activeAuth && !activeEvent && !activeText
        });
    } catch (error) {
        console.log("[Calendar background] Could not update the selection menu:", error.message);
    }
}

browser.menus.onShown.addListener(async () => {
    await updateSelectionMenu();
    await browser.menus.refresh();
});

browser.menus.onClicked.addListener(info => {
    if (info.menuItemId !== SELECTION_MENU_ID || activeAuth || activeEvent || activeText) return;
    activeEvent = addSelectedText(info.selectionText || "").finally(async () => {
        activeEvent = null;
        await updateSelectionMenu();
    });
    return activeEvent;
});
