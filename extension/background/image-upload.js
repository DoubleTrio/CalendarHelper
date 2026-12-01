 const IMAGE_MENU_ID = "send-image-to-backend";
/** @type {Promise<void> | null} */
let activeImageUpload = null;

// Stream remote downloads so a huge response is stopped before it fills memory.
async function downloadImage(url) {
    const response = await fetch(url, { credentials: "omit", signal: AbortSignal.timeout(30000) });
    if (!response.ok) throw new Error("Cannot download this image. Save it and use Upload image instead.");
    if (Number(response.headers.get("Content-Length")) > MAX_IMAGE_BYTES) {
        throw new Error("Image exceeds 10 MB.");
    }
    const reader = response.body.getReader();
    const chunks = [];
    let size = 0;
    try {
        while (true) {
            const { value, done } = await reader.read();
            if (done) break;
            size += value.byteLength;
            if (size > MAX_IMAGE_BYTES) {
                await reader.cancel();
                throw new Error("Image exceeds 10 MB.");
            }
            chunks.push(value);
        }
    } finally {
        reader.releaseLock();
    }
    return new Blob(chunks, { type: response.headers.get("Content-Type") || "application/octet-stream" });
}

// true = add the event to Google Calendar as soon as the flyer has been read.
// TODO: once the popup has an "Add to calendar" confirmation step, set this to false so the user can check/edit the event first.
const AUTO_ADD_FLYER_EVENTS = true;

// One line describing what the models read, for the status text.
/** @param {FlyerEvent} ev @returns {string} */
function describeFlyerEvent(ev) {
    const cal = ev.calendar || {};
    const when = cal.start_date ? `${cal.start_date}${cal.start_time ? " " + cal.start_time : " (all day)"}` : "no date found";
    const notes = (cal.warnings || []).join("; ").slice(0, 200);
    return `Read “${ev.title || "untitled"}”: ${when}${ev.location ? ", " + ev.location : ""}.${notes ? " Note: " + notes : ""}`;
}

// Adds one flyer event to the user's Google Calendar and returns the message to show.
// Throws if the flyer had no readable date/time or the Google session is missing/expired.
/** @param {FlyerEvent} flyerEvent @returns {Promise<string>} */
async function addFlyerEventToCalendar(flyerEvent) {
    const body = flyerEventToGoogleEvent(flyerEvent);
    const session = await getSession();
    if (!session) throw new Error("Please connect Google Calendar first.");
    const response = await createGoogleCalendarEvent(session.accessToken, body);
    if (response.status === 401) {
        await browser.storage.session.remove("calendarSession");
        await browser.storage.local.set({
            authStatus: { pending: false, message: "Google session expired. Please reconnect." }
        });
        throw new Error("Google session expired. Please reconnect.");
    }
    return `Added “${body.summary}” to your calendar.`;
}

/** @param {() => Promise<{blob: Blob, filename: string}>} load */
async function runImageUpload(load) {
    try {
        await browser.storage.local.set({ imageStatus: { pending: true, message: "Sending image to backend..." } });
        const { blob, filename } = await load();
        const result = await uploadImage(blob, filename);
        let message = `Image received: ${result.format}, ${result.width} x ${result.height}.`;
        if (result.event) {                                       // the backend also read the flyer
            // Keep the details for the popup (session storage is cleared when the browser closes).
            await browser.storage.session.set({ flyerEvent: result.event });
            message = describeFlyerEvent(result.event);
            if (AUTO_ADD_FLYER_EVENTS) {
                try {
                    message += " " + await addFlyerEventToCalendar(result.event);
                } catch (error) {
                    message += ` Could not add it: ${error.message}`;
                }
            }
        }
        await browser.storage.local.set({ imageStatus: { pending: false, message } });
        console.log("[Images] Backend verified the image.");
    } catch (error) {
        await browser.storage.local.set({ imageStatus: {
            pending: false, message: `Image upload failed: ${error.message}`
        } });
    }
}

// Firefox messaging uses serializable data, so the popup sends a base64 data URL
browser.runtime.onMessage.addListener(message => {
    if (message.type === MESSAGE_TYPES.GET_IMAGE_STATE) return Promise.resolve({ pending: !!activeImageUpload });
    if (message.type !== MESSAGE_TYPES.UPLOAD_IMAGE) return;
    if (!activeImageUpload) {
        activeImageUpload = runImageUpload(async () => {
            if (typeof message.dataUrl !== "string" || !message.dataUrl.startsWith("data:image/") ||
                message.dataUrl.length > Math.ceil(MAX_IMAGE_BYTES * 4 / 3) + 256) {
                throw new Error("Invalid image upload or image exceeds 10 MB.");
            }
            const blob = await (await fetch(message.dataUrl)).blob();
            return { blob, filename: message.filename || "upload" };
        }).finally(() => { activeImageUpload = null; });
    }
    return activeImageUpload;
});

// Sends the image to the backend using the context menu -- aka right-click on image
browser.menus.onClicked.addListener(info => {
    if (info.menuItemId !== IMAGE_MENU_ID || activeImageUpload) return;
    let url;
    try {
        url = new URL(info.srcUrl);
        if (!["https:", "http:"].includes(url.protocol)) throw new Error("unsupported URL");
    } catch {
        return browser.storage.local.set({ imageStatus: {
            pending: false,
            message: "Save this image and use Upload image. Temporary/blob/local image URLs are not supported."
        } });
    }
    const permission = browser.permissions.request({ origins: [`${url.protocol}//${url.hostname}/*`] });
    activeImageUpload = runImageUpload(async () => {
        if (!await permission) throw new Error("Image site permission was declined. You can upload a saved image instead.");
        return { blob: await downloadImage(url.href), filename: "context-image" };
    }).finally(() => { activeImageUpload = null; });
    return activeImageUpload;
});
