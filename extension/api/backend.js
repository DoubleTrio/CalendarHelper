const BACKEND_BASE_URL = "http://127.0.0.1:8000";
const backendApi = axios.create({ baseURL: BACKEND_BASE_URL, timeout: 15000, withCredentials: false });
const MAX_IMAGE_BYTES = 10 * 1024 * 1024;

/**
 * @typedef {Object} ImageUploadResponse
 * @property {"received"} status
 * @property {number} bytes
 * @property {"PNG" | "JPEG" | "WEBP"} format
 * @property {number} width
 * @property {number} height
 */

/** @returns {{referenceTime: string, timeZone: string}} */
function getEventContext() {
    return {
        referenceTime: new Date().toISOString(),
        timeZone: Intl.DateTimeFormat().resolvedOptions().timeZone
    };
}

// Text that is sent by the context menu or the popup textbox
/**
 * @typedef {{status: typeof SCHEDULING_STATUS[keyof typeof SCHEDULING_STATUS], events: CalendarEventInput[], clarifications: string[], assumptions?: string[]}} SchedulingResponse
 */
/** @param {string} text @returns {Promise<SchedulingResponse>} */
async function postTextToBackend(text, context = getEventContext()) {
    if (typeof text !== "string" || !text.trim()) throw new Error("Enter text.");
    if (text.length > 20000) throw new Error("Use at most 20,000 characters.");
    try {
        const response = await backendApi.post("/text", { text, ...context }, { timeout: 70000 });
        return response.data;
    } catch (error) {
        if (error.response) {
            const detail = error.response.data?.detail;
            throw new Error(typeof detail === "string" ? detail : `Text scheduling failed (${error.response.status}).`);
        }
        throw new Error("Cannot reach the backend. Check that the server is running.");
    }
}

// Image upload done by the popup and right-click image
/**
 * @param {Blob} blob Image bytes.
 * @param {string} filename Filename sent with the multipart upload.
 * @returns {Promise<ImageUploadResponse>} Image metadata.
 */
async function uploadImage(blob, filename) {
    if (!blob.size || blob.size > MAX_IMAGE_BYTES) {
        throw new Error("Choose a nonempty image no larger than 10 MB.");
    }
    const form = new FormData();
    form.append("image", blob, filename);
    const context = getEventContext();
    form.append("referenceTime", context.referenceTime);
    form.append("timeZone", context.timeZone);
    try {
        const response = await backendApi.post("/image", form, {
            timeout: 30000,
            headers: { "Content-Type": false }
        });
        return response.data;
    } catch (error) {
        if (error.response) {
            throw new Error(error.response.data?.detail || `Image upload failed (${error.response.status}).`);
        }
        throw new Error("Cannot reach the backend.");
    }
}

// Text that is sent by the context menu or the popup textbox
async function uploadAudio() {
    try {
        await backendApi.post("/audio", { text, ...getEventContext() });
    } catch (error) {
        throw new Error("Cannot reach the backend.");
    }
}
