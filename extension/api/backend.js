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

// Text that is sent by the context menu or the popup textbox
/** @param {string} text @returns {Promise<void>} */
async function postTextToBackend(text) {
    if (typeof text !== "string" || !text.trim()) throw new Error("Enter some text first.");
    if (text.length > 20000) throw new Error("Use at most 20,000 characters.");
    try {
        await backendApi.post("/text", { text });
    } catch (error) {
        if (error.response) throw new Error(`Backend rejected the text (${error.response.status}).`);
        throw new Error("Cannot reach the backend. Start FastAPI on 127.0.0.1:8000 and try again.");
    }
}

// Multipart image upload shared by the popup and right-click image workflow.
/**
 * @param {Blob} blob Image bytes (a File is also accepted).
 * @param {string} filename Filename sent with the multipart upload.
 * @returns {Promise<ImageUploadResponse>} Verified image metadata from FastAPI.
 */
async function uploadImage(blob, filename) {
    if (!blob.size || blob.size > MAX_IMAGE_BYTES) {
        throw new Error("Choose a nonempty image no larger than 10 MB.");
    }
    const form = new FormData();
    form.append("image", blob, filename);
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
        throw new Error("Cannot reach the backend. Start FastAPI on 127.0.0.1:8000 and try again.");
    }
}
