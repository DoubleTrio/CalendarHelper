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

/** @param {() => Promise<{blob: Blob, filename: string}>} load */
async function runImageUpload(load) {
    try {
        await browser.storage.local.set({ imageStatus: { pending: true, message: "Sending image to backend..." } });
        const { blob, filename } = await load();
        const result = await uploadImage(blob, filename);
        await browser.storage.local.set({ imageStatus: {
            pending: false,
            message: `Image received: ${result.format}, ${result.width} x ${result.height}.`
        } });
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
