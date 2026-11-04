import MESSAGE_TYPES from "../../shared/messageTypes.js";
import { useCallback, useEffect, useState } from "react";
import { acceptedImages, readImage } from "../utils/images.js";
import { getImageMessage } from "../utils/statusMessages.js";
import { Button } from "./Button.jsx";
import { ImageDropZone } from "./ImageDropZone.jsx";

// snapshot is read-only display state; null while loading.
export function ImageUpload({ snapshot, refresh, browseInTab = false }) {
    const [file, setFile] = useState(/** @type {File | null} */ (null));
    const [pending, setPending] = useState(false);
    const [error, setError] = useState("");
    const [preview, setPreview] = useState("");
    const status = snapshot?.imageStatus;
    const backgroundPending = snapshot?.imageState.pending && status?.pending;
    const busy = !snapshot || pending || backgroundPending;
    const message = getImageMessage(snapshot, pending);

    // Browse, drop, and paste all enter through the same validation path.
    const chooseFiles = useCallback(files => {
        if (busy) return;
        const selected = Array.from(files || []);
        if (!selected.length) return;
        setError("");
        setFile(null);
        setPreview("");
        if (selected.length !== 1) {
            setError("Choose one image at a time.");
            return;
        }
        const next = selected[0];
        if (!acceptedImages.includes(next.type)) {
            setError("Choose a PNG, JPEG, or WebP image.");
        } else if (!next.size || next.size > 10 * 1024 * 1024) {
            setError("Choose an image between 1 byte and 10 MB.");
        } else {
            setFile(next);
        }
    }, [busy]);

    // Read only locally for the preview; changing selection never uploads a file.
    useEffect(() => {
        let cancelled = false;
        setPreview("");
        if (file) readImage(file).then(value => {
            if (!cancelled) setPreview(value);
        }).catch(error => {
            if (!cancelled) setError(error.message);
        });
        return () => { cancelled = true; };
    }, [file]);

    useEffect(() => {
        const onPaste = event => {
            if (busy) return;
            // Clipboard screenshots are exposed as file items; no clipboard permission needed.
            const images = Array.from(event.clipboardData?.items || [])
                .filter(item => item.kind === "file")
                .map(item => item.getAsFile()).filter(Boolean);
            if (!images.length) return;
            event.preventDefault();
            chooseFiles(images);
        };
        window.addEventListener("paste", onPaste);
        return () => window.removeEventListener("paste", onPaste);
    }, [busy, chooseFiles]);

    async function openUploader() {
        try {
            // A toolbar popup can disappear when Finder takes focus; a tab stays alive.
            await browser.tabs.create({ url: browser.runtime.getURL("popup/index.html?upload=1") });
        } catch (error) {
            setError(`Could not open image uploader: ${error.message}`);
        }
    }

    async function upload() {
        if (!file || busy) return;
        setPending(true);
        setError("");
        try {
            if (!file.size || file.size > 10 * 1024 * 1024) throw new Error("Choose an image between 1 byte and 10 MB.");
            if (!acceptedImages.includes(file.type)) throw new Error("Choose a PNG, JPEG, or WebP image.");
            const dataUrl = await readImage(file);
            // The background owns the request if the React popup closes.
            await browser.runtime.sendMessage({ type: MESSAGE_TYPES.UPLOAD_IMAGE, dataUrl, filename: file.name });
        } catch (error) {
            setError(error.message);
        } finally {
            setPending(false);
            await refresh();
        }
    }
    return <>
        <ImageDropZone file={file} preview={preview} busy={busy} chooseFiles={chooseFiles}
            onBrowse={browseInTab ? openUploader : undefined}
            onError={setError} onRemove={() => { setFile(null); setPreview(""); setError(""); }} />
        <Button id="upload-image-btn" disabled={busy || !file} onClick={upload}>Upload image</Button>
        <p id="image-status" role={error ? "alert" : "status"} className="text-xs text-slate-500">{error || message}</p>
    </>;
}
