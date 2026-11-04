import { useRef, useState } from "react";
import { acceptedImages } from "../utils/images.js";

// Selection UI only; validation and upload state belong to ImageUpload.
export function ImageDropZone({ file, preview, busy, chooseFiles, onError, onRemove, onBrowse }) {
    const [dragging, setDragging] = useState(false);
    const fileInput = useRef(null);
    return (
        <section id="image-drop-zone" tabIndex={0} aria-label="Select an image by dropping, pasting, or browsing"
            aria-describedby="image-help" aria-busy={!!busy}
            className={`rounded-lg border-2 border-dashed p-4 text-center space-y-3 focus:outline-2 focus:outline-blue-600 ${dragging ? "border-blue-600 bg-blue-50" : "border-slate-400 bg-white"}`}
            onDragOver={event => {
                event.preventDefault();
                event.dataTransfer.dropEffect = busy ? "none" : "copy";
                if (!busy) setDragging(true);
            }}
            onDragLeave={event => {
                if (!event.currentTarget.contains(event.relatedTarget)) setDragging(false);
            }}
            onDrop={event => {
                event.preventDefault();
                setDragging(false);
                if (busy) return;
                if (!event.dataTransfer.files?.length) {
                    onError("Drop an image file. For a webpage image, use Send image to backend or save it first.");
                    return;
                }
                chooseFiles(event.dataTransfer.files);
            }}>
            <p className="text-sm font-semibold">Drop an image, paste with ⌘V, or browse</p>
            <p id="image-help" className="text-xs text-slate-500">PNG, JPEG, or WebP · up to 10 MB. Ctrl+V also works.</p>
            <input ref={fileInput} id="image-file" type="file" accept={acceptedImages.join(",")} hidden
                disabled={!!busy} onChange={event => {
                    chooseFiles(event.target.files);
                    event.target.value = "";
                }} />
            <button id="browse-image-btn" type="button" disabled={!!busy}
                className="rounded-lg border border-blue-600 px-4 py-2 text-sm font-semibold text-blue-600 disabled:opacity-50"
                onClick={() => onBrowse ? onBrowse() : fileInput.current?.click()}>
                {onBrowse ? "Browse images in a tab" : "Browse images"}
            </button>
            {onBrowse && <p className="text-xs text-slate-500">Browse opens a tab so the file picker won’t close this uploader.</p>}
            {file && <div className="space-y-2">
                {preview && <img src={preview} alt="Selected image preview" className="mx-auto max-h-40 max-w-full rounded-lg object-contain" />}
                <p className="break-all text-xs text-slate-600">{file.name || "Pasted image"} · {(file.size / 1024).toFixed(1)} KB</p>
                <button type="button" disabled={!!busy} className="text-xs text-blue-600 underline disabled:opacity-50"
                    onClick={onRemove}>Remove image</button>
            </div>}
        </section>
    );
}
