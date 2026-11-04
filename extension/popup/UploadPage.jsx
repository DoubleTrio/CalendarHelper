import { ImageUpload } from "./components/ImageUpload.jsx";
import { useExtensionStatus } from "./hooks/useExtensionStatus.js";

// Extension tab page
export function UploadPage() {
    const { snapshot, error, refresh } = useExtensionStatus();
    return <main className="mx-auto max-w-lg p-5 space-y-5">
        <header className="space-y-1">
            <h1 className="text-xl font-bold">Upload an image</h1>
            <p className="text-sm text-slate-500">Choose an image, check its preview, then upload it. Keep this tab open until the upload starts.</p>
        </header>
        {error && <p role="alert">Could not load extension status: {error}</p>}
        <ImageUpload snapshot={snapshot} refresh={refresh} />
    </main>;
}
