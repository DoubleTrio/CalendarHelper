import { TextInput } from "./components/TextInput.jsx";
import { CalendarControls } from "./components/CalendarControls.jsx";
import { ImageUpload } from "./components/ImageUpload.jsx";
import { useExtensionStatus } from "./hooks/useExtensionStatus.js";

export function App() {
    // The shared display snapshot feeds the controls without exposing Google credentials.
    const { snapshot, error, refresh } = useExtensionStatus();
    const subdomain = new URL(browser.identity.getRedirectURL()).hostname.split(".")[0];
    return <main className="p-5 space-y-5">
        <header className="space-y-1">
            <h1 className="text-xl font-bold tracking-tight">Calendar Assistant</h1>
            <p className="text-sm text-slate-500">Create Google Calendar events from your browser.</p>
        </header>
        {!snapshot && !error && <p role="status">Loading connection status...</p>}
        {error && <p role="alert">Could not load extension status: {error}</p>}
        <CalendarControls snapshot={snapshot} refresh={refresh} />
        <TextInput status={snapshot?.textStatus} connected={!!snapshot?.connection.connected} />
        <ImageUpload snapshot={snapshot} refresh={refresh} browseInTab />
        <p id="redirect-url" className="break-all rounded-lg bg-slate-100 p-2 font-mono text-xs text-slate-600">
            {`http://127.0.0.1/mozoauth2/${subdomain}`}
        </p>
    </main>;
}
