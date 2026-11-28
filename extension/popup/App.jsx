import { TextInput } from "./components/TextInput.jsx";
import { CalendarControls } from "./components/CalendarControls.jsx";
import { ImageUpload } from "./components/ImageUpload.jsx";
import { useExtensionStatus } from "./hooks/useExtensionStatus.js";

export function App() {
    // The shared display snapshot feeds the controls without exposing Google credentials.
    const { snapshot, error, refresh } = useExtensionStatus();
    return <main className="min-w-0 p-5 space-y-5">
        <header className="space-y-1">
            <h1 className="text-xl font-bold tracking-tight">Calendar Assistant</h1>
            <p className="text-sm text-slate-500">Create Google Calendar events from your browser.</p>
        </header>
        {!snapshot && !error && <p role="status">Loading connection status...</p>}
        {error && <p role="alert">Could not load extension status: {error}</p>}
        <CalendarControls snapshot={snapshot} refresh={refresh} />
        <TextInput status={snapshot?.textStatus} connected={!!snapshot?.connection.connected} />
        <ImageUpload snapshot={snapshot} refresh={refresh} browseInTab />
    </main>;
}
