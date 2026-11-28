import MESSAGE_TYPES from "../../shared/messageTypes.js";
import { useState } from "react";
import { getAuthMessage, getEventMessage } from "../utils/statusMessages.js";
import { Button } from "./Button.jsx";

// snapshot is read-only display state; null while loading.
export function CalendarControls({ snapshot, refresh }) {
    const [pending, setPending] = useState(null);
    const [error, setError] = useState("");
    const connection = snapshot?.connection;
    const busy = !snapshot || !!pending || connection.authPending || connection.eventPending;
    const authMessage = getAuthMessage(snapshot, pending);
    const eventMessage = getEventMessage(snapshot);

    async function run(type) {
        setPending(type);
        setError("");
        try {
            await browser.runtime.sendMessage({ type });
        } catch (error) {
            setError(error.message);
        } finally {
            setPending(null);
            await refresh();
        }
    }
    return <>
        <Button id="connect-btn" disabled={busy} onClick={() => run(MESSAGE_TYPES.CONNECT_GOOGLE)}>
            {connection?.connected ? "Reconnect Google Calendar" : "Connect Google Calendar"}
        </Button>
        {/* Audio support is not implemented yet.
        <Button id="audio-btn" disabled={busy}>
            Send Audio Test Btn Placeholder
        </Button>
        */}
        <p id="status" role="status" className="text-xs text-slate-500">{authMessage}</p>
        {eventMessage && <p id="event-status" role="status" className="text-xs text-slate-500">{eventMessage}</p>}
        {error && <p role="alert" className="text-xs text-slate-500">{error}</p>}
    </>;
}
