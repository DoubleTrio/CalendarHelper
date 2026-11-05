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
    const eventMessage = getEventMessage(snapshot, pending);

    async function run(type) {
        setPending(type);
        setError("");
        try {
            console.log("[React popup] Requesting:", type);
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
            Connect Google Calendar
        </Button>
        <Button id="audio-btn" disabled={busy} onClick={() => run(MESSAGE_TYPES.CONNECT_GOOGLE)}>
            Send Audio Test Btn Placeholder
        </Button>
        {connection?.connected && <Button id="test-event-btn" disabled={busy} onClick={() => run(MESSAGE_TYPES.ADD_TESTING_EVENT)}>
            Add Testing Calendar — tomorrow at 2 p.m.
        </Button>}
        {eventMessage && <p id="event-status" role="status" className="text-xs text-slate-500">{eventMessage}</p>}
        <p id="status" role="status" className="text-xs text-slate-500">{authMessage}</p>
        {error && <p role="alert" className="text-xs text-slate-500">{error}</p>}
    </>;
}
