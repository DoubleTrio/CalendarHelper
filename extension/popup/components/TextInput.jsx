import { useState } from "react";
import MESSAGE_TYPES from "../../shared/messageTypes.js";
import { Button } from "./Button.jsx";
import { LoadingBar } from "./LoadingBar.jsx";

export function TextInput({ status, connected }) {
    const [text, setText] = useState("");
    const [pending, setPending] = useState(false);
    const [result, setResult] = useState(null);
    const message = result || status;
    const busy = pending || !!status?.pending;

    async function send(event) {
        event.preventDefault();
        if (busy || !connected || !text.trim()) return;
        setPending(true);
        setResult(null);
        try {
            setResult(await browser.runtime.sendMessage({ type: MESSAGE_TYPES.SEND_TEXT, text }));
        } catch (error) {
            setResult({ ok: false, message: error.message });
        } finally {
            setPending(false);
        }
    }

    return <form onSubmit={send} className="space-y-3">
        <LoadingBar active={busy} />
        <label htmlFor="backend-text" className="text-sm font-semibold">Add events from text</label>
        <textarea id="backend-text" rows={4} maxLength={20000} value={text} disabled={busy}
            placeholder="Paste or type event details here..."
            className="w-full rounded-lg border border-slate-400 bg-white p-3 pl-4 text-sm"
            onChange={event => { setText(event.target.value); setResult(null); }} />
        {!connected && <p className="text-xs text-slate-500">Connect Google Calendar to review events.</p>}
        <Button id="send-text-btn" type="submit" disabled={busy || !connected || !text.trim()}>
            {busy ? "Preparing review..." : "Review events"}
        </Button>
        <p id="text-status" role={message?.ok === false ? "alert" : "status"} className="text-xs text-slate-500">
            {!busy && message?.ok === false ? message.message : ""}
        </p>
    </form>;
}
