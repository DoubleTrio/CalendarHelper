import { useState } from "react";
import MESSAGE_TYPES from "../../shared/messageTypes.js";
import { Button } from "./Button.jsx";

export function TextInput({ status }) {
    const [text, setText] = useState("");
    const [pending, setPending] = useState(false);
    const [result, setResult] = useState(null);
    const message = result || status;

    async function send(event) {
        event.preventDefault();
        if (pending || !text.trim()) return;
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
        <label htmlFor="backend-text" className="text-sm font-semibold">Send text to backend</label>
        <textarea id="backend-text" rows={4} maxLength={20000} value={text} disabled={pending}
            placeholder="Paste or type event details here..."
            className="w-full rounded-lg border border-slate-400 bg-white p-3 pl-4 text-sm"
            onChange={event => { setText(event.target.value); setResult(null); }} />
        <p className="text-xs text-slate-500">Prints text in the server terminal. No event is created.</p>
        <Button id="send-text-btn" type="submit" disabled={pending || !text.trim()}>
            {pending ? "Sending text..." : "Send text"}
        </Button>
        <p id="text-status" role={message?.ok === false ? "alert" : "status"} className="text-xs text-slate-500">
            {pending ? "Sending text to backend..." : message?.message || ""}
        </p>
    </form>;
}
