import { useState } from "react";
import CalendarEvents from "../../shared/calendarEvents.js";
import { eventToForm, formToEvent } from "../utils/eventForms.js";
import { EventEditor } from "./EventEditor.jsx";
import { Button } from "./Button.jsx";

export function EventReviewForm({ draft, busy, onConfirm, onCancel }) {
    const [forms, setForms] = useState(() => draft.events.map(eventToForm));
    const [error, setError] = useState("");
    async function submit(event) {
        event.preventDefault();
        setError("");
        try { await onConfirm(CalendarEvents.validateEvents(forms.map(formToEvent))); }
        catch (error) { setError(error.message); }
    }
    return <form onSubmit={submit} className="space-y-5">
        <fieldset disabled={busy} className="min-w-0 space-y-5">
            {forms.map((value, index) => <EventEditor key={index} index={index} value={value}
                referenceTime={draft.context.referenceTime}
                onChange={next => setForms(forms.map((form, i) => i === index ? next : form))} />)}
        </fieldset>
        {error && <p role="alert" className="rounded-lg bg-red-50 p-3 text-sm text-red-800">{error}</p>}
        <p className="text-sm text-slate-500">Nothing is added until you confirm. Check every event, including its timezone and repeat settings.</p>
        <div className="flex flex-wrap gap-3">
            <Button id="confirm-events" type="submit" disabled={busy}>{busy ? "Saving..." : `Confirm and add ${forms.length === 1 ? "event" : `${forms.length} events`}`}</Button>
            <button type="button" disabled={busy} onClick={onCancel} className="rounded-lg border border-slate-300 px-4 py-2 text-sm">Cancel</button>
        </div>
    </form>;
}
