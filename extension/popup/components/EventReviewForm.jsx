import { useState } from "react";
import CalendarEvents from "../../shared/calendarEvents.js";
import { eventToForm, formToEvent } from "../utils/eventForms.js";
import { EventEditor } from "./EventEditor.jsx";
import { EventList } from "./EventList.jsx";
import { Button } from "./Button.jsx";

export function EventReviewForm({ draft, busy, onConfirm, onCancel }) {
    const [forms, setForms] = useState(() => draft.events.map(eventToForm));
    const [selected, setSelected] = useState(0);
    const [error, setError] = useState("");
    async function submit(event) {
        event.preventDefault();
        setError("");
        const events = [];
        for (let index = 0; index < forms.length; index++) {
            try { events.push(CalendarEvents.validateEvents([formToEvent(forms[index])])[0]); }
            catch (error) {
                setSelected(index);
                setError(`Event ${index + 1}: ${error.message}`);
                return;
            }
        }
        try { await onConfirm(events); }
        catch (error) { setError(error.message); }
    }
    return <form onSubmit={submit} className="space-y-5">
        <div className="overflow-hidden rounded-xl border border-slate-200 bg-white">
            <p role="status" className="border-b border-blue-200 bg-blue-50 px-5 py-4 text-center text-sm font-semibold text-blue-700">
                {forms.length} {forms.length === 1 ? "event detected — review it" : "events detected — review each"} before adding to Google Calendar
            </p>
            <div className="grid min-w-0 lg:grid-cols-[16rem_minmax(0,1fr)]">
                <EventList forms={forms} selected={selected} onSelect={setSelected} disabled={busy} />
                <div className="min-w-0 p-4 sm:p-6">
                    <fieldset disabled={busy} className="min-w-0">
                        <EventEditor key={selected} index={selected} value={forms[selected]}
                            referenceTime={draft.context.referenceTime}
                            onChange={next => setForms(forms.map((form, i) => i === selected ? next : form))} />
                    </fieldset>
                </div>
            </div>
        </div>
        {error && <p role="alert" className="rounded-lg bg-red-50 p-3 text-sm text-red-800">{error}</p>}
        <div className="flex flex-wrap gap-3">
            <Button id="confirm-events" type="submit" disabled={busy}>{busy ? "Saving..." : `Confirm and add ${forms.length === 1 ? "event" : `${forms.length} events`}`}</Button>
            <button type="button" disabled={busy} onClick={onCancel} className="rounded-lg border border-slate-300 px-4 py-2 text-sm">Cancel</button>
        </div>
    </form>;
}
