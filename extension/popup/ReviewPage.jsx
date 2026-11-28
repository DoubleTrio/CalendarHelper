import { useCallback, useEffect, useState } from "react";
import MESSAGE_TYPES from "../shared/messageTypes.js";
import { ClarificationForm } from "./components/ClarificationForm.jsx";
import { EventReviewForm } from "./components/EventReviewForm.jsx";

export function ReviewPage({ id }) {
    const [draft, setDraft] = useState(null);
    const [error, setError] = useState("");
    const [busy, setBusy] = useState(false);
    const refresh = useCallback(async () => {
        const result = await browser.runtime.sendMessage({ type: MESSAGE_TYPES.GET_REVIEW, id });
        if (!result?.ok) throw new Error(result?.message || "Could not load this review.");
        return result.draft;
    }, [id]);

    useEffect(() => {
        let mounted = true;
        const update = () => refresh().then(value => { if (mounted) setDraft(value); })
            .catch(error => { if (mounted) setError(error.message); });
        const changed = (changes, area) => { if (area === "session" && changes[`eventReview:${id}`]) update(); };
        browser.storage.onChanged.addListener(changed);
        update();
        return () => { mounted = false; browser.storage.onChanged.removeListener(changed); };
    }, [id, refresh]);

    async function act(type, extra = {}) {
        if (busy) return;
        setBusy(true);
        setError("");
        try {
            const result = await browser.runtime.sendMessage({ type, id, revision: draft.revision, ...extra });
            if (!result?.ok) throw new Error(result?.message || "Could not complete this request.");
            setDraft(result.draft);
        } catch (error) { setError(error.message); }
        finally { setBusy(false); }
    }
    const cancel = () => act(MESSAGE_TYPES.CANCEL_REVIEW);
    return <main className="mx-auto max-w-3xl space-y-6 p-5 sm:p-8">
        <header className="space-y-2">
            <p className="text-sm font-medium text-blue-700">Calendar Assistant</p>
            <h1 className="text-2xl font-bold tracking-tight">Review your events</h1>
            <p className="text-sm text-slate-500">Check the details before adding them to Google Calendar.</p>
        </header>
        {error && <p role="alert" className="rounded-lg bg-red-50 p-3 text-sm text-red-800">{error}</p>}
        {!draft && !error && <p role="status">Loading your review...</p>}
        {draft && <>
            {draft.text && <details className="rounded-xl border border-slate-200 bg-white p-4">
                <summary className="cursor-pointer text-sm font-medium">Your original text</summary>
                <p className="mt-3 whitespace-pre-wrap break-words text-sm">{draft.text}</p>
                <p className="mt-3 text-xs text-slate-500">Timezone: {draft.context.timeZone}. Relative dates use the time you originally submitted this text.</p>
            </details>}
            {draft.status === "parsing" && <p role="status">Reading your text and checking the event details...</p>}
            {draft.status === "clarification" && <ClarificationForm key={draft.revision} questions={draft.questions} busy={busy}
                onAnswer={answers => act(MESSAGE_TYPES.ANSWER_CLARIFICATION, { answers })} onCancel={cancel} />}
            {draft.status === "ready" && <>
                {!!draft.assumptions.length && <aside className="rounded-lg bg-blue-50 p-4 text-sm">
                    <h2 className="font-medium">Please check these assumptions</h2>
                    <ul className="mt-2 list-disc space-y-1 pl-5">{draft.assumptions.map((item, index) => <li key={index}>{item}</li>)}</ul>
                </aside>}
                <EventReviewForm key={`${draft.id}:${draft.revision}`} draft={draft} busy={busy}
                    onConfirm={events => act(MESSAGE_TYPES.CONFIRM_EVENTS, { events })} onCancel={cancel} />
            </>}
            {draft.status === "saving" && <p role="status">Saving your confirmed events. Keep this tab open. If this message remains after an extension restart, check Google Calendar before submitting again.</p>}
            {draft.status === "saved" && <p role="status" className="rounded-xl bg-emerald-50 p-5 font-medium text-emerald-800">{draft.message} You can close this tab.</p>}
            {draft.status === "cancelled" && <p role="status">Review cancelled. Nothing was added. You can close this tab.</p>}
            {draft.status === "no_event" && <p role="status">No scheduling event was found. Nothing was added. Submit new text with an activity, date, and time.</p>}
            {["error", "save_error"].includes(draft.status) && <p role="alert" className="rounded-xl bg-red-50 p-5 text-sm text-red-800">{draft.error}</p>}
        </>}
    </main>;
}
