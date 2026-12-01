import { useCallback, useEffect, useState } from "react";
import MESSAGE_TYPES from "../shared/messageTypes.js";
import { ClarificationForm } from "./components/ClarificationForm.jsx";
import { EventReviewForm } from "./components/EventReviewForm.jsx";
import { LoadingBar } from "./components/LoadingBar.jsx";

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
    return <main className="mx-auto max-w-6xl space-y-6 p-5 sm:p-8">
        <LoadingBar active={(!draft && !error) || busy || draft?.status === "parsing" || draft?.status === "saving"} />
        <header className="space-y-2">
            <p className="text-sm font-medium text-blue-700">Calendar Assistant</p>
            <h1 className="text-2xl font-bold tracking-tight">Review your events</h1>
            {(draft?.status === "no_event" || draft?.status === "clarification") && <p className="text-sm text-slate-500">{draft.status === "no_event"
                ? "No calendar events were found in your text."
                : "Answer the questions below so we can identify the event details."}</p>}
        </header>
        {error && <p role="alert" className="rounded-lg bg-red-50 p-3 text-sm text-red-800">{error}</p>}
        {draft && <>
            {draft.text && <details className="rounded-xl border border-slate-200 bg-white p-4">
                <summary className="cursor-pointer text-sm font-medium">Your original text</summary>
                <p className="mt-3 whitespace-pre-wrap break-words text-sm">{draft.text}</p>
                <p className="mt-3 text-xs text-slate-500">Timezone: {draft.context.timeZone}</p>
            </details>}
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
            {draft.status === "no_event" && <section className="overflow-hidden rounded-xl border border-slate-200 bg-white">
                <h2 role="status" className="border-b border-slate-200 bg-slate-100 px-5 py-4 text-center font-semibold">No events detected</h2>
                <div className="space-y-2 px-6 py-10 text-center">
                    <p className="font-medium">There are no events to review.</p>
                    <p className="text-sm text-slate-500">Nothing was added to your calendar. Submit new text with an activity, date, and time.</p>
                </div>
            </section>}
            {["error", "save_error"].includes(draft.status) && <p role="alert" className="rounded-xl bg-red-50 p-5 text-sm text-red-800">{draft.error}</p>}
        </>}
    </main>;
}
