// Drafts live in session storage so closing the popup never approves an event.
const reviewKey = id => {
    if (typeof id !== "string" || !/^[a-f0-9-]{36}$/.test(id)) throw new Error("This review link is invalid.");
    return `eventReview:${id}`;
};

async function getReview(id) {
    const draft = (await browser.storage.session.get(reviewKey(id)))[reviewKey(id)];
    if (!draft) throw new Error("This review has expired. Submit your text again.");
    if (!activeText && !activeEvent && ["parsing", "saving"].includes(draft.status)) {
        const wasSaving = draft.status === "saving";
        draft.status = wasSaving ? "save_error" : "error";
        draft.error = wasSaving ? "Saving was interrupted. Some events may already exist. Check Google Calendar before creating them again."
            : "Reading your text was interrupted. Nothing was added. Submit your text again.";
        await saveReview(draft);
    }
    return draft;
}

async function saveReview(draft) {
    await browser.storage.session.set({ [reviewKey(draft.id)]: draft });
    return draft;
}

async function parseReview(draft) {
    draft.status = "parsing";
    draft.error = "";
    draft.revision++;
    await saveReview(draft);
    try {
        const source = draft.answers.length ? JSON.stringify({ originalText: draft.text, clarificationAnswers: draft.answers }) : draft.text;
        const schedule = await postTextToBackend(source, draft.context);
        if (schedule?.status === SCHEDULING_STATUS.READY && Array.isArray(schedule.clarifications) && !schedule.clarifications.length) {
            try { draft.events = CalendarEvents.validateEvents(schedule.events); }
            catch { throw new Error("The scheduling service returned invalid event details. Please revise your text and try again."); }
            draft.status = "ready";
            draft.assumptions = Array.isArray(schedule.assumptions) ? schedule.assumptions.filter(item => typeof item === "string").slice(0, 10).map(item => item.slice(0, 1000)) : [];
            draft.questions = [];
        } else if (schedule?.status === SCHEDULING_STATUS.NEEDS_CLARIFICATION && Array.isArray(schedule.clarifications) &&
                   Array.isArray(schedule.events) && !schedule.events.length &&
                   schedule.clarifications.length && schedule.clarifications.length <= 10 &&
                   schedule.clarifications.every(question => typeof question === "string" && question.trim() && question.length <= 500)) {
            draft.status = "clarification";
            draft.questions = schedule.clarifications;
            draft.events = [];
        } else if (schedule?.status === SCHEDULING_STATUS.NO_EVENT && Array.isArray(schedule.events) && !schedule.events.length &&
                   Array.isArray(schedule.clarifications) && !schedule.clarifications.length) {
            draft.status = "no_event";
            draft.events = [];
        } else {
            throw new Error("The scheduling service returned an invalid response. Please revise your text and try again.");
        }
    } catch (error) {
        draft.status = "error";
        draft.error = error.message.slice(0, 1000);
    }
    return saveReview(draft);
}

async function prepareReview(text) {
    if (!await getSession()) throw new Error("Please connect Google Calendar first.");
    if (typeof text !== "string" || !text.trim() || text.length > 20000) throw new Error("Enter between 1 and 20,000 characters.");
    const draft = { id: crypto.randomUUID(), revision: 0, text, context: getEventContext(),
        status: "parsing", events: [], questions: [], assumptions: [], answers: [], error: "", added: 0 };
    await saveReview(draft);
    await browser.tabs.create({ url: browser.runtime.getURL(`popup/index.html?review=${draft.id}`) });
    await parseReview(draft);
    return { ok: true, message: "Review your event details in the opened tab. Nothing has been added yet." };
}

async function answerClarification(message) {
    const draft = await getReview(message.id);
    if (draft.status !== "clarification" || draft.revision !== message.revision) throw new Error("This review changed. Reload it before answering.");
    if (!Array.isArray(message.answers) || message.answers.length !== draft.questions.length ||
        message.answers.some(answer => typeof answer !== "string" || !answer.trim() || answer.length > 2000)) {
        throw new Error("Answer each question using at most 2,000 characters.");
    }
    draft.answers.push(...draft.questions.map((question, index) => ({ question, answer: message.answers[index] })));
    if (JSON.stringify({ originalText: draft.text, clarificationAnswers: draft.answers }).length > 20000) {
        throw new Error("This conversation is too long. Start again with a shorter, complete request.");
    }
    return parseReview(draft);
}

async function confirmReview(message) {
    const draft = await getReview(message.id);
    if (draft.status === "saved") return draft; // Double clicks never insert twice.
    if (draft.status !== "ready" || draft.revision !== message.revision) throw new Error("This review changed or was already submitted. Reload it before continuing.");
    const events = CalendarEvents.validateEvents(message.events);
    if (events.length !== draft.events.length) throw new Error("Confirm the same number of events shown in this review.");
    if (!await getSession()) throw new Error("Please reconnect Google Calendar in the extension popup, then confirm again.");
    draft.events = events;
    draft.status = "saving";
    await saveReview(draft); // Persist before any network side effect.
    try {
        for (const event of events) {
            await insertCalendarEvent(event);
            draft.added++;
            await saveReview(draft);
        }
        draft.status = "saved";
        draft.message = `Added ${draft.added} ${draft.added === 1 ? "event" : "events"} to Google Calendar.`;
    } catch {
        // A timed-out request may have succeeded remotely. Never offer a batch retry.
        draft.status = "save_error";
        draft.error = `${draft.added} of ${events.length} events confirmed added. Another request may have reached Google. Check your calendar before creating these events again.`;
    }
    await saveReview(draft);
    await browser.storage.local.set({ textStatus: { pending: false, ok: draft.status === "saved", message: draft.message || draft.error } });
    return draft;
}

async function cancelReview(message) {
    const draft = await getReview(message.id);
    if (["saving", "saved", "save_error"].includes(draft.status)) throw new Error("This request was already submitted. Check your calendar.");
    draft.status = "cancelled";
    draft.text = "";
    draft.events = [];
    draft.answers = [];
    return saveReview(draft);
}
