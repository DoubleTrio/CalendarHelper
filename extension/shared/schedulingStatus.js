// Wire values match backend/statuses.py. Load before the background scripts.
const SCHEDULING_STATUS = Object.freeze({
    READY: "ready", // Events are ready to create.
    NEEDS_CLARIFICATION: "needs_clarification", // Ask for missing scheduling details.
    NO_EVENT: "no_event" // No scheduling intent; create nothing.
});

if (typeof module !== "undefined") module.exports = SCHEDULING_STATUS;
