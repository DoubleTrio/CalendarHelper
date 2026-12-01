import MESSAGE_TYPES from "../../shared/messageTypes.js";
// Translate saved messages and live background state into popup text.
export function getAuthMessage(snapshot, pending) {
    const connection = snapshot?.connection;
    const status = snapshot?.authStatus;
    if (pending === MESSAGE_TYPES.CONNECT_GOOGLE || connection?.authPending) {
        return "Connecting to Google...";
    }
    if (connection?.connected) return "Google Calendar connected.";
    if (status?.pending || status?.message === "Google Calendar connected.") {
        return "Please reconnect Google Calendar.";
    }
    return status?.message || "Connect Google Calendar to create events.";
}

export function getEventMessage(snapshot) {
    if (snapshot?.connection.eventPending) {
        return "";
    }
    if (snapshot?.eventStatus?.pending) {
        return "Previous event request was interrupted. Check your calendar before trying again.";
    }
    const message = snapshot?.eventStatus?.message || "";
    // Older extension versions saved this helper text in local storage.
    return message.startsWith("Review your event details in the opened tab.") ? "" : message;
}

export function getImageMessage(snapshot, pending) {
    if (pending) return "Uploading image...";
    if (snapshot?.imageStatus?.pending && !snapshot?.imageState.pending) {
        return "Previous upload was interrupted. Please try again.";
    }
    return snapshot?.imageStatus?.message || "";
}
