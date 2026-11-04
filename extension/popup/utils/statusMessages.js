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
    return status?.message || "Connect Google Calendar to add a testing event.";
}

export function getEventMessage(snapshot, pending) {
    if (pending === MESSAGE_TYPES.ADD_TESTING_EVENT || snapshot?.connection.eventPending) {
        return "Adding testing event...";
    }
    if (snapshot?.eventStatus?.pending) {
        return "Previous event request was interrupted. Check your calendar before trying again.";
    }
    return snapshot?.eventStatus?.message || "";
}

export function getImageMessage(snapshot, pending) {
    if (pending) return "Sending image to backend...";
    if (snapshot?.imageStatus?.pending && !snapshot?.imageState.pending) {
        return "Previous upload was interrupted. Please try again.";
    }
    return snapshot?.imageStatus?.message || "Save an email attachment, select it above, then upload.";
}
