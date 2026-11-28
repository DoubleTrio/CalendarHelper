// Loaded before the background scripts
const MESSAGE_TYPES = Object.freeze({
    SEND_TEXT: "send-text", // Parse text and open a review tab; never inserts events.
    GET_REVIEW: "get-review", // Read a pending review without exposing Google credentials.
    ANSWER_CLARIFICATION: "answer-clarification", // Reparse with the user's answers and original time context.
    CONFIRM_EVENTS: "confirm-events", // Validate and insert the events explicitly approved by the user.
    CANCEL_REVIEW: "cancel-review", // Discard an unsaved review.
    SEND_AUDIO: "send-audio", // Send audio to FastAPI for printing
    GET_CONNECTION: "get-connection", // Check Google connection, token expiry, and pending auth/event work
    CONNECT_GOOGLE: "connect-google", // Start Google sign-in and save the access token in background session storage.
    GET_IMAGE_STATE: "get-image-state", // Check whether a background image upload is running.
    UPLOAD_IMAGE: "upload-image" // Send the popup's selected image (dataUrl and filename) to the FastAPI backend.
});


if (typeof module !== "undefined") module.exports = MESSAGE_TYPES;
