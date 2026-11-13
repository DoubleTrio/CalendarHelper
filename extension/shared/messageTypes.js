// Loaded before the background scripts; also imported by the React bundle.
const MESSAGE_TYPES = Object.freeze({
    SEND_TEXT: "send-text", // Parse typed text with FastAPI and create Google Calendar events
    SEND_AUDIO: "send-audio", // Send audio to FastAPI for printing
    GET_CONNECTION: "get-connection", // Check Google connection, token expiry, and pending auth/event work
    CONNECT_GOOGLE: "connect-google", // Start Google sign-in and save the access token in background session storage.
    ADD_TESTING_EVENT: "add-testing-event", // Create tomorrow's 2–3 p.m. test event
    GET_IMAGE_STATE: "get-image-state", // Check whether a background image upload is running.
    UPLOAD_IMAGE: "upload-image" // Send the popup's selected image (dataUrl and filename) to the FastAPI backend.
});


if (typeof module !== "undefined") module.exports = MESSAGE_TYPES;
