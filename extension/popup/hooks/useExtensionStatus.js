import MESSAGE_TYPES from "../../shared/messageTypes.js";
import { useCallback, useEffect, useRef, useState } from "react";

/** @typedef {{pending?: boolean, message: string}} DisplayStatus */
/**
 * Shared display state, null until loaded. No credentials.
 * @typedef {Object} ExtensionSnapshot
 * @property {DisplayStatus | null} [authStatus]
 * @property {DisplayStatus | null} [eventStatus]
 * @property {DisplayStatus | null} [imageStatus]
 * @property {{ok?: boolean, pending?: boolean, message: string} | null} [textStatus]
 * @property {{connected: boolean, expiresAt: number, authPending: boolean, eventPending: boolean}} connection
 * @property {{pending: boolean}} imageState
 */
export function useExtensionStatus() {
    const [snapshot, setSnapshot] = useState(/** @type {ExtensionSnapshot | null} */ (null));
    const [error, setError] = useState("");
    const mounted = useRef(false);
    const requestId = useRef(0);

    const refresh = useCallback(async () => {
        const id = ++requestId.current;
        try {
            const [saved, connection, imageState] = await Promise.all([
                browser.storage.local.get(["authStatus", "eventStatus", "imageStatus", "textStatus"]),
                browser.runtime.sendMessage({ type: MESSAGE_TYPES.GET_CONNECTION }),
                browser.runtime.sendMessage({ type: MESSAGE_TYPES.GET_IMAGE_STATE })
            ]);
            // Ignore results from older requests or a popup that has already closed.
            if (mounted.current && id === requestId.current) {
                setSnapshot({ ...saved, connection, imageState });
                setError("");
            }
        } catch (error) {
            if (mounted.current && id === requestId.current) setError(error.message);
        }
    }, []);

    useEffect(() => {
        mounted.current = true;
        const onChanged = (changes, area) => {
            if (area === "local" && ["authStatus", "eventStatus", "imageStatus", "textStatus"].some(key => key in changes)) {
                refresh();
            }
        };
        browser.storage.onChanged.addListener(onChanged);
        refresh();
        // Recheck token expiry and background work while the popup remains open.
        const timer = setInterval(refresh, 1000);
        return () => {
            mounted.current = false;
            clearInterval(timer);
            browser.storage.onChanged.removeListener(onChanged);
        };
    }, [refresh]);
    return { snapshot, error, refresh };
}
