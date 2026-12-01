export function LoadingBar({ active }) {
    if (!active) return null;
    return <div role="progressbar" aria-label="Processing events" className="loading-bar">
        <span />
    </div>;
}
