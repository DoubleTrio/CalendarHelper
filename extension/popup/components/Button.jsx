const buttonClass = "w-full rounded-lg bg-blue-600 px-4 py-3 text-sm font-semibold text-white hover:bg-blue-700 disabled:opacity-50 cursor-pointer transition-colors";

// Shared styling for the popup’s primary actions.
export function Button(props) {
    return <button className={buttonClass} {...props} />;
}
