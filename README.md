# CalendarHelper

Firefox extension with a React popup and a FastAPI backend.

## Build and load the extension

```sh
npm ci
npm run build
```

To run the backend, see instructions in [the backend README](backend/README.md).

After building:

- Open Firefox and enter `about:debugging` in the address bar.
- Select **This Firefox**.
- Click **Load Temporary Add-on** and select `extension/manifest.json`.
- Open Calendar Assistant from Firefox's extensions menu or toolbar.
- After changing background scripts or the manifest, return to `about:debugging` and click **Reload**.
- Click **Inspect** beside the extension to open its console and debugger.

The build writes `extension/build/popup.js` which is needed to open `manifest.json`


## Popup Code Layout

The layout is in `extension/popup/App.jsx`. Individual controls live in `extension/popup/components/`: `CalendarControls.jsx`, `ImageUpload.jsx`, `ImageDropZone.jsx`, and a shared `Button.jsx`. `hooks/useExtensionStatus.js` synchronizes display state with the background; `utils/images.js` holds image types and the file-reading helper. `extension/popup/main.jsx` mounts the application. Keep Google authorization, context menus, and network operations in `extension/background/`.

The popup and background scripts run independently:

- **Popup:** React renders the interface each time you open it. Closing it destroys its local state.
- **Background:** handles sign-in, context menus, and API requests independently of the popup's lifetime.
- **Communication:** the popup sends runtime messages; the background performs the work and saves status results. Reopening the popup reads those results from extension storage.

Closing the popup does not itself cancel work already handed to the background. An image selected only in the popup is still local state until submitted; the separate uploader tab stays open during file selection.


## Layout

```text
extension/
  manifest.json          Firefox entry point
  api/                   FastAPI and Google Calendar HTTP request helpers
  background/            Authorization, Calendar API, and image uploads
  popup/                 React components, HTML shell, and Tailwind source
  assets/icons/          Extension icons
  build/                 Generated popup bundle, source maps, and CSS (ignored)
backend/                 FastAPI endpoints, scheduling client, and prompts
backend/experiments/     Test scripts, evaluations, and text/image datasets
scripts/                 JavaScript build tooling
```

Run npm commands from the repository root and Python server commands from `backend/`.
