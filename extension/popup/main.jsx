import { createRoot } from "react-dom/client";
import { App } from "./App.jsx";
import { UploadPage } from "./UploadPage.jsx";

const uploadPage = new URLSearchParams(window.location.search).get("upload") === "1";
if (uploadPage) document.body.classList.remove("w-80");
createRoot(document.getElementById("root")).render(uploadPage ? <UploadPage /> : <App />);
