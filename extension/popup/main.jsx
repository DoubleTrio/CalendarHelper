import { createRoot } from "react-dom/client";
import { App } from "./App.jsx";
import { UploadPage } from "./UploadPage.jsx";
import { ReviewPage } from "./ReviewPage.jsx";

const uploadPage = new URLSearchParams(window.location.search).get("upload") === "1";
const reviewId = new URLSearchParams(window.location.search).get("review");
if (uploadPage || reviewId) document.body.classList.remove("w-80");
createRoot(document.getElementById("root")).render(reviewId ? <ReviewPage id={reviewId} /> : uploadPage ? <UploadPage /> : <App />);
