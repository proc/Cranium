import { createRoot } from "react-dom/client";
import App from "./App";
import "./styles.css";

// macOS uses an overlay title bar (traffic lights over the content); other OSes have a normal one.
document.documentElement.dataset.os = /Mac/i.test(navigator.userAgent) ? "mac" : "other";

createRoot(document.getElementById("root")!).render(<App />);
