import React from "react";
import ReactDOM from "react-dom/client";
import { App } from "./app/App";
import "./styles/tokens.css";
import "./styles/global.css";
import "./styles/v11-shell.css";
import "./styles/dental-cad-desk.css";
import "./styles/cad-shell-reset.css";
import "./styles/create-case-screen.css";
import "./design-system/design-system.css";

ReactDOM.createRoot(document.getElementById("root") as HTMLElement).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>,
);
