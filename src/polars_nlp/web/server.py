"""Minimal browser dashboard for conversational dataset querying."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from polars_nlp.parser import ParseError
from polars_nlp.service.chat import DataChatSession

_HTML = """<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>polars-nlp dashboard</title>
    <style>
      :root {
        --paper: #f5f0e6;
        --paper-2: #fffaf2;
        --ink: #142126;
        --muted: #53636a;
        --line: rgba(20, 33, 38, 0.12);
        --accent: #c45b2d;
        --accent-2: #1f6f78;
        --panel: rgba(255, 250, 242, 0.78);
        --shadow: 0 18px 40px rgba(20, 33, 38, 0.12);
      }

      * { box-sizing: border-box; }

      body {
        margin: 0;
        min-height: 100vh;
        color: var(--ink);
        font-family: "Iowan Old Style", "Palatino Linotype", "Book Antiqua", serif;
        background:
          radial-gradient(circle at top left, rgba(196, 91, 45, 0.16), transparent 26rem),
          radial-gradient(circle at bottom right, rgba(31, 111, 120, 0.12), transparent 24rem),
          linear-gradient(180deg, #f8f3ea 0%, #efe7da 100%);
      }

      body::before {
        content: "";
        position: fixed;
        inset: 0;
        pointer-events: none;
        background-image:
          linear-gradient(var(--line) 1px, transparent 1px),
          linear-gradient(90deg, var(--line) 1px, transparent 1px);
        background-size: 2rem 2rem;
        opacity: 0.35;
      }

      .shell {
        position: relative;
        display: grid;
        grid-template-columns: 20rem minmax(0, 1fr);
        gap: 1.25rem;
        padding: 1.25rem;
        min-height: 100vh;
      }

      .panel {
        backdrop-filter: blur(12px);
        background: var(--panel);
        border: 1px solid rgba(255, 255, 255, 0.6);
        border-radius: 1.25rem;
        box-shadow: var(--shadow);
      }

      .sidebar {
        padding: 1.2rem;
        display: flex;
        flex-direction: column;
        gap: 1rem;
      }

      .eyebrow,
      .meta-label {
        font-family: "Avenir Next Condensed", "Franklin Gothic Medium", sans-serif;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        font-size: 0.8rem;
        color: var(--accent-2);
      }

      h1 {
        margin: 0.35rem 0 0.2rem;
        font-family: "Avenir Next Condensed", "Franklin Gothic Medium", sans-serif;
        font-size: clamp(2rem, 4vw, 3rem);
        line-height: 0.95;
      }

      .lede,
      .meta-copy,
      .schema-copy {
        color: var(--muted);
        line-height: 1.45;
      }

      .schema-list {
        display: grid;
        gap: 0.75rem;
        overflow: auto;
        padding-right: 0.25rem;
      }

      .schema-card {
        padding: 0.8rem 0.9rem;
        border-radius: 0.95rem;
        border: 1px solid var(--line);
        background: rgba(255, 255, 255, 0.55);
      }

      .schema-title {
        display: flex;
        justify-content: space-between;
        gap: 0.75rem;
        font-family: "Avenir Next Condensed", "Franklin Gothic Medium", sans-serif;
        font-size: 1rem;
      }

      .chip-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.35rem;
        margin-top: 0.55rem;
      }

      .chip {
        padding: 0.18rem 0.48rem;
        border-radius: 999px;
        background: rgba(31, 111, 120, 0.12);
        color: var(--accent-2);
        font-family: "Avenir Next Condensed", "Franklin Gothic Medium", sans-serif;
        font-size: 0.78rem;
      }

      .main {
        display: grid;
        grid-template-rows: auto minmax(0, 1fr) auto;
        min-height: 0;
      }

      .hero {
        padding: 1.3rem 1.4rem 0.75rem;
      }

      .chat {
        padding: 0 1rem 1rem;
        overflow: auto;
      }

      .message {
        max-width: min(46rem, 92%);
        margin: 0.9rem 0;
        padding: 0.95rem 1rem;
        border-radius: 1rem;
        border: 1px solid var(--line);
        animation: rise 220ms ease-out;
      }

      .message.user {
        margin-left: auto;
        background: rgba(196, 91, 45, 0.12);
      }

      .message.bot {
        background: rgba(255, 255, 255, 0.74);
      }

      .message h3 {
        margin: 0 0 0.35rem;
        font-family: "Avenir Next Condensed", "Franklin Gothic Medium", sans-serif;
        font-size: 0.95rem;
        letter-spacing: 0.04em;
        text-transform: uppercase;
      }

      .preview-wrap {
        margin-top: 0.75rem;
        overflow: auto;
        border-radius: 0.8rem;
        border: 1px solid var(--line);
      }

      table {
        width: 100%;
        border-collapse: collapse;
        font-size: 0.95rem;
      }

      th, td {
        padding: 0.65rem 0.75rem;
        border-bottom: 1px solid var(--line);
        text-align: left;
      }

      th {
        font-family: "Avenir Next Condensed", "Franklin Gothic Medium", sans-serif;
        font-size: 0.82rem;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        background: rgba(31, 111, 120, 0.08);
      }

      .composer {
        display: grid;
        grid-template-columns: minmax(0, 1fr) auto auto;
        gap: 0.75rem;
        padding: 1rem;
      }

      textarea {
        resize: vertical;
        min-height: 3.25rem;
        max-height: 12rem;
        border-radius: 1rem;
        border: 1px solid rgba(20, 33, 38, 0.18);
        padding: 0.9rem 1rem;
        background: rgba(255, 255, 255, 0.82);
        color: var(--ink);
        font: inherit;
      }

      button {
        border: 0;
        border-radius: 999px;
        padding: 0.85rem 1.15rem;
        cursor: pointer;
        font-family: "Avenir Next Condensed", "Franklin Gothic Medium", sans-serif;
        font-size: 0.95rem;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        transition: transform 150ms ease, opacity 150ms ease, background 150ms ease;
      }

      button.primary {
        background: var(--ink);
        color: white;
      }

      button.secondary {
        background: rgba(31, 111, 120, 0.12);
        color: var(--accent-2);
      }

      button:hover { transform: translateY(-1px); }
      button:disabled { opacity: 0.55; transform: none; cursor: wait; }

      @keyframes rise {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
      }

      @media (max-width: 900px) {
        .shell {
          grid-template-columns: 1fr;
        }

        .sidebar {
          order: 2;
        }
      }
    </style>
  </head>
  <body>
    <div class="shell">
      <aside class="panel sidebar">
        <div>
          <div class="eyebrow">Dataset profile</div>
          <h1>Conversational CSV analysis</h1>
          <p class="lede">Ask questions in plain English. The parser uses the CSV's
          actual schema and observed values instead of an external model.</p>
        </div>
        <div>
          <div class="meta-label">Loaded source</div>
          <div id="source-name" class="meta-copy">Loading...</div>
        </div>
        <div>
          <div class="meta-label">Schema</div>
          <div id="schema-list" class="schema-list"></div>
        </div>
      </aside>

      <main class="panel main">
        <section class="hero">
          <div class="eyebrow">Chat</div>
          <p class="lede">Try: <strong>average revenue for west</strong>,
          <strong>people in Seattle</strong>, or
          <strong>now only rows after 2024-01-01</strong>.</p>
        </section>
        <section id="chat" class="chat"></section>
        <form id="composer" class="composer">
          <textarea id="message" placeholder="Ask about this dataset..."></textarea>
          <button class="secondary" type="button" id="reset">Reset</button>
          <button class="primary" type="submit" id="send">Send</button>
        </form>
      </main>
    </div>

    <script>
      const sessionId = crypto.randomUUID();
      const chat = document.getElementById("chat");
      const messageInput = document.getElementById("message");
      const sendButton = document.getElementById("send");
      const resetButton = document.getElementById("reset");

      function appendMessage(kind, title, body, previewRows = [], columns = []) {
        const article = document.createElement("article");
        article.className = `message ${kind}`;

        const heading = document.createElement("h3");
        heading.textContent = title;
        article.appendChild(heading);

        const copy = document.createElement("div");
        copy.textContent = body;
        article.appendChild(copy);

        if (previewRows.length && columns.length) {
          const wrap = document.createElement("div");
          wrap.className = "preview-wrap";
          const table = document.createElement("table");
          const thead = document.createElement("thead");
          const headRow = document.createElement("tr");
          columns.forEach((column) => {
            const th = document.createElement("th");
            th.textContent = column;
            headRow.appendChild(th);
          });
          thead.appendChild(headRow);
          table.appendChild(thead);

          const tbody = document.createElement("tbody");
          previewRows.forEach((row) => {
            const tr = document.createElement("tr");
            columns.forEach((column) => {
              const td = document.createElement("td");
              td.textContent = row[column] ?? "";
              tr.appendChild(td);
            });
            tbody.appendChild(tr);
          });
          table.appendChild(tbody);
          wrap.appendChild(table);
          article.appendChild(wrap);
        }

        chat.appendChild(article);
        chat.scrollTop = chat.scrollHeight;
      }

      async function loadSchema() {
        const response = await fetch("/api/schema");
        const payload = await response.json();
        document.getElementById("source-name").textContent = payload.source_name;

        const schemaList = document.getElementById("schema-list");
        schemaList.innerHTML = "";
        payload.schema.forEach((column) => {
          const card = document.createElement("div");
          card.className = "schema-card";
          card.innerHTML = `
            <div class="schema-title">
              <span>${column.name}</span>
              <span class="schema-copy">${column.dtype}</span>
            </div>
            <div class="chip-row">
              ${column.roles.map((role) => `<span class="chip">${role}</span>`).join("")}
            </div>
            <div class="schema-copy" style="margin-top:0.55rem;">
              ${column.examples.length ? column.examples.join(", ") : "No sample values"}
            </div>
          `;
          schemaList.appendChild(card);
        });
      }

      async function sendMessage(text) {
        sendButton.disabled = true;
        appendMessage("user", "You", text);
        try {
          const response = await fetch("/api/chat", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ session_id: sessionId, message: text })
          });
          const payload = await response.json();
          appendMessage(
            "bot",
            "polars-nlp",
            payload.message,
            payload.preview_rows,
            payload.columns
          );
        } catch (error) {
          appendMessage("bot", "polars-nlp", "I hit a server error while answering that.");
        } finally {
          sendButton.disabled = false;
          messageInput.focus();
        }
      }

      document.getElementById("composer").addEventListener("submit", async (event) => {
        event.preventDefault();
        const text = messageInput.value.trim();
        if (!text) return;
        messageInput.value = "";
        await sendMessage(text);
      });

      resetButton.addEventListener("click", async () => {
        await fetch("/api/reset", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ session_id: sessionId })
        });
        chat.innerHTML = "";
        appendMessage(
          "bot",
          "polars-nlp",
          "Session reset. Ask a fresh question when you're ready."
        );
      });

      loadSchema();
      appendMessage(
        "bot",
        "polars-nlp",
        "I'm ready. Ask about the loaded CSV and I'll answer conversationally."
      );
    </script>
  </body>
</html>
"""


def run_dashboard(session: DataChatSession, host: str = "127.0.0.1", port: int = 8000) -> None:
    """Serve the dashboard until interrupted."""
    dataset = session.dataset
    sessions: dict[str, DataChatSession] = {}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/":
                self._send_html(_HTML)
                return
            if self.path == "/api/schema":
                self._send_json(
                    {
                        "source_name": dataset.source_name,
                        "schema": DataChatSession(dataset).schema_summary(),
                    }
                )
                return
            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            try:
                content_length = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(content_length) if content_length else b"{}"
                payload = json.loads(raw_body or b"{}")
            except json.JSONDecodeError:
                self._send_json({"message": "Invalid JSON payload."}, status=HTTPStatus.BAD_REQUEST)
                return

            if self.path == "/api/chat":
                session_id = str(payload.get("session_id") or "default")
                message = str(payload.get("message") or "").strip()
                if not message:
                    self._send_json(
                        {"message": "Please send a non-empty question."},
                        status=HTTPStatus.BAD_REQUEST,
                    )
                    return

                active_session = sessions.setdefault(session_id, DataChatSession(dataset))
                try:
                    response = active_session.ask(message)
                except ParseError as error:
                    self._send_json(
                        {
                            "message": f"I couldn't parse that yet: {error.detail}",
                            "columns": [],
                            "preview_rows": [],
                        },
                        status=HTTPStatus.BAD_REQUEST,
                    )
                    return
                except Exception as error:  # pragma: no cover - defensive server path
                    self._send_json(
                        {
                            "message": f"Server error: {error}",
                            "columns": [],
                            "preview_rows": [],
                        },
                        status=HTTPStatus.INTERNAL_SERVER_ERROR,
                    )
                    return

                self._send_json(response.to_dict())
                return

            if self.path == "/api/reset":
                session_id = str(payload.get("session_id") or "default")
                sessions.pop(session_id, None)
                self._send_json({"ok": True})
                return

            self.send_error(HTTPStatus.NOT_FOUND)

        def log_message(self, _format: str, *_args: object) -> None:
            return

        def _send_html(self, body: str, status: HTTPStatus = HTTPStatus.OK) -> None:
            encoded = body.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def _send_json(
            self,
            payload: dict[str, object],
            status: HTTPStatus = HTTPStatus.OK,
        ) -> None:
            encoded = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    server = ThreadingHTTPServer((host, port), Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
