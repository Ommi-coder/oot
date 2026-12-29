#!/usr/bin/env python3

import json
import os
import secrets
import sys
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from http import HTTPStatus
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


HOST = os.environ.get("DASH_HOST", "127.0.0.1")
PORT = int(os.environ.get("PORT", os.environ.get("DASH_PORT", "5000")))
MODEL = os.environ.get("DASH_MODEL", "openai/gpt-oss-120b")
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
WEB_SEARCH_URL = "https://html.duckduckgo.com/html/"
IMAGE_GENERATION_URL = "https://image.pollinations.ai/prompt/"

SYSTEM_PROMPT = (
    "You are Dash, a thoughtful and helpful AI assistant. Give clear, accurate, "
    "concise answers. Ask a clarifying question when needed, admit uncertainty, "
    "and never claim to have done an action or accessed a system you cannot."
)

sessions = {}


def get_session(cookie_header):
    cookies = SimpleCookie()
    cookies.load(cookie_header or "")
    session_id = cookies.get("dash_session")
    session_id = session_id.value if session_id else secrets.token_urlsafe(24)
    session = sessions.setdefault(session_id, [{"role": "system", "content": SYSTEM_PROMPT}])
    return session_id, session


def groq_chat(messages):
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        return HTTPStatus.UNAUTHORIZED, {
            "error": "GROQ_API_KEY is not set. Export it before starting Dash."
        }

    body = json.dumps({
        "model": MODEL,
        "messages": messages,
        "temperature": 0.7,
    }).encode("utf-8")
    request = urllib.request.Request(
        GROQ_API_URL,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "Dash/1.0",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            result = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        try:
            detail = json.loads(detail).get("error", detail)
            if isinstance(detail, dict):
                detail = detail.get("message", str(detail))
        except json.JSONDecodeError:
            pass
        return HTTPStatus.BAD_GATEWAY, {"error": f"Groq API error: {detail}"}
    except urllib.error.URLError as error:
        return HTTPStatus.BAD_GATEWAY, {"error": f"Could not reach Groq: {error.reason}"}
    except TimeoutError:
        return HTTPStatus.GATEWAY_TIMEOUT, {"error": "Groq request timed out."}

    try:
        answer = result["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        return HTTPStatus.BAD_GATEWAY, {"error": "Groq returned an unexpected response."}
    return HTTPStatus.OK, {"answer": answer}


class SearchResultsParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.results = []
        self._result = None
        self._capture = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        classes = attrs.get("class", "").split()
        if tag == "a" and "result__a" in classes:
            if self._result:
                self.results.append(self._result)
            self._result = {"title": "", "url": attrs.get("href", ""), "snippet": ""}
            self._capture = "title"
        elif self._result and "result__snippet" in classes:
            self._capture = "snippet"

    def handle_data(self, data):
        if self._result and self._capture:
            self._result[self._capture] += data

    def handle_endtag(self, tag):
        if self._result and tag == "a" and self._capture == "title":
            self._capture = None
        elif self._result and self._capture == "snippet" and tag in ("a", "div"):
            self._capture = None

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        self.handle_endtag(tag)

    def close(self):
        super().close()
        if self._result:
            self.results.append(self._result)
            self._result = None


def search_web(query):
    encoded_query = urllib.parse.urlencode({"q": query})
    request = urllib.request.Request(
        f"{WEB_SEARCH_URL}?{encoded_query}",
        headers={"User-Agent": "Dash/1.0 (web search)"},
    )
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            html = response.read(2_000_000).decode("utf-8", errors="replace")
    except urllib.error.HTTPError as error:
        return HTTPStatus.BAD_GATEWAY, {"error": f"Web search failed with HTTP {error.code}."}
    except urllib.error.URLError as error:
        return HTTPStatus.BAD_GATEWAY, {"error": f"Could not reach web search: {error.reason}"}
    except TimeoutError:
        return HTTPStatus.GATEWAY_TIMEOUT, {"error": "Web search timed out."}

    parser = SearchResultsParser()
    parser.feed(html)
    parser.close()
    results = []
    for result in parser.results:
        href = result["url"]
        if href.startswith("//"):
            href = f"https:{href}"
        if href.startswith("/l/?"):
            redirect_params = urllib.parse.parse_qs(urllib.parse.urlparse(href).query)
            href = redirect_params.get("uddg", [""])[0]
        if urllib.parse.urlparse(href).scheme not in ("http", "https"):
            continue
        results.append({
            "title": " ".join(result["title"].split()),
            "url": href,
            "snippet": " ".join(result.get("snippet", "").split()),
        })
        if len(results) == 5:
            break
    return HTTPStatus.OK, {"results": results}


class DashHandler(BaseHTTPRequestHandler):
    server_version = "Dash/1.0"

    def send_json(self, status, payload, session_id=None):
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        if session_id:
            self.send_header(
                "Set-Cookie",
                f"dash_session={session_id}; HttpOnly; SameSite=Strict; Path=/",
            )
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        parsed_path = urllib.parse.urlsplit(self.path)
        if parsed_path.path == "/healthz":
            self.send_json(HTTPStatus.OK, {"ok": True})
            return
        if parsed_path.path == "/api/image":
            params = urllib.parse.parse_qs(parsed_path.query)
            prompt = params.get("prompt", [""])[0].strip()
            if not prompt or len(prompt) > 1000:
                self.send_json(HTTPStatus.BAD_REQUEST, {"error": "Image prompt must be 1-1000 characters."})
                return
            image_url = (
                IMAGE_GENERATION_URL
                + urllib.parse.quote(prompt, safe="")
                + "?width=1024&height=1024&nologo=true"
            )
            self.send_json(HTTPStatus.OK, {"image_url": image_url})
            return
        if self.path != "/":
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        html = PAGE.encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(html)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(html)

    def do_HEAD(self):
        if self.path != "/":
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        html = PAGE.encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(html)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

    def do_POST(self):
        if self.path not in ("/api/chat", "/api/reset", "/api/search"):
            self.send_error(HTTPStatus.NOT_FOUND)
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length > 16_384:
                self.send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "Request is too large."})
                return
            body = json.loads(self.rfile.read(length)) if length else {}
        except (ValueError, json.JSONDecodeError, UnicodeDecodeError):
            self.send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON."})
            return

        if self.path == "/api/search":
            query = body.get("query")
            if not isinstance(query, str) or not query.strip() or len(query.strip()) > 300:
                self.send_json(HTTPStatus.BAD_REQUEST, {"error": "Search query must be 1-300 characters."})
                return
            status, payload = search_web(query.strip())
            self.send_json(status, payload)
            return

        session_id, session = get_session(self.headers.get("Cookie"))

        if self.path == "/api/reset":
            session[:] = [{"role": "system", "content": SYSTEM_PROMPT}]
            self.send_json(HTTPStatus.OK, {"ok": True}, session_id)
            return

        message = body.get("message")
        if not isinstance(message, str) or not message.strip():
            self.send_json(HTTPStatus.BAD_REQUEST, {"error": "Message must not be empty."})
            return

        message = message.strip()[:4000]
        session.append({"role": "user", "content": message})
        status, payload = groq_chat(session)

        if status == HTTPStatus.OK:
            session.append({"role": "assistant", "content": payload["answer"]})
            if len(session) > 41:
                session[:] = [session[0], *session[-40:]]

        self.send_json(status, payload, session_id)

    def log_message(self, format, *args):
        sys.stderr.write("%s - - [%s] %s\n" % (
            self.address_string(),
            self.log_date_time_string(),
            format % args,
        ))


PAGE = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Dash</title>
  <style>
    :root {
      color-scheme: dark;
      --bg: #090b10;
      --panel: #11151d;
      --panel-2: #171c26;
      --text: #eef2ff;
      --muted: #9aa3b5;
      --accent: #8b5cf6;
      --accent-2: #22d3ee;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      height: 100vh;
      overflow: hidden;
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, sans-serif;
      background:
        radial-gradient(circle at 15% 15%, rgba(139,92,246,.16), transparent 25rem),
        var(--bg);
      color: var(--text);
    }
    .shell {
      width: min(900px, calc(100% - 24px));
      height: calc(100vh - 24px);
      margin: 12px auto;
      display: grid;
      grid-template-rows: auto 1fr auto;
      background: rgba(17,21,29,.92);
      border: 1px solid rgba(255,255,255,.08);
      border-radius: 18px;
      box-shadow: 0 24px 80px rgba(0,0,0,.35);
      backdrop-filter: blur(16px);
    }
    header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 14px 18px;
      border-bottom: 1px solid rgba(255,255,255,.08);
    }
    .brand { display: flex; align-items: center; gap: 10px; }
    .logo {
      width: 36px;
      height: 36px;
      display: grid;
      place-items: center;
      border-radius: 10px;
      background: linear-gradient(135deg, var(--accent), var(--accent-2));
      font-weight: 800;
    }
    h1 { margin: 0; font-size: 17px; }
    .creator {
      position: fixed;
      right: 24px;
      bottom: 20px;
      z-index: 10;
      color: var(--muted);
      font-size: 12px;
      pointer-events: none;
    }
    #messages {
      overflow-y: auto;
      padding: 22px;
      scroll-behavior: smooth;
    }
    .message {
      max-width: 78%;
      margin: 0 0 14px;
      padding: 12px 14px;
      border-radius: 14px;
      line-height: 1.55;
      white-space: pre-wrap;
      overflow-wrap: anywhere;
    }
    .message.user {
      margin-left: auto;
      background: linear-gradient(135deg, #6d3ee8, #7658ca);
    }
    .message.assistant {
      background: var(--panel-2);
      border: 1px solid rgba(255,255,255,.07);
    }
    .message.error {
      background: #451d27;
      border: 1px solid #803247;
      color: #fecdd3;
    }
    form {
      display: grid;
      grid-template-columns: 1fr auto;
      gap: 10px;
      padding: 14px;
      border-top: 1px solid rgba(255,255,255,.08);
    }
    input {
      width: 100%;
      min-width: 0;
      border: 1px solid rgba(255,255,255,.1);
      border-radius: 12px;
      padding: 13px 14px;
      outline: none;
      background: #0d1118;
      color: var(--text);
      font: inherit;
    }
    input:focus { border-color: var(--accent); }
    button {
      border: 0;
      border-radius: 12px;
      padding: 0 16px;
      background: var(--accent);
      color: white;
      font: inherit;
      font-weight: 700;
      cursor: pointer;
    }
    button.secondary {
      margin: 0;
      padding: 8px 10px;
      background: transparent;
      border: 1px solid rgba(255,255,255,.1);
      color: var(--muted);
    }
    button:disabled { opacity: .55; cursor: wait; }
    .mode-label { color: var(--muted); font-size: 13px; }
    select {
      border: 1px solid rgba(255,255,255,.1);
      border-radius: 10px;
      padding: 8px 10px;
      background: #0d1118;
      color: var(--text);
      font: inherit;
    }
    .results { display: grid; gap: 12px; }
    .result a { color: #a78bfa; font-weight: 700; }
    .result p { margin: 5px 0 0; color: var(--muted); }
    .generated-image {
      display: block;
      max-width: 100%;
      max-height: 600px;
      margin-top: 10px;
      border-radius: 10px;
    }
    @media (max-width: 600px) {
      .shell { width: 100%; height: 100vh; margin: 0; border-radius: 0; }
      .message { max-width: 88%; }
    }
  </style>
</head>
<body>
  <main class="shell">
    <div class="creator">Made by Ommi-Coder</div>
    <header>
      <div class="brand">
        <div class="logo">D</div>
        <h1>Dash</h1>
      </div>
      <label class="mode-label" for="mode">Mode</label>
      <select id="mode" aria-label="Assistant mode">
        <option value="chat">Chat</option>
        <option value="search">Web search</option>
        <option value="image">Generate image</option>
      </select>
      <button class="secondary" id="reset" type="button">New chat</button>
    </header>
    <section id="messages" aria-live="polite"></section>
    <form id="chat-form">
      <input id="message" name="message" autocomplete="off"
             placeholder="Ask Dash anything..." aria-label="Message Dash">
      <button id="send" type="submit">Send</button>
    </form>
  </main>

  <script>
    const messages = document.querySelector("#messages");
    const form = document.querySelector("#chat-form");
    const input = document.querySelector("#message");
    const send = document.querySelector("#send");
    const reset = document.querySelector("#reset");
    const mode = document.querySelector("#mode");

    function addMessage(text, role) {
      const element = document.createElement("div");
      element.className = `message ${role}`;
      element.textContent = text;
      messages.appendChild(element);
      messages.scrollTop = messages.scrollHeight;
      return element;
    }

    function addSearchResults(results) {
      const container = document.createElement("div");
      container.className = "message assistant results";
      if (!results.length) {
        container.textContent = "No web results found.";
      }
      for (const result of results) {
        const item = document.createElement("div");
        item.className = "result";
        const link = document.createElement("a");
        link.href = result.url;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        link.textContent = result.title || result.url;
        item.appendChild(link);
        if (result.snippet) {
          const snippet = document.createElement("p");
          snippet.textContent = result.snippet;
          item.appendChild(snippet);
        }
        container.appendChild(item);
      }
      messages.appendChild(container);
      messages.scrollTop = messages.scrollHeight;
    }

    async function submitRequest(text) {
      if (mode.value === "search") {
        return fetch("/api/search", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({query: text})
        });
      }
      if (mode.value === "image") {
        return fetch(`/api/image?prompt=${encodeURIComponent(text)}`);
      }
      return fetch("/api/chat", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({message: text})
      });
    }

    addMessage("Hello I'm Dash AI!", "assistant");

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      const text = input.value.trim();
      if (!text) return;

      addMessage(text, "user");
      input.value = "";
      input.disabled = true;
      send.disabled = true;
      const loading = addMessage("Thinking...", "assistant");

      try {
        const selectedMode = mode.value;
        const response = await submitRequest(text);
        const data = await response.json();
        loading.remove();
        if (!response.ok) {
          addMessage(data.error || "Dash could not answer.", "error");
        } else if (selectedMode === "search") {
          addSearchResults(data.results);
        } else if (selectedMode === "image") {
          const container = addMessage("Generated image:", "assistant");
          const image = document.createElement("img");
          image.className = "generated-image";
          image.alt = text;
          image.src = data.image_url;
          image.addEventListener("error", () => {
            container.textContent = "Image generation failed. Please try again.";
            container.classList.add("error");
          }, {once: true});
          container.appendChild(image);
        } else {
          addMessage(data.answer, "assistant");
        }
      } catch (error) {
        loading.remove();
        addMessage("Could not connect to Dash.", "error");
      } finally {
        input.disabled = false;
        send.disabled = false;
        input.focus();
      }
    });

    reset.addEventListener("click", async () => {
      await fetch("/api/reset", {method: "POST"});
      messages.replaceChildren();
      addMessage("Hello I'm Dash AI!", "assistant");
      input.focus();
    });

    input.focus();
  </script>
</body>
</html>
"""


if __name__ == "__main__":
    server = ThreadingHTTPServer((HOST, PORT), DashHandler)
    print(f"Dash is running at http://{HOST}:{PORT}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Dash.")
        server.server_close()
