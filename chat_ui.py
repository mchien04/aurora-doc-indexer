"""Lightweight local OptiBot Playground & Gemini File Search Store Inspector.

Runs with Python stdlib only (no extra dependencies) and connects directly to your
Gemini File Search Store (`optibot-support-kb`) using the verbatim OptiBot system prompt.

Usage:
    python chat_ui.py
    # Open http://localhost:8501
"""
from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from google import genai
from google.genai import types

from src.config import VERBATIM_SYSTEM_PROMPT, load_settings
from src.uploader import GeminiVectorStoreUploader

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>OptiBot Mini-Clone — Gemini File Search Playground</title>
<style>
  :root {
    --teal: #00a884;
    --teal-dark: #008069;
    --bg: #f4f6f8;
    --card: #ffffff;
    --border: #e2e8f0;
    --text: #0f172a;
    --muted: #64748b;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg); color: var(--text); height: 100vh; display: flex; overflow: hidden;
  }
  .sidebar {
    width: 360px; background: var(--card); border-right: 1px solid var(--border);
    display: flex; flex-direction: column; padding: 18px; gap: 14px; overflow: hidden;
  }
  .badge {
    display: inline-flex; align-items: center; gap: 6px; font-size: 12px; font-weight: 600;
    color: var(--teal-dark); background: #e6f7f3; padding: 4px 10px; border-radius: 999px;
  }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--teal); }
  .meta-box {
    background: #f8fafc; border: 1px solid var(--border); border-radius: 10px; padding: 12px;
    font-size: 12.5px; line-height: 1.5;
  }
  .meta-box code { background: #e2e8f0; padding: 1px 5px; border-radius: 4px; font-size: 11.5px; word-break: break-all; }
  .prompt-box {
    background: #f8fafc; border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px;
    font-size: 12px; white-space: pre-wrap; color: #334155; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }
  .section-label { font-size: 11.5px; font-weight: 700; text-transform: uppercase; letter-spacing: .04em; color: var(--muted); margin-bottom: 6px; }
  .doc-list {
    flex: 1; overflow-y: auto; border: 1px solid var(--border); border-radius: 10px; padding: 6px;
    background: #fff;
  }
  .doc-item {
    padding: 7px 9px; border-bottom: 1px solid #f1f5f9; font-size: 12.5px;
    display: flex; flex-direction: column; gap: 2px;
  }
  .doc-item:last-child { border-bottom: none; }
  .doc-item a { color: var(--teal-dark); text-decoration: none; font-weight: 500; }
  .doc-item a:hover { text-decoration: underline; }
  .doc-sub { font-size: 11px; color: var(--muted); }
  .main { flex: 1; display: flex; flex-direction: column; min-width: 0; }
  .header {
    background: linear-gradient(135deg, var(--teal), var(--teal-dark)); color: #fff;
    padding: 16px 24px; display: flex; align-items: center; justify-content: space-between;
  }
  .header h1 { margin: 0; font-size: 18px; font-weight: 700; }
  .header p { margin: 2px 0 0; font-size: 12.5px; opacity: .9; }
  .quick-bar {
    padding: 10px 24px; background: #fff; border-bottom: 1px solid var(--border);
    display: flex; gap: 8px; flex-wrap: wrap; align-items: center;
  }
  .chip {
    border: 1px solid #cbd5e1; background: #f8fafc; color: #1e293b; border-radius: 999px;
    padding: 6px 12px; font-size: 12.5px; cursor: pointer; transition: all .15s;
  }
  .chip:hover { border-color: var(--teal); background: #e6f7f3; color: var(--teal-dark); }
  .chat {
    flex: 1; overflow-y: auto; padding: 24px; display: flex; flex-direction: column; gap: 16px;
  }
  .msg { max-width: 780px; padding: 14px 18px; border-radius: 14px; line-height: 1.55; font-size: 14px; }
  .msg.user { align-self: flex-end; background: var(--teal); color: #fff; border-bottom-right-radius: 4px; }
  .msg.bot {
    align-self: flex-start; background: #fff; border: 1px solid var(--border);
    border-bottom-left-radius: 4px; box-shadow: 0 1px 2px rgba(15,23,42,.04);
  }
  .msg.bot ul { margin: 8px 0; padding-left: 20px; }
  .msg.bot li { margin: 4px 0; }
  .msg.bot a { color: var(--teal-dark); word-break: break-all; }
  .sources {
    margin-top: 10px; padding-top: 10px; border-top: 1px dashed var(--border);
    font-size: 12px; color: var(--muted);
  }
  .source-pill {
    display: inline-block; background: #f1f5f9; border: 1px solid #e2e8f0;
    border-radius: 6px; padding: 2px 8px; margin: 3px 4px 0 0; font-size: 11.5px; color: #334155;
  }
  .composer {
    padding: 14px 24px; background: #fff; border-top: 1px solid var(--border);
    display: flex; gap: 10px;
  }
  .composer input {
    flex: 1; padding: 12px 14px; border: 1px solid #cbd5e1; border-radius: 10px;
    font-size: 14px; outline: none;
  }
  .composer input:focus { border-color: var(--teal); box-shadow: 0 0 0 3px rgba(0,168,132,.12); }
  .composer button {
    background: var(--teal); color: #fff; border: none; border-radius: 10px;
    padding: 0 20px; font-weight: 600; font-size: 14px; cursor: pointer;
  }
  .composer button:disabled { opacity: .6; cursor: wait; }
</style>
</head>
<body>
  <aside class="sidebar">
    <div>
      <span class="badge"><span class="dot"></span>Gemini File Search Connected</span>
    </div>
    <div>
      <div class="section-label">Vector Store (Cloud)</div>
      <div class="meta-box" id="storeMeta">Loading remote File Search Store...</div>
    </div>
    <div>
      <div class="section-label">System Prompt (Verbatim)</div>
      <div class="prompt-box" id="sysPrompt"></div>
    </div>
    <div style="display:flex; flex-direction:column; flex:1; min-height:0;">
      <div class="section-label" id="docHeader">Uploaded Documents</div>
      <div class="doc-list" id="docList">Loading...</div>
    </div>
  </aside>

  <main class="main">
    <div class="header">
      <div>
        <h1>OptiBot Mini-Clone</h1>
        <p>Grounded strictly on Gemini File Search Store &middot; Model: <span id="modelName">gemini-2.5-flash</span></p>
      </div>
    </div>

    <div class="quick-bar">
      <span style="font-size:12px; color:#64748b; font-weight:600;">Sample questions:</span>
      <button class="chip" onclick="askPreset('How do I add a YouTube video?')">How do I add a YouTube video?</button>
      <button class="chip" onclick="askPreset('How do I pair my first screen?')">How do I pair my first screen?</button>
      <button class="chip" onclick="askPreset('How do I create a Playlist?')">How do I create a Playlist?</button>
    </div>

    <div class="chat" id="chat">
      <div class="msg bot">
        Hi, I'm <strong>OptiBot</strong>, here to help with OptiSigns questions using the 45 Help Center articles indexed in your Gemini File Search Store. Ask me anything!
      </div>
    </div>

    <form class="composer" onsubmit="sendMessage(event)">
      <input id="question" type="text" placeholder="Type your question here... (e.g. How do I add a YouTube video?)" autocomplete="off" />
      <button id="sendBtn" type="submit">Send</button>
    </form>
  </main>

<script>
function escapeHtml(str) {
  return str.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}
function renderMarkdown(md) {
  let html = escapeHtml(md);
  // Markdown links [text](url)
  html = html.replace(/\\[([^\\]]+)\\]\\((https?:\\/\\/[^\\s)]+)\\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');
  // Bare URLs (like Article URL: https://...)
  html = html.replace(/(^|[\\s:])(https?:\\/\\/[^\\s<]+)/g, (m, p1, url) => {
    const cleanUrl = url.replace(/[.,);]+$/, '');
    const trailing = url.slice(cleanUrl.length);
    return `${p1}<a href="${cleanUrl}" target="_blank" rel="noopener">${cleanUrl}</a>${trailing}`;
  });
  html = html.replace(/\\*\\*([^*]+)\\*\\*/g, '<strong>$1</strong>');
  html = html.replace(/`([^`]+)`/g, '<code>$1</code>');
  const lines = html.split('\\n');
  let out = [], inList = false;
  for (const line of lines) {
    const bullet = line.match(/^\\s*[*-]\\s+(.*)$/);
    if (bullet) {
      if (!inList) { out.push('<ul>'); inList = true; }
      out.push(`<li>${bullet[1]}</li>`);
    } else {
      if (inList) { out.push('</ul>'); inList = false; }
      if (line.trim()) out.push(`<p style="margin:6px 0;">${line}</p>`);
    }
  }
  if (inList) out.push('</ul>');
  return out.join('');
}

async function loadStoreInfo() {
  const res = await fetch('/api/store');
  const data = await res.json();
  document.getElementById('modelName').textContent = data.model;
  document.getElementById('sysPrompt').textContent = data.system_prompt;
  document.getElementById('storeMeta').innerHTML = `
    <div><strong>Name:</strong> ${escapeHtml(data.display_name)}</div>
    <div><strong>ID:</strong> <code>${escapeHtml(data.store_name)}</code></div>
    <div><strong>Active Docs:</strong> ${data.active_documents_count} &middot; <strong>Size:</strong> ${(data.size_bytes/1024).toFixed(1)} KB</div>
    <div><strong>Embedding:</strong> <code>${escapeHtml(data.embedding_model)}</code></div>
  `;
  document.getElementById('docHeader').textContent = `Uploaded Documents (${data.documents.length} Active)`;
  document.getElementById('docList').innerHTML = data.documents.map(d => `
    <div class="doc-item">
      <a href="${escapeHtml(d.article_url || '#')}" target="_blank" rel="noopener">${escapeHtml(d.display_name)}</a>
      <span class="doc-sub">${(d.size_bytes/1024).toFixed(1)} KB &middot; ${escapeHtml(d.state)}</span>
    </div>
  `).join('');
}

function appendMessage(role, html) {
  const chat = document.getElementById('chat');
  const div = document.createElement('div');
  div.className = `msg ${role}`;
  div.innerHTML = html;
  chat.appendChild(div);
  chat.scrollTop = chat.scrollHeight;
  return div;
}

function askPreset(q) {
  document.getElementById('question').value = q;
  sendMessage();
}

async function sendMessage(e) {
  if (e) e.preventDefault();
  const input = document.getElementById('question');
  const btn = document.getElementById('sendBtn');
  const q = input.value.trim();
  if (!q) return;
  input.value = '';
  appendMessage('user', escapeHtml(q));
  const pending = appendMessage('bot', '<em style="color:#64748b;">Searching File Search Store...</em>');
  btn.disabled = true;
  try {
    const res = await fetch('/api/chat', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({question: q})
    });
    const data = await res.json();
    if (data.error) {
      pending.innerHTML = `<span style="color:#dc2626;">Error: ${escapeHtml(data.error)}</span>`;
      return;
    }
    let body = renderMarkdown(data.answer);
    if (data.grounded_sources && data.grounded_sources.length) {
      const pills = data.grounded_sources.map(s => `<span class="source-pill">${escapeHtml(s)}</span>`).join('');
      body += `<div class="sources"><strong>Retrieved from File Search Store:</strong><br/>${pills}</div>`;
    }
    pending.innerHTML = body;
  } catch (err) {
    pending.innerHTML = `<span style="color:#dc2626;">Request failed: ${escapeHtml(String(err))}</span>`;
  } finally {
    btn.disabled = false;
    input.focus();
  }
}

loadStoreInfo();
</script>
</body>
</html>
"""


def _extract_meta(doc: Any) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in getattr(doc, "custom_metadata", None) or []:
        if getattr(item, "key", None) and getattr(item, "string_value", None):
            out[str(item.key)] = str(item.string_value)
    return out


def main() -> int:
    settings = load_settings(require_api_key=True)
    uploader = GeminiVectorStoreUploader(settings)
    store_name, _ = uploader.ensure_store()
    client = genai.Client(api_key=settings.api_key)

    # Fetch live store info & documents once at startup for fast UI load.
    store_obj = client.file_search_stores.get(name=store_name)
    remote_docs = list(client.file_search_stores.documents.list(parent=store_name))
    doc_items = []
    for d in sorted(remote_docs, key=lambda x: str(getattr(x, "display_name", ""))):
        meta = _extract_meta(d)
        state = getattr(d, "state", "ACTIVE")
        state_str = getattr(state, "value", str(state)).replace("STATE_", "")
        doc_items.append(
            {
                "display_name": str(getattr(d, "display_name", "")),
                "size_bytes": int(getattr(d, "size_bytes", 0) or 0),
                "state": state_str,
                "article_url": meta.get("article_url", ""),
            }
        )

    store_payload = {
        "store_name": store_name,
        "display_name": str(getattr(store_obj, "display_name", settings.vector_store_name)),
        "active_documents_count": int(getattr(store_obj, "active_documents_count", len(doc_items)) or len(doc_items)),
        "size_bytes": int(getattr(store_obj, "size_bytes", 0) or 0),
        "embedding_model": str(getattr(store_obj, "embedding_model", "models/gemini-embedding-001")),
        "model": settings.gemini_model,
        "system_prompt": VERBATIM_SYSTEM_PROMPT,
        "documents": doc_items,
    }

    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/" or self.path.startswith("/?"):
                raw = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            elif self.path == "/api/store":
                self._send_json(200, store_payload)
            else:
                self.send_error(404)

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/api/chat":
                self.send_error(404)
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            question = str(body.get("question", "")).strip()
            if not question:
                self._send_json(400, {"error": "Question cannot be empty."})
                return

            try:
                response = client.models.generate_content(
                    model=settings.gemini_model,
                    contents=question,
                    config=types.GenerateContentConfig(
                        system_instruction=VERBATIM_SYSTEM_PROMPT,
                        temperature=0.1,
                        tools=[
                            types.Tool(
                                file_search=types.FileSearch(
                                    file_search_store_names=[store_name],
                                )
                            )
                        ],
                    ),
                )
                sources: list[str] = []
                if response.candidates and response.candidates[0].grounding_metadata:
                    gm = response.candidates[0].grounding_metadata
                    for ch in getattr(gm, "grounding_chunks", None) or []:
                        rc = getattr(ch, "retrieved_context", None)
                        title = getattr(rc, "title", None) if rc else None
                        if title and title not in sources:
                            sources.append(str(title))

                self._send_json(
                    200,
                    {
                        "answer": response.text or "(No response text)",
                        "grounded_sources": sources,
                    },
                )
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    port = 8501
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"OptiBot Mini-Clone Playground running at http://127.0.0.1:{port} (store={store_name})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
