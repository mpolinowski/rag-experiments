"""Phase 3 frontend — the minimal "client surface" the mission assumed.

MISSION.md scoped the P3 human interface as "graph + FastAPI + EventSource is
the whole system" — i.e. a browser that consumes the streaming chat surface.
This module materializes that client as ONE dependency-free file (inline
HTML/CSS/JS, no framework, no CDN, no build step) served **same-origin** by the
FastAPI app so no CORS is involved.

Why fetch + a ReadableStream reader, not the native ``EventSource``:
    * The SSE lives on ``POST /chat``; the browser-native ``EventSource`` is
      **GET-only**, so it cannot be used for the streaming endpoint.
    * fetch + ``response.body.getReader()`` parses the identical
      ``event:``/``data:`` frames and gives us an ``AbortController`` (Stop)
      and the ``X-Session-Id`` response header.

Login: on load the page probes ``GET /me`` (added in ``app.py`` for exactly
this) to learn whether the server requires a bearer token.
    * Auth off  (no ``CHAT_API_TOKEN``) → straight into the chat.
    * Auth on   → a token screen; the accepted token is kept in ``sessionStorage``
      (cleared when the tab closes — PoC-grade, not a secret store) and sent as
      ``Authorization: Bearer <token>`` on every ``/chat`` call. "Sign out"
      drops it and reloads.
This deliberately reuses the backend's existing per-route bearer check instead
of inventing a parallel auth system.

This is a small operator surface, not a product UI: it renders the exact
``phase`` / ``token`` / ``veto`` / ``done`` contract and lets you toggle a raw
per-event log so a "first frontend test" is inspectable on the wire.
Reverting = delete this module, the ``register_ui`` line in ``app.py``, and the
``GET /me`` handler.
"""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.responses import HTMLResponse

# Raw string: the JS below contains regex and \n escapes that must reach the
# browser verbatim (a normal Python string would collapse them).
UI_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>rag-for-invoices</title>
<style>
  :root { --bg:#0e1116; --panel:#161b22; --border:#262d39; --fg:#e6edf3;
          --muted:#8b97a7; --accent:#4d8dff; --ok:#3fb950; --bad:#f85149;
          --user:#1f6feb; --warn:#d29922; }
  * { box-sizing:border-box; }
  html, body { height:100%; margin:0; }
  body { background:var(--bg); color:var(--fg);
         font:14px/1.5 system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif;
         display:flex; flex-direction:column; }
  header { display:flex; align-items:center; gap:10px; padding:10px 14px;
           border-bottom:1px solid var(--border); background:var(--panel); flex-wrap:wrap; }
  header h1 { font-size:14px; margin:0; font-weight:600; letter-spacing:.2px; }
  .pill { font-size:12px; padding:2px 10px; border-radius:999px; border:1px solid var(--border);
          color:var(--muted); white-space:nowrap; }
  .pill.busy { color:#cfe0ff; border-color:var(--accent); }
  .pill.ok { color:#b7e6c0; border-color:var(--ok); }
  .pill.bad { color:#ffc2bf; border-color:var(--bad); }
  .pill.stopped { color:#eed8a6; border-color:var(--warn); }
  #tok { font-size:12px; color:var(--muted); margin-left:auto; }
  #signout { margin-left:8px; }
  main { flex:1; overflow:auto; padding:16px 14px; display:flex; flex-direction:column; gap:10px; }
  .msg { max-width:760px; padding:9px 12px; border-radius:10px; white-space:pre-wrap;
         word-wrap:break-word; border:1px solid var(--border); }
  .msg.user { align-self:flex-end; background:color-mix(in srgb, var(--user) 28%, transparent);
              border-color:color-mix(in srgb, var(--user) 55%, transparent); }
  .msg.assistant { align-self:flex-start; background:var(--panel); }
  .msg.veto { background:color-mix(in srgb, var(--bad) 16%, transparent); border-color:var(--bad); }
  .msg.error { background:color-mix(in srgb, var(--bad) 16%, transparent); border-color:var(--bad); }
  .msg.stopped { background:color-mix(in srgb, var(--warn) 14%, transparent); border-color:var(--warn); }
  footer { border-top:1px solid var(--border); background:var(--panel); padding:10px 14px; }
  .row { display:flex; gap:8px; align-items:flex-end; max-width:760px; margin:0 auto; }
  textarea { flex:1; resize:vertical; min-height:42px; max-height:220px;
             background:var(--bg); color:var(--fg); border:1px solid var(--border);
             border-radius:8px; padding:9px 11px; font:inherit; }
  textarea:focus { outline:none; border-color:var(--accent); }
  button { font:inherit; cursor:pointer; border-radius:8px; padding:9px 14px;
           border:1px solid var(--border); background:#232a35; color:var(--fg); }
  button.primary { background:var(--accent); border-color:var(--accent); color:#fff; font-weight:600; }
  button:disabled { opacity:.45; cursor:not-allowed; }
  .meta { max-width:760px; margin:0 auto 6px; display:flex; gap:10px; align-items:center; font-size:12px; color:var(--muted); }
  .meta label { display:flex; gap:6px; align-items:center; }
  details { max-width:760px; margin:0 auto 6px; color:var(--muted); }
  details summary { cursor:pointer; }
  #rawlog { background:var(--bg); color:#9db3cc; border:1px solid var(--border);
            border-radius:8px; padding:8px 10px; font:11px/1.4 ui-monospace, SFMono, Menlo, Consolas, monospace;
            max-height:220px; overflow:auto; white-space:pre-wrap; word-break:break-word; }
  .hint { color:var(--muted); font-size:12px; margin:6px auto 0; max-width:760px; text-align:right; }

  /* ---- login layer ---- */
  #app { flex:1; display:flex; flex-direction:column; min-height:0; }
  #login { flex:1; display:flex; align-items:center; justify-content:center; padding:24px; }
  .card { width:min(420px, 92vw); background:var(--panel); border:1px solid var(--border);
          border-radius:14px; padding:22px; box-shadow:0 10px 40px rgba(0,0,0,.35); }
  .card h2 { margin:0 0 4px; font-size:18px; }
  .card .sub { margin:0 0 16px; color:var(--muted); font-size:13px; }
  .card form { display:flex; flex-direction:column; gap:10px; }
  .card input[type=password] { background:var(--bg); color:var(--fg); border:1px solid var(--border);
         border-radius:8px; padding:10px 12px; font:inherit; width:100%; }
  .card input:focus { outline:none; border-color:var(--accent); }
  .card .err { color:var(--bad); font-size:13px; min-height:16px; margin:10px 0 0; }
  .card .hint { text-align:left; margin-top:14px; }
</style>
</head>
<body>
  <header>
    <h1>rag-for-invoices</h1>
    <span id="status" class="pill">idle</span>
    <span id="tok">0 tokens</span>
    <button id="signout" style="display:none">Sign out</button>
  </header>

  <div id="login" style="display:none">
    <div class="card">
      <h2>rag-for-invoices</h2>
      <p class="sub">Enter the access token to unlock the chat.</p>
      <form id="loginform" autocomplete="off">
        <input type="password" id="token" placeholder="access token (CHAT_API_TOKEN)" />
        <button type="submit" class="primary">Unlock</button>
      </form>
      <p id="loginerr" class="err"></p>
      <p class="hint">PoC: the shared bearer token the server started with. Kept only for
      this tab — cleared when you close it. Not a production secret store.</p>
    </div>
  </div>

  <div id="app" style="display:none">
    <main id="chat"><!-- messages --></main>

    <footer>
      <details>
        <summary>raw SSE events (what actually crossed the wire)</summary>
        <pre id="rawlog"></pre>
      </details>
      <div class="meta">
        <span>session <span id="sess" style="font-family:ui-monospace,monospace"></span></span>
        <label><input type="checkbox" id="rawtoggle"> show raw events</label>
      </div>
      <div class="row">
        <textarea id="q" placeholder="Ask about your invoices&#8230;   (Enter to send, Shift+Enter for a newline)"></textarea>
        <button id="stop" disabled>Stop</button>
        <button id="new">New</button>
        <button id="send" class="primary">Send</button>
      </div>
      <div class="hint">Streaming chat surface — tokens arrive one-by-one; a veto refuses the turn.</div>
    </footer>
  </div>

<script>
"use strict";
function newId(){ return (window.crypto && crypto.randomUUID) ? crypto.randomUUID() : "s-" + Math.random().toString(16).slice(2); }
let sessionId = newId();
let aborter = null;
let busy = false;
let tokCount = 0;

const $ = (id) => document.getElementById(id);
const chat = $("chat"), statusEl = $("status"), tokEl = $("tok");
const qEl = $("q"), sendB = $("send"), stopB = $("stop"), newB = $("new");
const rawlog = $("rawlog"), rawtoggle = $("rawtoggle"), sessEl = $("sess");

/* ---- auth (PoC bearer token) ------------------------------------------------
   Probe /me to learn whether the server requires a token. If we already hold a
   token (sessionStorage) we verify it; otherwise we decide between "auth off"
   (go straight in) and "auth required" (show the login card). */
let authRequired = false;
function getToken(){ return sessionStorage.getItem("chat_token") || ""; }
function setToken(t){
  if (t) sessionStorage.setItem("chat_token", t);
  else sessionStorage.removeItem("chat_token");
}
function authHeaders(){
  const t = getToken();
  return t ? { "Authorization": "Bearer " + t } : {};
}
function show(el){ el.style.display = ""; }
function hide(el){ el.style.display = "none"; }
function enterApp(){
  hide($("login")); show($("app"));
  if (authRequired) show($("signout")); else hide($("signout"));
  qEl.focus();
}
function showLogin(msg){
  authRequired = true;
  show($("login")); hide($("app")); hide($("signout"));
  $("loginerr").textContent = msg || "";
  const f = $("token"); f.value = ""; f.focus();
}
async function probe(withToken){
  try {
    const res = await fetch("/me", { headers: withToken ? authHeaders() : {} });
    if (res.status === 401) return { ok:false, required:true,  net:false };
    if (!res.ok)            return { ok:false, required:false, net:false };
    let body = {}; try { body = await res.json(); } catch (e) {}
    return { ok:true, required: !!body.auth_required, net:false };
  } catch (e) { return { ok:false, required:false, net:true }; }
}
async function initAuth(){
  if (getToken()){
    const r = await probe(true);
    if (r.ok){ authRequired = r.required; enterApp(); return; }
    setToken("");
    showLogin(r.net ? "Could not reach the server." : "That token was rejected by the server.");
    return;
  }
  const r = await probe(false);
  if (r.ok && !r.required){ authRequired = false; enterApp(); return; }  // auth OFF
  showLogin(r.ok ? "" : (r.net ? "Could not reach the server." : "This server needs a token."));
}

$("loginform").addEventListener("submit", async (e) => {
  e.preventDefault();
  const val = $("token").value.trim();
  if (!val){ $("loginerr").textContent = "Enter the access token."; return; }
  setToken(val);
  const r = await probe(true);
  if (r.ok){ authRequired = r.required; $("loginerr").textContent = ""; enterApp(); }
  else { setToken(""); showLogin(r.net ? "Could not reach the server." : "Wrong token — try again."); }
});

$("signout").onclick = () => { setToken(""); location.reload(); };

function setSession(sid){ sessionId = sid; sessEl.textContent = sid; }
function scrollDown(){ chat.scrollTop = chat.scrollHeight; }
function bubble(role, text){
  const d = document.createElement("div");
  d.className = "msg " + role;
  d.textContent = text;
  chat.appendChild(d); scrollDown();
  return d;
}
function setPhase(label, cls){
  statusEl.textContent = label;
  statusEl.className = "pill" + (cls ? " " + cls : "");
}
function raw(line){
  if (rawtoggle.checked){
    rawlog.textContent += line + "\n";
    rawlog.scrollTop = rawlog.scrollHeight;
  }
}

function handle(ev, data, asstB){
  if (ev === "phase"){
    if (data === "retrieving") setPhase("looking in invoices\u2026", "busy");
    else if (data === "final" || data === "generating") setPhase("answering\u2026", "busy");
    else setPhase("phase: " + data, "busy");
  } else if (ev === "token"){
    tokCount += 1;
    tokEl.textContent = tokCount + " tokens";
    asstB.textContent += data;
    scrollDown();
  } else if (ev === "veto"){
    asstB.className = "msg veto";
    asstB.textContent += "\n\u2014 veto: " + data;
    setPhase("veto", "bad");
  } else if (ev === "done"){
    setPhase("done", "ok");
    if (!asstB.textContent) asstB.textContent = "(empty answer)";
  } else {
    asstB.textContent += "\n[" + ev + "] " + data;
  }
}

async function ask(question){
  if (busy) return;
  question = question.trim();
  if (!question) return;

  busy = true;
  tokCount = 0; tokEl.textContent = "0 tokens";
  sendB.disabled = true; newB.disabled = true; stopB.disabled = false;
  setPhase("sending\u2026", "busy");

  bubble("user", question);
  const asstB = bubble("assistant", "");
  aborter = new AbortController();

  try {
    const res = await fetch("/chat", {
      method: "POST",
      headers: Object.assign({ "Content-Type": "application/json" }, authHeaders()),
      body: JSON.stringify({ question: question, session_id: sessionId }),
      signal: aborter.signal,
    });

    const sidHdr = res.headers.get("X-Session-Id");
    if (sidHdr) setSession(sidHdr);

    if (!res.ok){
      if (res.status === 401){ setToken(""); location.reload(); return; }  // token became invalid
      let detail = "";
      try { detail = (await res.json()).detail || ""; } catch (e) { /* not json */ }
      const errHdr = res.headers.get("X-Chat-Error") || detail;
      asstB.className = "msg error";
      asstB.textContent = "[" + res.status + "] " + (errHdr || "request failed");
      setPhase("error", "bad");
      return;
    }

    const reader = res.body.getReader();
    const dec = new TextDecoder("utf-8");
    let buf = "";
    while (true){
      const r = await reader.read();
      if (r.done) break;
      buf += dec.decode(r.value, { stream: true });
      let i;
      while ((i = buf.indexOf("\n\n")) !== -1){
        const frame = buf.slice(0, i);
        buf = buf.slice(i + 2);
        raw(frame);
        let ev = "message", data = "";
        for (const line of frame.split("\n")){
          if (line.indexOf("event:") === 0) ev = line.slice(6).trim();
          else if (line.indexOf("data:") === 0){
            let dd = line.slice(5);
            if (dd.charAt(0) === " ") dd = dd.slice(1);
            data += (data ? "\n" : "") + dd;
          }
        }
        handle(ev, data, asstB);
      }
    }
    setPhase("done", "ok");
  } catch (err){
    if (err.name === "AbortError"){
      asstB.className = "msg stopped";
      if (!asstB.textContent) asstB.textContent = "[stopped]";
      else asstB.textContent += "\n[stopped]";
      setPhase("stopped", "stopped");
    } else {
      asstB.className = "msg error";
      asstB.textContent = "network error: " + err.message;
      setPhase("error", "bad");
    }
  } finally {
    busy = false;
    sendB.disabled = false; newB.disabled = false; stopB.disabled = true;
  }
}

sendB.onclick = () => { ask(qEl.value); qEl.value = ""; };
stopB.onclick = () => { if (aborter) aborter.abort(); };
newB.onclick = () => {
  setSession(newId());
  chat.innerHTML = "";
  rawlog.textContent = "";
  rawlog.scrollTop = 0;
  tokCount = 0; tokEl.textContent = "0 tokens";
  setPhase("idle");
};
qEl.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey){
    e.preventDefault();
    ask(qEl.value); qEl.value = "";
  }
});

setSession(sessionId);
initAuth();
</script>
</body>
</html>
"""


def register_ui(api: FastAPI) -> None:
    """Mount the single-file chat page on the existing app, same-origin.

    Two explicit ``GET`` routes, both serving the identical page, registered
    **before** the MCP sub-app mount in ``app.create_app`` so they win over the
    ``/`` sub-app. ``include_in_schema=False`` keeps it out of the API docs
    (it is a human page, not a JSON API). The login screen the page renders is
    driven by ``GET /me`` (see ``app.create_app``).
    """

    def page() -> HTMLResponse:
        return HTMLResponse(UI_HTML)

    api.get("/", include_in_schema=False)(page)
    api.get("/ui", include_in_schema=False)(page)


__all__ = ["UI_HTML", "register_ui"]
