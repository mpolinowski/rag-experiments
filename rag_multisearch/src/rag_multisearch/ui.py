"""Operator surface: one query box, three retrieval modes, raw scores.

Styled after rag_for_invoices' ui.py — same dark palette, same shape: ONE
dependency-free file (inline HTML/CSS/JS, no framework, no CDN, no build
step) served same-origin by FastAPI, so there is no CORS anywhere.

The page deliberately shows RAW scores (negative BM25, cosine distance, RRF)
rather than the repo's normalized confidences — the comparison against the
MCP servers is only honest if the numbers here are unmassaged.
"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from . import config, db, embed, query

UI_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>rag-multisearch</title>
<style>
  :root { --bg:#0e1116; --panel:#161b22; --border:#262d39; --fg:#e6edf3;
          --muted:#8b97a7; --accent:#4d8dff; --ok:#3fb950; --bad:#f85149;
          --warn:#d29922; }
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
  .pill.ok { color:#b7e6c0; border-color:var(--ok); }
  .pill.bad { color:#ffc2bf; border-color:var(--bad); }
  .pill.busy { color:#cfe0ff; border-color:var(--accent); }
  main { flex:1; overflow:auto; padding:16px 14px; display:flex; flex-direction:column; gap:12px; }
  .toolbar { display:flex; gap:8px; align-items:center; flex-wrap:wrap; max-width:960px; margin:0 auto; width:100%; }
  #q { flex:1; min-width:260px; background:var(--bg); color:var(--fg);
       border:1px solid var(--border); border-radius:8px; padding:9px 11px; font:inherit; }
  #q:focus { outline:none; border-color:var(--accent); }
  .modes { display:flex; border:1px solid var(--border); border-radius:8px; overflow:hidden; }
  .modes button { border:none; border-radius:0; background:transparent; color:var(--muted);
                  padding:9px 14px; font:inherit; cursor:pointer; }
  .modes button.active { background:var(--accent); color:#fff; font-weight:600; }
  .toolbar label { display:flex; gap:6px; align-items:center; font-size:12px; color:var(--muted); }
  .toolbar input[type=number] { width:64px; background:var(--bg); color:var(--fg);
       border:1px solid var(--border); border-radius:8px; padding:8px; font:inherit; }
  button.primary { font:inherit; cursor:pointer; border-radius:8px; padding:9px 16px;
       border:1px solid var(--accent); background:var(--accent); color:#fff; font-weight:600; }
  button:disabled { opacity:.45; cursor:not-allowed; }
  .meta { max-width:960px; margin:0 auto; width:100%; font-size:12px; color:var(--muted); }
  #results { max-width:960px; margin:0 auto; width:100%; display:flex; flex-direction:column; gap:10px; }
  .card { background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:10px 12px; }
  .rowline { display:flex; gap:10px; align-items:center; flex-wrap:wrap; }
  .rank { font-size:12px; color:var(--muted); border:1px solid var(--border);
          border-radius:999px; padding:1px 8px; }
  .scores { font:12px/1.5 ui-monospace, SFMono, Menlo, Consolas, monospace; color:#9db3cc; margin-top:6px; }
  .snippet { margin-top:6px; color:var(--fg); font-size:13px; }
  .snippet mark { background:color-mix(in srgb, var(--warn) 45%, transparent); color:var(--fg);
                   border-radius:3px; padding:0 2px; }
  .empty { color:var(--muted); padding:20px; text-align:center; }
  footer { border-top:1px solid var(--border); background:var(--panel); padding:8px 14px; }
  .hint { max-width:960px; margin:0 auto; color:var(--muted); font-size:12px; }
</style>
</head>
<body>
<header>
  <h1>rag-multisearch</h1>
  <span class="pill" id="health">connecting…</span>
  <span class="pill" id="status"></span>
</header>
<main>
  <div class="toolbar">
    <input id="q" placeholder="Search invoices — e.g. &quot;acme net 30 wire&quot;" autofocus>
    <div class="modes">
      <button data-mode="keyword">keyword</button>
      <button data-mode="semantic">semantic</button>
      <button data-mode="hybrid" class="active">hybrid</button>
    </div>
    <label>k <input id="k" type="number" min="1" max="50" value="8"></label>
    <label id="wlabel" title="semantic weight in the hybrid RRF (0 = keyword only, 1 = semantic only)">
      vec <input id="w" type="range" min="0" max="100" value="50"> <span id="wval">0.50</span>
    </label>
    <button id="go" class="primary">Search</button>
  </div>
  <div class="meta" id="meta"></div>
  <div id="results"></div>
</main>
<footer><div class="hint" id="hint"></div></footer>
<script>
const $ = (id) => document.getElementById(id);
let mode = 'hybrid';

const HINTS = {
  keyword: 'pg_textsearch BM25 — raw score is NEGATIVE; more negative = better. ' +
           '(The repo\u2019s MCP bm25_search normalizes s/(1+s) with a 0.30 cutoff — these are pre-normalization.)',
  semantic: 'pgvector cosine distance via <=> — 0 = identical, 2 = opposite. similarity = 1 \u2212 distance. ' +
            '(The repo\u2019s _vector_confidence maps distance as 1 \u2212 d/2.)',
  hybrid: 'RRF fused in SQL: kw_weight/(60+rank) + vec_weight/(60+rank). Higher = better. ' +
          'Fusion lives in the database here — in the repo it is the agent\u2019s judgment call.',
};

function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g,
    (c) => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}
function hl(s) {
  return esc(s).replaceAll('BM25START', '<mark>').replaceAll('BM25END', '</mark>');
}
function scoreLine(r) {
  if (mode === 'keyword')
    return `bm25 score ${r.score.toFixed(4)} <span style="color:var(--muted)">(negative = match, more negative = better)</span>`;
  if (mode === 'semantic')
    return `distance ${r.distance.toFixed(4)} · similarity ${r.similarity.toFixed(4)}`;
  return `rrf score ${r.score.toFixed(6)} <span style="color:var(--muted)">(higher = better)</span>`;
}
function render(data) {
  const el = $('results');
  $('meta').textContent =
    `${data.count} result${data.count === 1 ? '' : 's'} · ${data.elapsed_ms} ms · effective mode: ${data.effective_mode}`;
  if (!data.count) { el.innerHTML = '<div class="empty">No results.</div>'; return; }
  el.innerHTML = data.results.map((r, i) => `
    <div class="card">
      <div class="rowline">
        <span class="rank">#${i + 1}</span>
        <strong>${esc(r.invoice_number || 'no invoice #')}</strong>
        <span class="pill">${esc(r.bill_from_name || '?')} \u2192 ${esc(r.bill_to_name || '?')}</span>
        <span class="pill">${esc(r.currency || '')} ${r.total != null ? Number(r.total).toFixed(2) : ''}</span>
      </div>
      <div class="scores">${scoreLine(r)}</div>
      ${r.snippet ? `<div class="snippet">${hl(r.snippet)}</div>` : ''}
    </div>`).join('');
}
async function run() {
  const q = $('q').value.trim();
  if (!q) { $('q').focus(); return; }
  const body = { q, mode, k: parseInt($('k').value, 10) || 8,
                 semantic_weight: parseInt($('w').value, 10) / 100 };
  $('go').disabled = true;
  $('status').textContent = 'searching\u2026'; $('status').className = 'pill busy';
  try {
    const res = await fetch('/search', { method: 'POST',
      headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `HTTP ${res.status}`);
    }
    render(await res.json());
    $('status').textContent = 'ok'; $('status').className = 'pill ok';
  } catch (e) {
    $('status').textContent = String(e.message || e); $('status').className = 'pill bad';
  } finally { $('go').disabled = false; }
}
function setMode(m) {
  mode = m;
  document.querySelectorAll('.modes button').forEach((b) =>
    b.classList.toggle('active', b.dataset.mode === m));
  $('wlabel').style.display = m === 'hybrid' ? '' : 'none';
  $('hint').textContent = HINTS[m];
}
document.querySelectorAll('.modes button').forEach((b) =>
  b.addEventListener('click', () => setMode(b.dataset.mode)));
$('go').addEventListener('click', run);
$('q').addEventListener('keydown', (e) => { if (e.key === 'Enter') run(); });
$('w').addEventListener('input', () => { $('wval').textContent = (parseInt($('w').value, 10) / 100).toFixed(2); });
fetch('/health').then((r) => r.json()).then((h) => {
  $('health').textContent =
    `${h.invoices} invoices · ${h.embedded} embedded · pg_textsearch ${h.pg_textsearch} · pgvector ${h.pgvector}`;
  $('health').className = 'pill ok';
}).catch(() => { $('health').textContent = 'database unreachable'; $('health').className = 'pill bad'; });
setMode('hybrid');
</script>
</body>
</html>
"""


class SearchRequest(BaseModel):
    q: str = Field(min_length=1, max_length=300)
    mode: Literal["keyword", "semantic", "hybrid"] = "hybrid"
    k: int = Field(default=8, ge=1, le=50)
    semantic_weight: float = Field(default=0.5, ge=0, le=1)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Fail fast with a readable message if Postgres isn't up yet.
    try:
        db.get_pool()
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            f"cannot reach Postgres at {config.PG_HOST}:{config.PG_PORT} "
            f"({config.PG_DB}): {exc}. Start it with `docker compose up -d`."
        ) from exc
    yield
    db.close_pool()


app = FastAPI(title="rag-multisearch", lifespan=lifespan)


@app.get("/", response_class=HTMLResponse)
def home() -> HTMLResponse:
    return HTMLResponse(UI_HTML)


@app.get("/health")
def health() -> dict:
    with db.connection() as conn:
        row = conn.execute(
            """
            SELECT count(*) AS invoices,
                   count(embedding) AS embedded,
                   (SELECT extversion FROM pg_extension WHERE extname = 'pg_textsearch') AS pg_textsearch,
                   (SELECT extversion FROM pg_extension WHERE extname = 'vector') AS pgvector
            FROM invoices
            """
        ).fetchone()
    return dict(row) if row else {}


@app.post("/search")
def search(req: SearchRequest) -> dict:
    q = req.q.strip()
    if not q:
        raise HTTPException(422, "Type a search query.")

    # Same degeneration rule as the demo: a hybrid at weight 0 or 1 IS the
    # single-retriever mode, not a weighted blend of one with nothing.
    effective = req.mode
    weight = req.semantic_weight
    if effective == "hybrid" and weight == 0:
        effective = "keyword"
    elif effective == "hybrid" and weight == 1:
        effective = "semantic"

    started = time.perf_counter()
    with db.connection() as conn:
        if effective == "keyword":
            results = query.keyword_search(conn, q, req.k)
        else:
            vector = embed.embed([q])[0]
            if effective == "semantic":
                results = query.semantic_search(conn, q, vector, req.k)
            else:
                results = query.hybrid_search(
                    conn, q, vector, 1 - weight, weight, max(20, req.k * 2), req.k
                )
    elapsed_ms = (time.perf_counter() - started) * 1000
    return {
        "effective_mode": effective,
        "elapsed_ms": round(elapsed_ms, 1),
        "count": len(results),
        "results": results,
    }


def main() -> None:
    import uvicorn

    uvicorn.run(app, host=config.UI_HOST, port=config.UI_PORT, log_level="info")


if __name__ == "__main__":
    main()