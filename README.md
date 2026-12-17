# RAG & LangGraph — Hands-on Experiments

> 🎓 Educational experiments on the building blocks of **RAG pipelines** and
> **LangGraph state-machine agents** in Python, on
> [LangChain 1.x](https://python.langchain.com/docs/).
> Each folder is a self-contained [`uv`](https://docs.astral.sh/uv/) package that
> builds **one** idea on top of the last — from a raw API call, through embeddings
> into a vector DB, all the way to human-in-the-loop graph control flow and
> observability with LangFuse.
> Gets to know what each library piece actually does.

* [LangGraph concepts](https://langchain-ai.github.io/langgraph/concepts/low_level/)
* [LangGraph memory / checkpointing](https://langchain-ai.github.io/langgraph/concepts/persistence/)
* [LangGraph human-in-the-loop](https://langchain-ai.github.io/langgraph/how-tos/human-in-the-loop/)
* [LangChain RAG](https://python.langchain.com/docs/concepts/rag/)
* [Chroma vector DB](https://docs.trychroma.com/)
* [LangFuse docs](https://langfuse.com/docs)

---

# Just Imagine

> You have an INSTAR Surveillance Camera system. Someone wants to know two
> different things: *when was that car on license plate `K:SX:712` last seen* —
> and *what is the diagonal of the SONY IMX415-AAQR STARVIS sensor* those cameras
> are built on. Here comes the power of RAG — but only for the half the model can't
> answer from memory: the sensor question is answered by retrieving passages from
> the actual datasheet (a PDF in `rag_intro/assets/`), while the plate question
> comes from a (mock) database. One agent, two tools — the model decides which one
> each question is for. All thanks to Python, LangChain and a local LLM!
>
> ```
> Q1 (routes to Chroma tool): What is the diagonal of the SONY IMX415-AAQR STARVIS sensor?
> → 6.4 mm (Type 1/2.8) — retrieved from the datasheet passages in the vector DB
>
> Q2 (routes to plate tool): When was the car with license plate K:SX:712 last seen?
> → Wed Oct 14 12:01:45 PM HKT 2026, alarm triggered by Motion area 3
> ```

---

## 🛠️ What are these technologies used for?

**RAG** closes the gap between what an LLM *knows* and what it *should use*: your
documents get chunked, embedded and stored in a vector DB, then the most relevant
passages are retrieved and handed to the model as context.

| Building block | What it is |
| :-- | :-- |
| **Document loader** 📄 | `PyPDFLoader` — text out of a PDF, one page per document. |
| **Text splitter** ✂️ | `RecursiveCharacterTextSplitter` (fixed size/overlap) and `SemanticChunker` (split on embedding similarity → fewer, larger, topic-coherent chunks). |
| **Embeddings** 🧮 | `OpenAIEmbeddings` pointed at a local Ollama (`qwen3-embedding:0.6b`) — turns text into vectors. |
| **Vector DB** 🗄️ | **Chroma** — stores embeddings, answers "what is semantically closest to this query?". |
| **Retrieval** 🔎 | `similarity_search(query, k=3)` — the *R* in RAG. |
| **Agent + tools** 🤖 | `create_agent` + `@tool` — the model *chooses* between the RAG lookup and a hard-coded DB lookup. |

**LangGraph** takes those linear chains and turns them into explicit **state
machines**: nodes are functions, edges define control flow, and state is typed —
so loops, branches, parallelism, memory and human approval become just wiring.

| Building block | What it is |
| :-- | :-- |
| **StateGraph** 🕸️ | Nodes + edges (`START`/`END`) compiled into an executable graph. |
| **State schema** 📐 | A `TypedDict` or Pydantic model that every node reads from / writes to — including `Annotated[..., add]` **reducers** that *append* messages instead of overwriting. |
| **Conditional edges** 🔀 | A routing function picks the next node — the backbone of routing, ReAct and generator/evaluator loops. |
| **Checkpointer** 🧠 | `InMemorySaver` / `MemorySaver` + `thread_id` — the graph *remembers* previous runs on the same thread. |
| **`interrupt()` / `Command`** 🙋 | Human-in-the-loop: pause the graph, wait for a real decision, resume on the same thread. |

**LangFuse** adds the one thing a graph can't show you after the fact — *what
happened inside the run*: every model call, prompt, latency and token count
lands in an inspectable **trace**, and its **Prompt Management** moves the system
prompt out of the codebase into the UI, versioned and swappable at runtime.

| Building block | What it is |
| :-- | :-- |
| **`CallbackHandler`** 📡 | A plain LangChain callback — drop it into `config["callbacks"]` and every node, model call and token usage shows up in a LangFuse trace. Zero changes to the graph itself. |
| **`propagate_attributes`** 🏷️ | Trace-level context in a context manager: trace name, `user_id`, `session_id`, tags, metadata — and linking a generation to the exact prompt version it used. |
| **Prompt Management** 📝 | `langfuse.get_prompt(name, label)` — the prompt is fetched from the LangFuse UI at runtime; A/B-testing is just picking different labels. |

This repo is that stack in miniature: **embed documents** → **retrieve from them**
→ **drive it all as a graph** → **trace it with LangFuse**.

---

## 📚 Research — a tour of the folders

**The learning ladder (suggested order):**

```
📄 rag_intro              PDF → chunks → embeddings → Chroma → retrieval → RAG agent   (hello RAG)
🕸️ langgraph_intro/01     one node, one edge, a TypedDict state                        (hello world)
📐 02..04                 Pydantic state, message reducers, prompt chains
🕵️ 05                     hand-rolled ReAct loop (agent → tools → agent)
⚡ 06..07                 parallel branches + structured-output routing
🏭 08..09                 orchestrator/worker + generator/evaluator loop
🧠 10..11                 memory (checkpointer) + human-in-the-loop
📡 langgraph_hello_langfuse  one-node chatbot under LangFuse: tracing + prompt A/B   (hello observability)
🧾 rag_for_invoices     capstone: OCR extraction loop → 4-way storage → BM25 + Chroma retrieval → agent + MCP tools
🔐 peta_langgraph       agent → Peta secrets-vault gateway → live camera tools (zero credentials on disk)
🛡️ pipelock_peta_langgraph   same PoC + Pipelock firewall in front of the gateway (DLP-scanned MCP traffic)
```

### 📁 rag_intro

| 📁 Module | What's inside | 🎯 Takeaway |
| :-- | :-- | :-- |
| `test_api_calls.py` 💬 | A raw `openai`-SDK `responses.create(...)` call against the local Ollama endpoint — **no LangChain at all**. | What's underneath everything: it's just an OpenAI-compatible HTTP API. |
| `test_manual_embedding.py` 🧮 | `PyPDFLoader` reads the SONY IMX415 datasheet, `RecursiveCharacterTextSplitter` (100 chars / 20 overlap) chunks it, `OpenAIEmbeddings` (Ollama `qwen3-embedding:0.6b`) turns every chunk into a vector — printed, not stored. | Watch each stage of the RAG pipeline by hand: docs → chunks → vectors. |
| `create_db.py` 🗄️ | The same pipeline, but the end is `Chroma.from_documents(...)`, persisted to `src/rag_intro/db/`. | One call from "embeddings in a list" to "a queryable vector DB". |
| `create_db_symantic.py` ✂️ | `SemanticChunker` (Ollama embeddings, percentile breakpoints) produces **~19 large, topic-coherent chunks** instead of hundreds of tiny ones. | Chunk size is a *quality* decision, not just a size decision. |
| `test_rag_retrieval.py` 🔎 | `similarity_search("What is the diagonal of the SONY IMX415…?", k=3)`, the top passages are stuffed into a prompt, the chat model answers from context. | The **RAG in a sentence**: retrieve → augment → generate. |
| `main.py` 🤖 | `create_agent` with two `@tool`s — `sensor_spec_search` (Chroma similarity search over the datasheet) and `license_plate_list` (hard-coded alarm records). Three questions: one routes to each tool plus an **agent-memory** question that reuses previous answers. | The model is the router: one agent, two knowledge sources, zero branching code. |

### 📁 langgraph_intro

| 📁 Module | What's inside | 🎯 Takeaway |
| :-- | :-- | :-- |
| `01_langgraph_basics.py` 🕸️ | A `TypedDict` state, one node, `START → welcome → END`, compiled and invoked. | The **hello world**: graph, node, edge, state — nothing more. |
| `02_langgraph_schema_control.py` 📐 | State is a **Pydantic model** (`topic / post / processed_post`) with field descriptions instead of a dict. | Type your state so nodes can't silently pass garbage to each other. |
| `03_langgraph_handling_messages.py` 💬 | Three message lists in one state: manual append **vs** `Annotated[list, add]` **reducer** auto-append. | Reducers *merge* updates instead of overwriting them — how conversations accumulate. |
| `04_langgraph_prompts_chains.py` 🔗 | Scratchpad: `ChatPromptTemplate` built from messages, LCEL pipe `prompt | client`. | Prompt templates belong *outside* the graph, where they're reusable. |
| `05_langgraph_react.py` 🕵️ | A **hand-rolled ReAct loop**: `agent_node` (one model call) → conditional edge → `tool_node` (executes tool calls, appends `ToolMessage`s) → back to the agent, until it stops calling tools. Tools: search the **INSTAR camera wiki** via its Elasticsearch API + a URL-restricted page scraper. Built on the `AgentState` subclass. | See the agent loop with no framework magic: `bind_tools`, `tool_calls`, `tool_call_id` — and why errors get fed *back* to the model instead of crashing. |
| `06_langgraph_parallelization.py` ⚡ | `START` fans out to **three nodes at once** (same topic → three platform-flavoured posts), results land in separate state keys. | One edge per branch = parallelism for free. |
| `07_langgraph_routing.py` 🔀 | A `with_structured_output(...)` **decider node** picks `ig / x / li` (a `Literal` field), a conditional edge routes to the matching post node. | Structured output **is** control flow when you wire it to conditional edges. |
| `08_langgraph_ochestrator_worker.py` 🏭 | Orchestrator decomposes a query into a `list[str]` of task prompts (structured output) → one **`ThreadPoolExecutor`** worker per task → collector summarizes all results. | Multi-agent is just: *fan out work, collect it, and have a state schema carry everything*. |
| `09_langgraph_generator_evaluator.py` 🎭 | Generator writes a joke, evaluator (structured `funny: bool` + `feedback`) grades it, generator revises — looping until "funny" or **5 iterations max**. | Self-critique loop with an **iteration cap** — the loop *must* terminate. |
| `10_langgraph_memory.py` 🧠 | Same graph compiled with `InMemorySaver`; two invocations on the same `thread_id` → the second one **remembers** the first. (State key must be named `messages` for the `add_messages` reducer to kick in.) | Memory is a **checkpointer + thread id**, not a magic flag. |
| `11_langgraph_human-in-the-loop.py` 🙋 | An `approval` node calls **`interrupt()`** — the graph *pauses* and hands the question to you via `input()`. Answer `y/n`, resume with `Command(resume=...)` on the same `thread_id`, and the graph branches accordingly. | The graph can **stop and wait for a human** — approval flows, not just chat. |

### 📁 langgraph_hello_langfuse

One node, one model, one REPL — wrapped end-to-end in **LangFuse** so every
question becomes an inspectable trace.

* [What is LangFuse](https://mpolinowski.github.io/docs/IoT-and-Machine-Learning/AIOps/2026-11-11-what-is-langfuse/2026-11-11)

* [LangFuse Prompt Management](https://mpolinowski.github.io/docs/IoT-and-Machine-Learning/AIOps/2026-11-12-langfuse-prompt-managment/2026-11-12)

| 📁 Module | What's inside | 🎯 Takeaway |
| :-- | :-- | :-- |
| `config.py` ⚙️ | Loads the folder's `.env` (`OLLAMA_MODEL`, `OLLAMA_BASE_URL`, `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_BASE_URL`) via `python-dotenv`, then builds the shared `ChatOllama` model (qwen4 via Ollama), the LangFuse client and the `CallbackHandler`. | Secrets live in one `.env`; the rest of the package just imports ready-made objects. |
| `graph.py` 🕸️ | A `MessagesState` graph with a single `chatbot` node (`START → chatbot → END`). The system prompt is **not in the code** — it's fetched from LangFuse **Prompt Management** with a randomly picked label (`production` or `staging`), and `propagate_attributes(prompt=...)` tags the generation with the exact prompt version it used. | Prompts are config, not code: versioned, swappable and A/B-tested **at runtime**, no redeploy. |
| `main.py` 💬 | An interactive REPL (type `exit`/`quit` to leave). A "LOGIN" prompt sets the `user_id`, one `session_id` is minted per run, and every turn is wrapped in `propagate_attributes` (trace name, tags, metadata) around `graph.invoke(..., config={"callbacks": [langfuse_handler], ...})`. Prints the answer plus token usage from `usage_metadata`; `langfuse.flush()` ships the telemetry on the way out. | `session_id` + `user_id` is what glues scattered model calls together into **one readable conversation** in LangFuse. |

### 📁 rag_for_invoices

The capstone — everything above wired into one system: unattended OCR
extraction of invoice images (a best-of-4 scoring loop), four-way storage
(SQLite ground truth + BM25 corpus + ChromaDB + outbox files), and a
LangGraph agent that answers questions about what was ingested — quoting
stored values verbatim and never inventing them. Entirely local Ollama
(adds `glm-ocr:latest` for OCR); **680 offline tests** and a recorded
full-Ollama E2E run under `rag_for_invoices/e2e/`.

| 📁 Module | What's inside | 🎯 Takeaway |
| :-- | :-- | :-- |
| `ingestion/preprocessing/` 🔬 | `glm-ocr:latest` pulls candidate fields out of invoice images (JSON and HTML-table modes); a scoring policy grades each attempt and a **best-of-4 loop** retries before finalizing — a failed extraction still lands as an `ERROR` row, never a silent drop. | Extraction is a *budgeted loop*, not a one-shot prompt. |
| `ingestion/loop.py` 🔄 | The `inbox → outbox` lifecycle: serial batches (Ollama is single-tenant), and every file lands exactly once under `outbox/<YYYY-MM-DD>/` (original + processed image + `invoice.md`). | `inbox/` is a drop zone, not a store — files get *moved*, with no duplicates and no limbo. |
| `storage/` 🗄️ | `SqliteStore` (ground truth + BM25 corpus), `ChromaStore` (sentence chunks + embeddings), `AttemptStore` (history) — one writer, three readers. | "Four-way storage" means *every* invoice — including the broken ones — shows up in *every* store. |
| `server.py` + `bridge.py` 🔌 | A FastMCP server (`list_invoices`, `bm25_search`, `vector_search`, `get_ground_truth`, `query_invoices`, `process_inbox`, `extract_invoice`) bound into LangChain tools through a thin in-process bridge. | MCP tools are just functions with schemas — the CLI, the MCP server and the agent all bottom out in the same `loop` + `storage` code. |
| `agent.py` + `prompts.py` 🧠 | A LangGraph react agent with a hard "quote stored values or say it's not in the store" contract; BM25 first, confidence-gated, Chroma fallback. | Anti-hallucination is the retrieval gate + the prompt, not a post-hoc filter. |
| `tests/` ✅ | 680 tests with the embedding seam faked and the store factories monkeypatched. | A suite that passes with Ollama turned off. |

> **Two Postgres follow-ups sit next door.**
> [`rag_multisearch`](rag_multisearch/) is the one-DB / three-shapes proof of
> concept (pg_textsearch BM25 + pgvector + in-SQL RRF, port 5433);
> [`rag_for_invoices_pg`](rag_for_invoices_pg/) applies the same pattern to
> this capstone — behind a `POSTGRES_DSN` seam the retrieval stores move into
> one Postgres 18 container (port 5434), and with the DSN blank the original
> path stays byte-identical. Each folder's README opens with its own "why".

### 📁 peta_langgraph

The odd one out: no retrieval — the point here is the **credential boundary**,
proven end-to-end. A LangGraph agent talks to a real INSTAR camera through
**Peta**, an MCP gateway with an encrypted secrets vault: the agent's entire
secret surface is one access token, the camera password never touches disk, and
approved writes reach the live camera through the gateway's private set tool —
the agent process itself holds zero camera credentials.

| 📁 Module | What's inside | 🎯 Takeaway |
| :-- | :-- | :-- |
| `register_camera_server.py` 🔑 | Registers the live camera as a Peta RestApi (category 3) server via the Admin API: seeds the encrypted vault with basic-auth credentials, grants per-tool permissions. | Credentials are entered **once**, live only in the vault — this repo stores none of them. |
| `peta/instar-camera-restapi.yaml` 📋 | The Console paste-config matching what the registration script builds: synthetic `https://instar-camera.lan` hostname, `--add-host` to the camera IP, TLS tolerance for the self-signed cert. | The gateway rejects private-range IPs — reach the camera through DNS trickery, not a hardcoded address. |
| `src/peta_langgraph/camera.py` + `commands.py` 🧪 | Transport-agnostic capability layer: the three `/param.cgi` response shapes, the HTTP-200-with-failure-body quirk, two-phase write plans (validate → apply → read-back verify). | Tested contract knowledge outlives transport choices — the stdio design was deleted, this stayed. |
| `src/peta_langgraph/config.py` ⚙️ | Bootstrap settings only: gateway URL + API token + LLM backend. **No camera fields exist — that's the point.** | Authority to *request* an operation is separated from the authority to *execute* it. |
| `agent.py` + `cli.py` + `gateway_write.py` 🤖 | The LangGraph agent: only the gateway's *read* tool binds to the LLM; write plans are gated by `interrupt()`, then applied through the gateway's private *set* tool behind a pre-write field-coverage gate. Success is judged by the camera's own `response="200"` body line, never HTTP status. | The write tool stays invisible to the LLM: the model proposes, a human approves, the executor writes, a read-back verifies. |
| `tests/` ✅ | 46 offline tests — mock camera + fake gateway tools (conftest seam). | The read *and* write contracts are proven with no network in sight. |

### 📁 pipelock_peta_langgraph

A copy of `peta_langgraph` with a **second boundary** bolted on:
[Pipelock](https://github.com/luckyPipewrench/pipelock) — an open-source
security firewall for AI agents — runs in front of Peta's MCP gateway via
`docker-compose.yml`. Every MCP frame the agent sends or receives is DLP-scanned
at the listener before it reaches Peta; core-credential exfiltration hard-blocks
even in balanced mode (proven live with a synthetic AWS key — the folder's
EVIDENCE.md §10 records the run). The agent still holds exactly one secret, and
with the listener token absent the app falls back to direct gateway access.
→ [folder README](pipelock_peta_langgraph/README.md)

---

## 🧰 Run it

Every folder is its own `uv` **package** (**Python 3.14**, a `uv.lock` in each).
They all assume a **local Ollama** serving:

* **`qwen4:latest`** — the chat model
* **`qwen3-embedding:0.6b`** — the embedding model (`rag_intro`)

…on the OpenAI-compatible endpoint `http://localhost:11434/v1` — that's hardcoded
in each module, so to point anywhere else just edit those kwargs.

```sh
# once, so Ollama is answering on :11434
ollama serve              # if it isn't already running
ollama pull qwen4:latest
ollama pull qwen3-embedding:0.6b
```

### rag_intro (suggested order)

The `test_*` scripts use **CWD-relative paths** (`src/rag_intro/...`) — run them
**from inside the folder**.

```sh
cd rag_intro
uv sync                   # fills this folder's own .venv

uv run python src/rag_intro/test_api_calls.py         # 1. raw API call, no LangChain
uv run python src/rag_intro/test_manual_embedding.py  # 2. PDF → chunks → vectors (manual)
uv run python src/rag_intro/create_db.py              # 3. build the Chroma DB
#    …or: uv run python src/rag_intro/create_db_symantic.py   (semantic chunking variant)
uv run python src/rag_intro/test_rag_retrieval.py     # 4. retrieve + answer from context
uv run python src/rag_intro/main.py                   # 5. the agent: RAG + plate tools
```

### langgraph_intro

The modules are run as modules (01–04 & 10 also execute on import, so both styles
work).

```sh
cd langgraph_intro
uv sync

# in learning order:
uv run python -m langgraph_intro.01_langgraph_basics
uv run python -m langgraph_intro.02_langgraph_schema_control
uv run python -m langgraph_intro.03_langgraph_handling_messages
uv run python -m langgraph_intro.04_langgraph_prompts_chains
uv run python -m langgraph_intro.05_langgraph_react          # interactive: asks you a question
uv run python -m langgraph_intro.06_langgraph_parallelization
uv run python -m langgraph_intro.07_langgraph_routing
uv run python -m langgraph_intro.08_langgraph_ochestrator_worker
uv run python -m langgraph_intro.09_langgraph_generator_evaluator
uv run python -m langgraph_intro.10_langgraph_memory
uv run python -m langgraph_intro.11_langgraph_human-in-the-loop   # interactive: y/n prompt
```

### langgraph_hello_langfuse

This one needs Ollama **plus a LangFuse project** (cloud account or self-hosted)
and its API keys. `config.py` loads the folder's own `.env` (gitignored, like the
other folders'); at minimum:

```env
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_BASE_URL=https://cloud.langfuse.com   # or your self-hosted instance
# OLLAMA_MODEL=qwen4:latest                  # optional override
# OLLAMA_BASE_URL=http://localhost:11434       # optional override
```

…and one **text prompt** named **`hello-world-system-prompt`** in LangFuse →
**Prompt Management**, with two labels — **`production`** and **`staging`**.
The graph randomly picks one label per run, *that's* the live A/B test (each
generation in the traces is stamped with the prompt version it actually used).

```sh
cd langgraph_hello_langfuse
uv sync

uv run python -m langgraph_hello_langfuse.main   # interactive REPL; type `exit` to leave
```

> ⚠️ It fails fast if anything is missing: no Ollama, a `.env` without valid keys,
> or the prompt/labels not existing in the LangFuse UI yet (`get_prompt` throws
> before the first answer). Check the LangFuse **Traces** UI as you go — every
> turn lands in the session you created.

> 💡 The `[project.scripts]` entry points (`rag_intro`, `langgraph-intro`,
> `langgraph-hello-langfuse`) all point at each package's `__init__.py` — where `main()`
> is either a leftover stub that just prints "Hello from…", or missing entirely
> (the LangFuse folder's `__init__.py` is empty, so that one can't run at all).
> Run the real experiments as shown above instead.

### rag_for_invoices

Needs **three** Ollama models (adds `glm-ocr:latest` for OCR) and a
`rag_for_invoices/.env` — see the folder's `.env.example`; every key has a
default, so an empty `.env` works. `inbox/` ships with 15 fixture invoices.

```sh
cd rag_for_invoices
uv sync

rag-for-invoices process-inbox                                 # extract inbox/ → outbox/<date>/
rag-for-invoices chat "What did Nordwind charge in March?"     # ask the store
uv run pytest                                                  # 680 tests, fully offline
```

Exit codes: `0` done · `1` failure (the report is still printed — nothing
hidden) · `2` usage error — cron- and systemd-friendly.

### peta_langgraph

Needs a running **Peta gateway** on `:3002` and a `peta_langgraph/.env` — see
the folder's `.env.example`; the falsifiable hygiene grep for the whole folder
lives in its README. Its chat-model target is `qwen4:latest`.

```sh
cd peta_langgraph
uv sync

uv run python register_camera_server.py        # once: register the camera in Peta (needs peta_owner_token in .env)
peta-langgraph                              # chat with the camera: ask questions, approve write plans, read back
uv run pytest                                 # 46 tests, fully offline
```

**Notes:**

* ⚠️ `05_langgraph_react` needs **real outbound internet** to the INSTAR wiki
  (`search.instar.wiki` + `wiki.instar.com`). The scraper only touches
  `https://wiki.instar.com/` URLs by construction.
* `create_db*.py` (re)writes `src/rag_intro/db/` — the persisted vector DB is the
  same directory `test_rag_retrieval.py` and `main.py` read from.
* The models are local and non-deterministic; "funny" is whatever model 09's
  evaluator says it is today.
* `langgraph_hello_langfuse` is the only folder that talks to something beyond
  Ollama — your LangFuse instance (cloud or self-hosted) has to be reachable,
  and the keys live in that folder's own `.env`.
