# ERP P2P Reconciliation Agent

Read-only three-way match for procure-to-pay: **purchase order × goods receipt ×
invoice**, reconciled by deterministic code, with mismatches held in an exception
queue that carries all three source records as evidence. The agent drafts; a human
signs off. Nothing posts — there is no write path in v1.

Lane C of the Industrial AI infrastructure map: the ERP is the system of record,
agents reconcile, humans approve exceptions. See [`MISSION.md`](./MISSION.md) for the
full contract, taxonomy, and phase plan.

## What this does — in plain terms

*A non-technical introduction for the business people who will use the output.
The technical sections below go deeper.*

### The problem

Every supplier invoice has to agree with two other records: **what we ordered**
(the purchase order) and **what actually arrived** (the goods receipt). When the
three disagree — wrong quantity, wrong pack size, billed per case when we
ordered per unit, an invoice for something nobody ordered — a person has to
investigate: pull three documents, redo the arithmetic, decide what to do. That
is slow, error-prone, and it is where money leaks: overpaid invoices, disputed
deliveries, delayed approvals.

This agent does the checking automatically, and it does it safely:

- **It checks with exact arithmetic, not guesses.** Every comparison is
  deterministic code — quantities and prices are computed, never estimated.
- **It never decides on its own.** Anything that does not match is set aside
  for a human, with all the source documents attached as evidence.
- **It never touches the ERP.** The app reads and recommends; it has no write
  path at all. Nothing is posted, adjusted, or paid for by this tool.

### The parts, in plain words

The app is a pipeline: documents go in one end, a review report comes out the
other, and a human sits in the middle. The components below are listed in flow
order — intake, translation, checking, evidence, worklist, suggestions, notes,
decisions, report:

| # | Component | What it is | What it does for you |
|---|---|---|---|
| 1 | **Item master** (`models.py` + item files) | The single agreed description of every product: name, pack size, unit price, base unit. | The reference everything is checked against. "1 case of bolts" only means something once the master says a case holds 100. |
| 2 | **Loader** (`loader.py`) | The intake desk. Reads every document and rejects anything malformed — bad dates, unknown products, duplicate counts — before any comparison happens. | Garbage never enters a result, and every rejection is listed, never silent. |
| 3 | **Unit normaliser** (`normalise.py`) | The translator. Converts cases, packs, and units into the base unit before anything is compared. | A count of "4 cases" is compared as 4 × the master's pack size — and the pack claim itself is checked, not assumed. |
| 4 | **Reconciliation engine** (`reconcile.py`) | The checker. Compares the records three-way and classifies every mismatch with a fixed set of codes. | Every line ends in one of three verdicts: **pass**, **held** (needs a human), or **open** (a document is missing). The AI never does this arithmetic. |
| 5 | **Evidence pack** (`evidence.py`) | The attachment. Every hold carries the source records that produced it, side by side. | Reviewers see the mismatch without recomputing anything — the audit trail is built in. |
| 6 | **Exception queue** (`queue.py`) | The worklist. Held items wait here until a named person decides. | Decisions are recorded (who, when, what), not executed. The queue survives the run as JSON. |
| 7 | **Recommendation engine** (`recommend.py`) | The suggestion box. For each hold it drafts a correction: adjust the receipt, amend the purchase order, correct the invoice… | A proposal, never an action. A human approves or rejects — the app still changes nothing. |
| 8 | **Draft layer** (`draft.py`) | Optional short reviewer notes, written by a local AI model. | Every number in a note must appear in the source records or it is thrown out. No model available? A deterministic template is used instead — never silent. |
| 9 | **Sign-off sheet** (part of `queue.py`) | The decision form. A named owner approves or rejects each hold. | Validated all-or-nothing: one bad entry rejects the whole sheet. Recorded, never executed. |
| 10 | **Report & metrics** (`report.py` + `cli.py`) | The run summary: match rate, exceptions by type, sign-off progress, effort avoided. | The numbers a buyer's office tracks. Read-only output — the final line says so out loud. |
| 11 | **Two domains** | The same machine, run over two record sets: **procurement** (purchase order × goods receipt × invoice) and **inventory** (stock book × movements × cycle count). | One tool, one review process, two problems it solves. The domain is detected from the data, never configured. |
| 12 | **Lane B feeder** (`feeder.py`) | An optional input path: real extracted invoices from the sibling document-extraction project can replace the demo invoices. | Closes the loop document → record → reconciliation, with the same fail-closed validation. |

![ERP P2P Reconciliation Agent](./erp_p2p_reconciliation_agent_architecture.png)

## Why it exists

Extraction proves a field was *read*; reconciliation proves it *means* correctly. An
invoice can look perfectly readable and still need a buyer's decision — 2 cases billed
where 24 units were ordered. This agent checks what the fields **mean**, normalising
each document to base units against the item master before comparing anything.

## Quickstart

```bash
uv sync
uv run erp-p2p-reconcile            # text report over fixtures/demo
uv run erp-p2p-reconcile --fixtures fixtures/inventory/   # second domain: stock book × movements × cycle count
uv run erp-p2p-reconcile --fixtures fixtures/demo/ --review --draft \
    --signoff fixtures/demo/signoff.json   # the full success demo
uv run erp-p2p-reconcile fixtures/demo --lane-b fixtures/lane_b_demo  # two-lane demo:
                                     # Lane B extraction records replace the fixture invoices
uv run erp-p2p-reconcile --json     # machine-readable report (incl. batch metrics)
uv run erp-p2p-reconcile --review   # exception queue: three records side by side per hold
uv run erp-p2p-reconcile --draft --review   # + grounded reviewer notes from the local model
uv run erp-p2p-reconcile --queue-file queue.json   # persist the queue for review
uv run pytest                       # offline suite (no network, no credentials)
```

The deterministic core stays **stdlib-only** (dataclasses + `Decimal` + pure
functions). P4 layers its dependencies on top without changing the data shapes:
LangGraph orchestrates the pipeline, and LangFuse tracing is opt-in via env. The
drafting layer talks to a local OpenAI-compatible endpoint over stdlib `urllib`.

## What it reconciles

| Finding | Meaning |
|---|---|
| `unit_mismatch` | a document's pack-size claim contradicts the item master |
| `missing_gr` | invoiced, but no goods receipt on file |
| `qty_mismatch` | ordered ≠ received ≠ billed beyond tolerance (`short_ship` / `over_ship` / `under_bill` / `over_bill`) |
| `price_drift` | billed unit price vs PO price beyond tolerance |
| `orphan_gr` | goods receipt with no matching purchase order |

Rules are code, not prompts. The model never decides whether a line matches; it only
drafts notes about mismatches the code has already classified.

## Exception queue & review

Held lines and orphan receipts land in an **exception queue**. Pass and open lines
never enter it. Every queued line carries the source records behind it — the item
master, the PO line, the goods receipt, and the invoice — side by side, so a reviewer
sees the mismatch without recomputing anything.

Decisions are recorded, not executed: a named owner approves or rejects a hold, and
the queue persists to JSON so the audit trail survives the run and stays queryable.
Nothing posts — sign-off is a recorded decision, not a write-back.

```bash
uv run erp-p2p-reconcile --review                 # the reviewer's screen
uv run erp-p2p-reconcile --queue-file queue.json  # persist the queue
```

The drafting layer (P3) plugs into this queue, and the sign-off stub (P4)
records the decisions it already stores — see below.

## State machine, sign-off & batch metrics (P4)

One LangGraph state machine is the single code path: the CLI runs it, and the
offline suite runs the **same** graph with an injected fake draft client — so
demo and tests exercise identical code.

```
intake -> match -> queue -> [draft] -> [signoff] -> report
```

Drafting and sign-off are conditional nodes: no draft client, no drafting; no
decision sheet, no sign-off. The report is built from whatever ran. Fail-closed
exits are part of the contract — a bad dataset or a rejected decision sheet ends
the run with an error state, never a partial report.

**Sign-off stub.** `--signoff PATH` takes a JSON sheet of decisions:

```json
[
  {
    "entry_id": "PO-2026-0001/BOLT-M8",
    "action": "approve",
    "decided_by": "Ken",
    "note": "supplier confirmed the 0.16 price",
    "decided_at": "2026-12-20T12:00:00+00:00"
  }
]
```

The sheet is validated **all-or-nothing**: every record is checked (known entry,
`approve`/`reject` only, named owner, string note) before a single one is
recorded, so a malformed sheet cannot leave a half-signed queue. `decided_at`
passes through when present (deterministic demos) and is stamped otherwise.
`fixtures/demo/signoff.json` ships with the demo: one hold approved.

**Batch metrics.** Every run ends with the numbers a buyer's office would track:
auto-match vs exception rate over fully-matched lines (open lines are
incomplete, not exceptions — they never get an invoice to match against),
findings by code, draft source split, sign-off progress, and effort avoided.
The only estimate — `MANUAL_MATCH_MINUTES_PER_LINE = 5` in `report.py` — is
declared in code, labelled "(assumed)" in the output, and never used to decide
anything. Every figure is hand-reconcilable against the fixtures.

**LangFuse tracing (opt-in, fail-soft).** Set `LANGFUSE_PUBLIC_KEY` and
`LANGFUSE_SECRET_KEY` (plus `LANGFUSE_BASE_URL` if not the default) and each run
produces one trace named `ERP P2P Reconciliation` with a span per graph node;
template fallbacks also emit `draft_fallback` events. Telemetry never breaks the
pipeline: an unreachable server warns once and the run proceeds untraced. A
gitignored `.env` in the repo root is loaded at CLI start (family pattern,
`override=False` — exported variables win).

## Drafting layer (P3)

`--draft` asks a local OpenAI-compatible model to write a short reviewer note for
every queued exception. The model proposes; the code disposes:

- **Schema-checked** — output must be a JSON object with exactly `note` and
  `suggested_action`, both non-empty strings. Extra keys, wrong types, empty
  strings: all rejected.
- **Grounded** — every number in a drafted note must appear verbatim in that
  entry's own evidence. A model that computes "6.7% above PO" is inventing a
  number that is in no source record, and the verifier rejects it — even when
  the arithmetic is right.
- **Fallback, logged** — any schema, grounding, or endpoint failure drops to a
  deterministic template. The rejection reason is recorded on the draft
  (`verifier`) and reported on stderr. Fallbacks are never silent, and they
  never crash the run: drafting is advisory.

The reason code is always the classification's — the model cannot re-classify,
not even by injecting a `reason_code` key (extra key = schema violation).

Endpoint config resolves at call time from the environment (netops pattern):
`ERP_P2P_MODEL_BASE_URL`, `ERP_P2P_MODEL_ID`, `ERP_P2P_MODEL_API_KEY`,
`ERP_P2P_MODEL_TEMPERATURE` (clamped to 0–0.2 in code), `ERP_P2P_MODEL_TIMEOUT_S`.
Defaults target the local Strata endpoint; with no endpoint up, every note falls
back to its template and the run completes anyway.

## Lane B feeder (two-lane demo)

Extension #1 (see MISSION.md): extracted invoice records from the sibling
`rag_for_invoices_pg` lane can replace the fixture invoice source, closing the
loop **document → record → reconciliation**. The fixture dataset still supplies
items, POs, and goods receipts; `--lane-b DIR` swaps in the invoice source:

```bash
uv run erp-p2p-reconcile fixtures/demo --lane-b fixtures/lane_b_demo
```

The verdicts must be identical to the fixture run — the feeder changes the
invoice *source*, not the matching. A test enforces that equivalence, so any
drift in either lane fails the suite.

**What it reads.** A directory of `*.json` files in Lane B's extraction shape:
the `Invoice.model_dump()` payload the extraction tool writes next to the source
image (the same records live in Lane B's SQLite `invoices` store). Note: Lane
B's `outbox/` day dirs hold Markdown transcriptions plus processed images —
the structured payload is the JSON, not the Markdown.

**The honest gap — ERP linkage.** Lane B extracts what the document *says*: no
PO reference, no SKU, no UoM contract (its `unit` field is OCR prose like
"pcs"). Reconciliation needs linkage to the ERP. The feeder will not invent it
— guessing linkage is how bad postings happen — so it requires declared
extension fields, supplied upstream by a PO-aware extraction step or an ERP
join:

| Field | Where | Required |
|---|---|---|
| `po_id` | top level | yes — the PO this invoice bills against |
| `sku` | per line item | yes — the item-master identity |
| `uom` | per line item | yes — `unit` or `case` |
| `units_per_case` | per line item | loader enforces: required on case lines, absent on unit lines |

A record missing any of them is rejected with a ParseError that names the gap —
fail closed, same discipline as the fixture loader. Lenient-gate failures
(Lane B's `"ERROR"` marker values) are rejected too: a failed extraction is not
a document to reconcile. Everything else — unknown PO, SKU not on the PO,
fractional quantities, duplicate invoice ids — rides the loader's existing
validation, and the ParseError `file` column says `lane-b/...` so the receipt
names its lane.

Coupling is one-way and file-based: this repo never imports
`rag_for_invoices_pg`. If Lane B's schema drifts, the mapped record fails
loudly through validation — never silently.

## The second domain: inventory

Extension #4 (see MISSION.md): the same reconcile→queue→sign-off machine, run
over stock records instead of PO lines. Three independent representations per
SKU, mirroring the P2P anchor:

| # | Record | Role | P2P analogue |
|---|---|---|---|
| 1 | Stock book (`opening_balance`, `book_qty`) | the system of record's claim | the PO |
| 2 | Movements (receipts − issues) → derived qty | the transaction evidence | the GR |
| 3 | Cycle count (`counted_qty`) | the independent physical observation | the invoice |

A forecast is not a representation — the third record is a physical count, not
an estimate.

| Finding | Fires when |
|---|---|
| `unit_mismatch` | the count sheet's pack claim contradicts the item master |
| `ledger_drift` | `book_qty ≠ opening_balance + Σ receipts − Σ issues` — the book contradicts its own history |
| `missing_count` | stock book entry with no cycle count on file |
| `stock_mismatch` | counted ≠ book beyond tolerance, base units (`shortage` / `overage`) |
| `orphan_count` | cycle count for a SKU the stock book does not track |

```bash
uv run erp-p2p-reconcile --fixtures fixtures/inventory/   # no new flag — the domain is detected from the fixtures
```

Queue, evidence, drafting, sign-off, and report are shared unchanged —
inventory entries flow through the same `ExceptionEntry` shape. Recommendation
mode stays P2P-only in v1. The P2P report output is byte-identical across both
domains (golden-pinned by the suite).

## Layout

```
src/erp_p2p_reconciliation_agent/
  models.py     data model (frozen dataclasses, Decimal money)
  normalise.py  unit normalisation against the item master
  loader.py     fixture loading + schema validation (fail closed)
  reconcile.py  the deterministic three-way match
  evidence.py   source-record attachment for every verdict
  queue.py      exception queue + persisted decisions + sign-off + review view
  draft.py      LLM drafting layer: schema check, grounding verifier, fallback
  recommend.py  recommendation engine: drafted corrections for human approval
  feeder.py     Lane B input adapter: extraction payloads -> validated records
  graph.py      LangGraph state machine + opt-in LangFuse tracing (the one code path)
  report.py     batch metrics: rates, codes, drafts, sign-off, effort
  config.py     tolerances + model endpoint settings (declared business rules)
  cli.py        erp-p2p-reconcile entry point
fixtures/demo/  synthetic dataset — every taxonomy path fires (+ signoff.json)
fixtures/lane_b_demo/  Lane B extraction payloads mirroring the demo invoices
fixtures/inventory/  second-domain dataset — stock book, movements, cycle counts (+ signoff.json)
tests/          offline suite incl. an independent arithmetic re-check
```

## Recommendation mode

Every held line and orphan finding carries a **drafted correction proposal** in the
queue: what to correct, why, and the suggested values. The recommendation is a
PROPOSAL for human review, never an executed action — the trust model is unchanged.

```bash
uv run erp-p2p-reconcile --review   # recommendations render alongside evidence
uv run erp-p2p-reconcile --queue-file queue.json   # recommendations persist
```

**Recommendation types by mismatch code:**

| Mismatch | Recommendation | Target |
|---|---|---|
| `qty_mismatch` (short_ship) | GR adjustment or back-order | `gr` |
| `qty_mismatch` (over_ship) | PO amendment or reject excess | `po` |
| `qty_mismatch` (under_bill) | Invoice correction | `invoice` |
| `qty_mismatch` (over_bill) | Credit memo or corrected invoice | `invoice` |
| `price_drift` | PO price amendment or invoice correction | `invoice` or `po` |
| `missing_gr` | Record GR or supplier dispute | `gr` |
| `unit_mismatch` | Item master update or invoice correction | `item_master` |
| `orphan_gr` (PO not found) | Create PO or correct GR reference | `po` |
| `orphan_gr` (SKU not on PO) | Amend PO or correct GR | `po` |

Each recommendation carries:
- **kind**: the type of correction (`qty_correction`, `price_correction`, `gr_entry`,
  `po_amendment`, `investigation`)
- **target**: what would be corrected (`gr`, `po`, `invoice`, `item_master`,
  `manual_review`)
- **rationale**: deterministic, grounded in the mismatch evidence
- **suggested_values**: the proposed correction (e.g., `{"qty": 24}`, `{"variance": 20}`)

**Still no writes.** A human signs off on the recommendation (approve/reject) — the
sign-off is recorded in the audit trail, not executed against any system. The
recommendation is a proposal, not an action.
