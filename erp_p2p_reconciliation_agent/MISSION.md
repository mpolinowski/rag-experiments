# MISSION — erp_p2p_reconciliation_agent

> Lane C of the Industrial AI infrastructure map: **ERP as system of record → agents
> reconcile → humans approve exceptions.** The family's other lanes are built
> (`netops_agent` / `netops_iot_alarmserver_agent` = Lane D, `rag_for_invoices` = Lane B
> intake). This is the business-records lane — and it closes the loop Lane B cannot:
> `rag_for_invoices_pg/MISSION.md` finding F2 says the invoice quality gate scores field
> *presence*, not correctness. Extraction says the invoice was read correctly;
> **reconciliation says whether it means correctly.**
>
> Corpus grounding: erp/08 (invoice matching = the concrete ROI anchor; the agent's verbs
> are literally "match, flag, draft"), erp/16 (invoice-to-PO matching runs in SAP/D365/
> NetSuite today; projects stall when agents ignore the ERP data model), erp/22 (capability
> 1: agents plan/release/reconcile, humans approve exceptions), erp/23 (the 5% path: prove
> one narrow workflow, measure hours saved, replicate — not rebuild), sdlc/15 (unit
> reconciliation across three representations is *this repo's author's own system*,
> documented as an industry pattern).
>
> Design doctrine inherited from the `how-to-build-test-specialize-an-agent` skill and the
> NetOps family: **rules are code, verdicts are the model's**; fail-closed; every decision
> leaves a receipt.

## Purpose

Build a **read-only** procure-to-pay reconciliation agent over a synthetic mini-ERP:
purchase orders, goods receipts, invoices, and an item master as structured records.
The agent reconciles every PO line across the three representations, holds mismatches in
an exception queue **with all three source records attached as evidence**, and drafts
exception notes with a local model — while the arithmetic itself stays deterministic code.
Nothing posts; the write path does not exist in v1.

**Success = one offline demo:**

```bash
uv run erp-p2p-reconcile --fixtures fixtures/demo/
```

→ report: N lines auto-passed (evidence attached) · M lines held in the exception queue
(draft note + reason code, grounded) · sign-off stub approves one hold → decision recorded ·
zero writes anywhere. Every number in the report hand-reconcilable against the fixtures.

No hardware probing, no ERP license, no vendor API, no network in tests. The only
external dependency is a local OpenAI-compatible LLM endpoint (Strata/Ollama, same
`.env` pattern as `netops_iot_alarmserver_agent`), and only from P3 on.

## Domain contract — the ground truth this PoC is built from

### The three representations (sdlc/15, verbatim pattern)

Quantity for one PO line exists in three shapes that must normalise to base units
*before* any comparison:

| Source | Shape | Example |
|---|---|---|
| Invoice line | cases × pack size | 2 cases × 12 units/case = **24 units** |
| Purchase order | units or cases (declared UoM) | PO: 24 units |
| Goods receipt | units received | GR: 24 units |

Worked example that must pass: `2 × 12 = 24 = 24 = 24 ✓`.
The failure the lane exists for: *"the invoice can look right and still need a buyer's
decision"* — readable numbers, mismatched meaning (2 cases billed where 24 units were
ordered). **Check what the fields MEAN, not whether they were read correctly.**

### Item master

`sku · description · base_uom · pack_size · unit_price` — the anchor. Pack size and
price on documents are checked *against the master*, never trusted from the document.

### Mismatch taxonomy (v1 — deterministic, one enum per hold)

| Code | Condition (after normalisation) |
|---|---|
| `qty_mismatch` | ordered ≠ received ≠ billed beyond tolerance (subtype: `short_ship` / `over_ship` / `over_bill` / `under_bill`) |
| `price_drift` | billed unit price vs PO unit price beyond configured tolerance |
| `unit_mismatch` | pack size / UoM on a document contradicts the item master |
| `missing_gr` | invoice line with no goods receipt against its PO |
| `orphan_gr` | goods receipt with no matching PO line |

Tolerances are configurable per run (defaults: qty exact, price 0.5%); a tolerance is a
**declared business rule in config**, never a model judgement.

### What the agent may NOT do (v1)

- Decide whether a line matches — arithmetic is code; the model never touches it.
- Post, write back, adjust, or close anything — there is no write path to call.
- Invent a number — every figure in a drafted note must appear verbatim in a source
  record (grounding verifier, P3).

## Architecture

```
fixtures: items / POs / GRs / invoices (structured records, designed mismatches)
   │
   ▼
loader + validation (schema-first; malformed record → parse_errors, fail closed)
   │
   ▼
unit normalisation (cases × pack → base units; against item master, not documents)
   │
   ▼
deterministic reconciliation core (pure functions)
   │  match: qty · price · UoM consistency · GR linkage
   │  classify → mismatch enum + evidence refs
   ▼
exception queue (held lines carry ALL THREE source records side by side)
   │  pass lines: evidence attached, never queued
   │
   ▼
LLM drafting layer (local endpoint) — notes + reason codes from ALREADY-CLASSIFIED mismatches
   │  grounding verifier: cited values must exist in source records
   │  schema failure → deterministic template fallback, never silent
   ▼
human sign-off stub (approve / reject a hold — recorded, audited)
   │
   ▼
metrics report (lines passed · lines held · exception rate · hand-checkable)
```

LangGraph (P4) wires intake → match → classify → draft → queue → sign-off as an
explicit state machine with LangFuse traces; the nodes above are the same machine the
CLI runs offline.

## Modules (target layout)

```
src/erp_p2p_reconciliation_agent/
  loader.py        # fixture loading + schema validation (fail closed)
  normalise.py     # unit/UoM normalisation against item master (pure)
  reconcile.py     # the deterministic core: match + classify (pure functions)
  evidence.py      # source-record attachment for every verdict
  queue.py         # exception queue + sign-off decisions (persisted)
  draft.py         # LLM note drafting + grounding verifier + fallback
  graph.py         # LangGraph state machine + LangFuse (P4)
  report.py        # metrics report (P4)
  cli.py           # erp-p2p-reconcile entry point
tests/             # offline suite: gold fixture set, property tests, grounding tests
fixtures/          # synthetic demo + stress sets (designed expected outcomes)
```

## Trust model (inherited, non-negotiable)

1. **Rules are code, not prompts.** The model decides what to *say* about a mismatch,
   never *whether* one exists.
2. **Model proposes, code disposes.** Every model output passes schema + grounding
   checks before it reaches the queue; failures fall back to a deterministic template
   and are logged.
3. **Reads separated from writes — v1 has no writes at all.** Sign-off is the only
   human action and it is recorded, not executed against any system.
4. **Fail closed.** Malformed fixtures, schema violations, model timeouts → held or
   errored loudly; nothing silently dropped, nothing silently passed.
5. **Receipts everywhere.** Every match/hold decision persists its inputs, verdict, and
   evidence refs — the audit trail is the demo.

## Test strategy

- **Offline suite, zero network** — fake LLM responses injected at the seam (same
  injectable-seam style as `netops_agent`): clean model, malformed model, model that
  invents numbers.
- **Gold fixture set** — every designed mismatch has a designed expected verdict; the
  suite fails if any classification drifts.
- **Property tests for normalisation** — round-trip invariant: `cases × pack_size`
  always equals base units, for every fixture item; UoM edge cases (single units,
  fractional packs rejected, master-missing SKUs rejected).
- **Grounding tests** — a fake model citing a number absent from all source records
  must be rejected by the verifier; the fallback path must fire and be logged.
- **Independent arithmetic re-check** — a second deterministic pass recomputes the
  core arithmetic; matcher and re-checker share no code path.

## Phases & acceptance gates

| Phase | Scope | Gate |
|-------|-------|------|
| **P0** | scaffold: uv deps, config, fixture loader + schema validation, `fixtures/demo/` with designed mismatches, CLI skeleton (align the `pyproject.toml` script entry — currently the `uv init` default — with `erp-p2p-reconcile`) | loader round-trips all fixtures; malformed record → `parse_errors`, never a crash; clean subset reconciles 100% pass; offline suite green |
| **P1** | deterministic reconciliation core: normalisation + line matching + mismatch taxonomy (pure functions) | every designed mismatch classified exactly as specified; independent arithmetic re-check passes; property tests green |
| **P2** | evidence store + exception queue + review view (three source records side by side per hold) | every held line carries all three records; pass lines never enter the queue; decisions queryable and persisted |
| **P3** | LLM drafting layer (notes + reason codes) + grounding verifier + deterministic fallback | grounded notes only; injected fake numbers rejected by the verifier; fallback exercised and logged; all model output schema-checked |
| **P4** | LangGraph state machine + LangFuse traces + sign-off stub + metrics report | end-to-end fixture run: traces visible in LangFuse, queue populated, sign-off recorded, report numbers hand-reconcilable against fixtures |

Each phase ends with the offline suite green. No phase starts before the previous
gate passes, measured, not felt.

## Out of scope (PoC)

- Real ERP integration (SAP/NetSuite/D365 APIs) and any write-back/posting — the
  approved-action rung is the roadmap, not this repo.
- Document OCR — that is the `rag_for_invoices` lane (Lane B), the upstream feeder.
  Wiring its extracted invoice fields in as a real input is the first extension,
  not a phase.
- Multi-currency, tax/VAT logic, supplier portals, email intake.
- Volume/concurrency tuning; single-process fixtures only.
- Web UI — CLI + report output only.

## Extensions (roadmap, not committed)

1. **Lane B feeder — BUILT 2026-12-20** (see README "Lane B feeder"): consume
   `rag_for_invoices_pg` extraction output as a real invoice source — the two-lane demo
   (document → record → reconciliation). Run it with `--lane-b DIR`.
   - **Lives in this repo as an optional input adapter, not a separate repo.** The feeder
     has no trigger, loop, or verifier of its own — it is a format converter from Lane B's
     extraction payloads into this repo's invoice-record shape, handed to the existing
     fail-closed loader. One idea per package: the idea is reconciliation; consuming Lane B's
     output is one input path to that idea.
   - **What Lane B actually emits (verified against the source, 2026-12-20):** the `outbox/`
     day dirs hold Markdown transcriptions plus processed images; the structured payload is
     the extraction tool's JSON (`Invoice.model_dump()` shape, written next to the source
     image, same records in the SQLite `invoices` store). The feeder reads that JSON shape
     from a directory of `*.json` files.
   - **Coupling stays one-way and file-based.** This repo never imports `rag_for_invoices_pg`;
     the adapter reads its output format only. If Lane B's schema drifts, the adapter fails
     loudly through the same validation the fixture loader already does — fail-closed, same
     discipline.
   - **The honest gap — ERP linkage.** Lane B extracts what the document *says*: no PO
     reference, no SKU, no UoM contract (its `unit` field is OCR prose). Reconciliation needs
     ERP linkage. The feeder therefore requires declared extension fields — `po_id` (top
     level), `sku` and `uom` per line — supplied upstream by a PO-aware extraction step or an
     ERP join, never invented by the adapter. A record missing them is rejected with a
     ParseError that names the gap. Field presence ≠ correctness (Lane B finding F2) applies
     doubly here: a document without linkage cannot reconcile, and guessing linkage is how
     bad postings happen.
   - **The test for a separate repo:** if the feeder grows into its own watcher — monitoring
     the invoice inbox, reconciling extracted fields against POs continuously, escalating
     low-confidence documents — with its own capture seam, store, and rules, it becomes a
     sibling of `netops_iot_alarmserver_agent`. That is the endgame of the two-lane demo,
     not the first extension.
2. **Postgres variant:** the `rag_multisearch` single-DB pattern (relational + BM25 +
   pgvector in one database) for the record store.
3. **Recommendation mode — BUILT 2026-12-20** (see README "Recommendation mode"): drafted
   corrections (GR adjustment, PO amendment) presented for approval — still no automatic
   writes. Every held line and orphan finding carries a proposal in the queue: what to
   correct, why, and the suggested values. The trust model is unchanged — the model
   proposes, code disposes, humans approve.
   - **Lives in this repo as an extension, not a separate repo.** The recommendation engine
     has no trigger, loop, or store of its own — it is a deterministic generator of
     correction proposals from the mismatch evidence already in the queue. One idea per
     package: the idea is reconciliation; recommending a correction is one output path to
     that idea.
   - **Recommendation types by mismatch code:**
     - `qty_mismatch` (short_ship) — GR adjustment or back-order
     - `qty_mismatch` (over_ship) — PO amendment or rejection of excess
     - `qty_mismatch` (under_bill/over_bill) — invoice correction or credit memo
     - `price_drift` — PO price amendment or invoice correction
     - `missing_gr` — GR entry or supplier dispute
     - `unit_mismatch` — item master update or invoice pack-size correction
     - `orphan_gr` — PO creation/amendment or GR correction
   - **Recommendations are proposals, never actions.** They are recorded in the queue
     alongside the evidence and draft note, rendered in the review view, and persisted with
     the queue file. A human signs off on the recommendation (approve/reject) — the sign-off
     is recorded, not executed. Nothing posts.
4. **Replication to inventory** (erp/23's stated 5% path) — **implemented, 2026-12-21**.
   The same reconcile→queue→sign-off machine, run over stock records instead of PO
   lines. Same entry point, same trust model, same queue shape; the domain is detected
   from the fixtures directory, never from a flag.

   ### Records

   The item master is shared unchanged (`sku · description · base_uom · pack_size ·
   unit_price`) — the items you bought are the items you're counting. No
   `reorder_point`, no `safety_stock`, no `location`: "should we reorder?" is a
   planning judgment this agent refuses to make, and multi-location is a different
   reconciliation. Three independent representations per SKU, mirroring the P2P
   anchor (skill ref sdlc/15):

   | # | Record | Role | P2P analogue |
   |---|---|---|---|
   | 1 | **Stock book** (`opening_balance`, `book_qty`) | the system of record's claim | the PO |
   | 2 | **Movements** (receipts − issues) → derived qty | the transaction evidence | the GR |
   | 3 | **Cycle count** (`counted_qty`) | the independent physical observation | the invoice |

   A forecast is not a representation. Expected consumption or historical averages
   were rejected as candidate third records: a forecast is a model judgment wearing
   arithmetic's clothes, and the moment one representation is statistical, the
   "rules are code" trust model cracks.

   ### Checks

   | Inventory code | Fires when | P2P analogue |
   |---|---|---|
   | `ledger_drift` | `book_qty ≠ opening_balance + Σ receipts − Σ issues` — the book contradicts its own history (unposted or double-counted transactions) | *(new — arithmetic-integrity check)* |
   | `stock_mismatch` | counted ≠ book beyond tolerance, base units; subtype `shortage` (count < book) or `overage` (count > book) | `qty_mismatch` (short_ship / over_ship) |
   | `missing_count` | stock book entry with no cycle count on file | `missing_gr` |
   | `orphan_count` | cycle count for a SKU the stock book does not track | `orphan_gr` |
   | `unit_mismatch` | count sheet's pack claim contradicts the item master | `unit_mismatch` |

   Priority mirrors `CODE_PRIORITY`: `unit_mismatch` first (a wrong pack claim
   invalidates every quantity below it), then `ledger_drift`, `missing_count`,
   `stock_mismatch`. One code per hold; the subtype rides on `stock_mismatch`.

   ### The mismatch rule

   Any deviation beyond tolerance, after normalisation to base units. System says
   100, count says 95 → held. Tolerance defaults to **exact (0)**, configurable per
   run — a tolerance is a declared business rule in config, never a model judgement
   (same discipline as `--qty-tolerance` on the P2P side). Case-denominated counts
   normalise through the same `normalise.py` the PO path uses; `ledger_drift` is
   pure integer arithmetic — the LLM never touches it.

   ### Loader, fixtures, CLI

   `fixtures/inventory/` mirrors `fixtures/demo/` 1:1: `items.json` (the shared
   master), `stock_book.json`, `stock_movements.json`, `cycle_counts.json`.
   Validation is the same fail-closed contract: bad records become `ParseError`s,
   never crashes. A stock book entry or movement against an unknown SKU is
   rejected with a `parse_error` — the evidence layer must be internally
   consistent, and there is no `orphan_movement` code in the taxonomy for it
   to land in. Referential asymmetry is preserved where the P2P analogue has
   one: a count for a known item with no stock book entry is *not* rejected —
   it becomes an `orphan_count` finding, mirroring how an unknown `po_id` on a
   GR is an `orphan_gr` finding rather than a rejection. (A count for a SKU
   the item master doesn't know is a `parse_error`: there is no master record
   to validate its pack claim against.)

   Two gates close the remaining loader gaps (2026-12-21 review). A second
   cycle count for a SKU already counted is a `parse_error`
   ("duplicate count for sku") — v1 reconciles one count, and a discarded
   observation is an unauditable verdict, so `reconcile_inventory`'s
   `counts[0]` is now an enforced invariant rather than a hope. And
   `counted_at` must parse as ISO-8601 (`datetime.fromisoformat`, the same
   rule the sign-off sheet applies to `decided_at`); a date a human cannot
   file is not a count. Both rejections land in `parse_errors` — never
   silent, never dropped.

   No new CLI flag. `uv run erp-p2p-reconcile --fixtures fixtures/inventory/` —
   the loader detects the domain by which fixture files are present
   (`stock_book.json` → inventory; `purchase_orders.json` → P2P), and a mixed or
   ambiguous directory fails loudly. The P2P report output is byte-identical;
   the inventory report uses the same shape with stock-record counts.
   Recommendation mode (`recommend.py`) stays P2P-only in v1 — correction
   proposals are drafted against PO/GR/invoice records; inventory runs queue the
   same exception shape without them. Drafting, queue, sign-off, and LangFuse
   tracing are shared unchanged: `ExceptionEntry`, `annotate_queue`,
   `apply_decisions`, and the decision sheet are domain-agnostic, and the
   inventory entries flow through them as-is.
