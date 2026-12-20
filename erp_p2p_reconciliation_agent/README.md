# erp_p2p_reconciliation_agent

Read-only three-way match for procure-to-pay: **purchase order × goods receipt ×
invoice**, reconciled by deterministic code, with mismatches held in an exception
queue that carries all three source records as evidence. The agent drafts; a human
signs off. Nothing posts — there is no write path in v1.

Lane C of the Industrial AI infrastructure map: the ERP is the system of record,
agents reconcile, humans approve exceptions. See [`MISSION.md`](./MISSION.md) for the
full contract, taxonomy, and phase plan.

## Why it exists

Extraction proves a field was *read*; reconciliation proves it *means* correctly. An
invoice can look perfectly readable and still need a buyer's decision — 2 cases billed
where 24 units were ordered. This agent checks what the fields **mean**, normalising
each document to base units against the item master before comparing anything.

## Quickstart

```bash
uv sync
uv run erp-p2p-reconcile            # text report over fixtures/demo
uv run erp-p2p-reconcile --json     # machine-readable report
uv run erp-p2p-reconcile --review   # exception queue: three records side by side per hold
uv run erp-p2p-reconcile --queue-file queue.json   # persist the queue for review
uv run pytest                       # offline suite (no network, no credentials)
```

The core is **stdlib-only** (dataclasses + `Decimal` + pure functions), so the whole
reconciliation runs offline with zero runtime dependencies. The LLM drafting layer and
LangGraph wiring arrive in later phases without changing these data shapes.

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

The LLM drafting layer (P3) and the human sign-off stub (P4) plug into this queue; it
already records the decisions they will trigger.

## Layout

```
src/erp_p2p_reconciliation_agent/
  models.py     data model (frozen dataclasses, Decimal money)
  normalise.py  unit normalisation against the item master
  loader.py     fixture loading + schema validation (fail closed)
  reconcile.py  the deterministic three-way match
  evidence.py   source-record attachment for every verdict
  queue.py      exception queue + persisted decisions + review view
  config.py     tolerances (declared business rules)
  cli.py        erp-p2p-reconcile entry point
fixtures/demo/  synthetic dataset — every taxonomy path fires
tests/          offline suite incl. an independent arithmetic re-check
```
