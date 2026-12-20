"""Lane B feeder — consumes rag_for_invoices_pg extraction output.

The seam: this repo NEVER imports rag_for_invoices_pg. Lane B's extraction
tool saves each invoice as a JSON payload — the ``Invoice.model_dump()``
shape, written next to the source image (the same records live in Lane B's
SQLite ``invoices`` store). The feeder reads that payload shape from a
directory of ``*.json`` files and maps it into this repo's invoice record
shape; the mapped records then go through the loader's EXISTING fail-closed
validation (``loader.build_invoices``), so an extracted invoice gets
identical treatment to a fixture invoice. One-way, file-based, no coupling.

The honest gap: Lane B extracts what the DOCUMENT says; reconciliation needs
ERP linkage — which PO, which SKU, which UoM. Lane B's schema carries no PO
reference, no SKU, and its ``unit`` field is OCR prose ("pcs", "ea"), not a
UoM contract. This feeder will not invent linkage — guessing it is how bad
postings happen. Instead it REQUIRES declared extension fields, supplied
upstream by a PO-aware extraction step or an ERP join (never by the OCR
lane):

* ``po_id``  (top level)  — the purchase order this invoice bills against
* ``sku``    (per line)   — the item-master identity
* ``uom``    (per line)   — "unit" or "case"

A record missing them is rejected with a ParseError that names the gap —
fail closed, same discipline as the fixture loader. The loader enforces the
rest of the UoM rules (``units_per_case`` required on case lines, absent on
unit lines), so a case line without a pack size is rejected too.

Field mapping (Lane B payload -> loader record):
    invoice_number  -> invoice_id
    bill_from.name  -> supplier
    po_id           -> po_id            (extension, required)
    line.quantity   -> qty              (Lane B emits float; must be whole)
    line.unit_price -> unit_price       (float; the loader converts to Decimal)
    line.sku/uom/units_per_case         (extensions; loader enforces UoM rules)

Lane B's free-text ``unit`` field is deliberately NOT mapped: it is OCR
prose, not the reconciler's UoM contract.
"""

from __future__ import annotations

import json
from pathlib import Path

from .loader import ParseError, build_invoices
from .models import Invoice, Item

LANE_B_SOURCE = "lane-b"
"""File label for ParseErrors raised by the feeder's referential validation."""

ERROR_MARKER = "ERROR"
"""Lane B's lenient gate replaces a field it could not extract with "ERROR".
Such a record is a failed extraction, not a reconcilable document."""

# Mirrors loader.VALID_UOM; the loader re-checks, so this is a shape guard,
# not a second source of truth.
_UOMS = ("unit", "case")


def _find_error_markers(data, path: str = "$") -> list[str]:
    """JSON paths of every "ERROR" marker value inside a parsed payload."""
    found: list[str] = []
    if isinstance(data, dict):
        for key, value in data.items():
            if value == ERROR_MARKER:
                found.append(f"{path}.{key}")
            else:
                found.extend(_find_error_markers(value, f"{path}.{key}"))
    elif isinstance(data, list):
        for index, value in enumerate(data):
            found.extend(_find_error_markers(value, f"{path}[{index}]"))
    return found


def _load_file(file: Path, errors: list[ParseError]) -> dict | None:
    """Parse one Lane B JSON file, or record why it cannot be used."""
    name = f"{LANE_B_SOURCE}/{file.name}"
    try:
        data = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        errors.append(ParseError(name, "(file)", f"unreadable JSON: {exc}"))
        return None
    if not isinstance(data, dict):
        errors.append(ParseError(name, "(file)", "payload must be a JSON object"))
        return None
    return data


def _map_record(data: dict, name: str,
                errors: list[ParseError]) -> dict | None:
    """Validate one Lane B payload's shape + linkage and map it to a loader
    invoice record. Returns None (with a ParseError) when the record cannot be
    used; never invents a value."""

    def reject(record: str, reason: str) -> None:
        errors.append(ParseError(name, record, reason))

    invoice_number = data.get("invoice_number")
    if not isinstance(invoice_number, str) or not invoice_number.strip():
        reject(invoice_number if isinstance(invoice_number, str) else "(unknown)",
               "Lane B schema violation: invoice_number must be a non-empty string")
        return None

    # A lenient-gate failure is a failed extraction, not a document to reconcile.
    markers = _find_error_markers(data)
    if markers:
        reject(invoice_number,
               f"lenient-gate failure: ERROR marker(s) at {', '.join(markers)}")
        return None

    bill_from = data.get("bill_from")
    supplier = bill_from.get("name") if isinstance(bill_from, dict) else None
    if not isinstance(supplier, str) or not supplier.strip():
        reject(invoice_number,
               "Lane B schema violation: bill_from.name must be a non-empty string")
        return None

    po_id = data.get("po_id")
    if not isinstance(po_id, str) or not po_id.strip():
        reject(invoice_number,
               "missing ERP linkage: po_id (Lane B does not extract PO references; "
               "supply them via a PO-aware step or ERP join)")
        return None

    raw_lines = data.get("line_items")
    if not isinstance(raw_lines, list) or not raw_lines:
        reject(invoice_number,
               "Lane B schema violation: line_items must be a non-empty list")
        return None

    lines: list[dict] = []
    for index, raw_line in enumerate(raw_lines):
        label = f"{invoice_number} line {index + 1}"
        if not isinstance(raw_line, dict):
            reject(invoice_number, f"{label}: line must be an object")
            return None

        sku = raw_line.get("sku")
        if not isinstance(sku, str) or not sku.strip():
            reject(invoice_number,
                   f"{label}: missing ERP linkage: sku (Lane B extracts free-text "
                   "descriptions only; map them to item-master SKUs upstream)")
            return None

        uom = raw_line.get("uom")
        if uom not in _UOMS:
            reject(invoice_number,
                   f"{label}: missing ERP linkage: uom must be 'unit' or 'case' "
                   "(Lane B's free-text 'unit' field is OCR prose, not this contract)")
            return None

        quantity = raw_line.get("quantity")
        if isinstance(quantity, bool):
            reject(invoice_number, f"{label}: quantity must be a number")
            return None
        if isinstance(quantity, int):
            qty = quantity
        elif isinstance(quantity, float):
            if not quantity.is_integer():
                reject(invoice_number,
                       f"{label}: quantity {quantity!r} is not a whole number — "
                       "the core counts whole base units")
                return None
            qty = int(quantity)
        else:
            reject(invoice_number,
                   f"{label}: quantity must be a number, got {quantity!r}")
            return None

        line = {"sku": sku, "qty": qty, "uom": uom,
                "unit_price": raw_line.get("unit_price")}
        if "units_per_case" in raw_line:
            line["units_per_case"] = raw_line["units_per_case"]
        lines.append(line)

    return {"invoice_id": invoice_number.strip(), "po_id": po_id.strip(),
            "supplier": supplier.strip(), "lines": lines}


def load_lane_b_records(lane_b_dir: str | Path, items: dict[str, Item],
                        po_skus: dict[str, set[str]],
                        errors: list[ParseError]) -> list[Invoice]:
    """Read a Lane B export directory and map its records into validated
    invoice records.

    ``items`` and ``po_skus`` come from the already-loaded fixture dataset, so
    referential validation (known PO, SKU on that PO, duplicate ids) is the
    SAME pass the fixture loader applies. ParseErrors — shape violations,
    missing linkage, ERROR markers, referential failures — all land in
    ``errors``; nothing is silently dropped and nothing is invented.

    Raises :class:`FileNotFoundError` if the directory itself is missing
    (operator error), mirroring ``load_dataset``.
    """
    directory = Path(lane_b_dir)
    if not directory.is_dir():
        raise FileNotFoundError(f"Lane B directory not found: {directory}")

    mapped: list[dict] = []
    for file in sorted(directory.glob("*.json")):
        data = _load_file(file, errors)
        if data is None:
            continue
        record = _map_record(data, f"{LANE_B_SOURCE}/{file.name}", errors)
        if record is not None:
            mapped.append(record)

    return build_invoices(mapped, items, po_skus, errors, source_name=LANE_B_SOURCE)