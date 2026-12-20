"""Fixture loading + schema validation — fail closed, never silent.

A record that fails validation is rejected into ``Dataset.parse_errors`` and
excluded from the run; it is never silently dropped and never crashes the
pipeline. Referential integrity is enforced at load time so the reconciler
never has to guess:

* item ``base_uom`` must be ``"unit"`` (v1 scope).
* a PO/GR/invoice line whose ``sku`` is not in the item master rejects the whole
  document — a commercial record with a line we cannot validate is not trusted.
* a goods receipt may reference an UNKNOWN ``po_id`` (that is an ``orphan_gr``
  finding, handled by the reconciler, not a parse error).
* an invoice must reference a KNOWN ``po_id`` and a SKU that appears on that PO
  (``orphan_invoice`` is not in the v1 taxonomy, so an unmatched invoice line is
  a load-time rejection rather than a silent drop).
* a GR line must be ``uom == "unit"``; a case-denominated invoice line must carry
  ``units_per_case``; a unit line must NOT carry one.
* a PO must not repeat a ``sku`` across its lines (v1 matches per
  ``(po_id, sku)`` — duplicate lines would be matched against the full
  received/billed sums and their queue ids would collide).
* prices must be finite numbers: ``json`` accepts ``NaN``/``Infinity`` literals
  and ``1e999`` overflows to infinity — none of them is a price, and none of
  them is allowed near the Decimal pipeline.
"""

from __future__ import annotations

import json
from decimal import Decimal, InvalidOperation
from pathlib import Path

from .models import (
    GRLine,
    GoodsReceipt,
    Invoice,
    InvoiceLine,
    Item,
    ParseError,
    POLine,
    PurchaseOrder,
    Dataset,
)

ITEMS_FILE = "items.json"
PO_FILE = "purchase_orders.json"
GR_FILE = "goods_receipts.json"
INVOICE_FILE = "invoices.json"

VALID_UOM = {"unit", "case"}


def load_dataset(fixtures_dir: str | Path, *, skip_invoices: bool = False) -> Dataset:
    """Load the four fixture files into a validated :class:`Dataset`.

    Raises :class:`FileNotFoundError` only if the fixtures directory itself is
    missing (operator error). A missing or malformed individual file becomes a
    file-level :class:`ParseError` and the run continues with what loaded.

    ``skip_invoices`` is for the Lane B feeder (feeder.py, MISSION.md extension
    #1): extracted records replace the fixture invoice source, so
    ``invoices.json`` is not read and its absence is not an error.
    """
    path = Path(fixtures_dir)
    if not path.is_dir():
        raise FileNotFoundError(f"fixtures directory not found: {path}")

    errors: list[ParseError] = []

    items_raw = _load_list(path, ITEMS_FILE, errors)
    items = _build_items(items_raw, errors)

    pos_raw = _load_list(path, PO_FILE, errors)
    purchases = _build_pos(pos_raw, items, errors)

    grs_raw = _load_list(path, GR_FILE, errors)
    receipts = _build_grs(grs_raw, items, errors)

    po_skus = {po.po_id: {line.sku for line in po.lines} for po in purchases}
    if skip_invoices:
        # The Lane B feeder owns the invoice source for this run; the fixture
        # file is not read and its absence is not an error.
        invoices: list[Invoice] = []
    else:
        invs_raw = _load_list(path, INVOICE_FILE, errors)
        invoices = build_invoices(invs_raw, items, po_skus, errors, INVOICE_FILE)

    return Dataset(
        items=items,
        purchase_orders=purchases,
        goods_receipts=receipts,
        invoices=invoices,
        parse_errors=errors,
    )


# --- file + record helpers -------------------------------------------------


def _load_list(path: Path, filename: str, errors: list[ParseError]) -> list:
    file_path = path / filename
    if not file_path.is_file():
        errors.append(ParseError(filename, "(file)", "file not found"))
        return []
    try:
        data = json.loads(file_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        errors.append(ParseError(filename, "(file)", f"unreadable JSON: {exc}"))
        return []
    if not isinstance(data, list):
        errors.append(ParseError(filename, "(file)", "top-level JSON must be a list"))
        return []
    return data


def _record_label(rec, id_keys: tuple[str, ...], index: int) -> str:
    if isinstance(rec, dict):
        for key in id_keys:
            value = rec.get(key)
            if isinstance(value, str) and value.strip():
                return value
    return f"#{index}"


def _parse_price(value, filename: str, label: str, errors: list[ParseError]) -> Decimal | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        errors.append(ParseError(filename, label, "unit_price must be a number"))
        return None
    try:
        price = Decimal(str(value))
    except InvalidOperation:
        errors.append(ParseError(filename, label, "unit_price is not a valid decimal"))
        return None
    if not price.is_finite():
        # NaN comparisons raise InvalidOperation downstream, and an infinite
        # price would sail through every check here. Fail it loudly, at the gate.
        errors.append(ParseError(filename, label,
                                 "unit_price must be a finite number "
                                 "(NaN/Infinity rejected)"))
        return None
    if price < 0:
        errors.append(ParseError(filename, label, "unit_price must be >= 0"))
        return None
    return price


def _positive_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


# --- item master -----------------------------------------------------------


def _build_items(raw: list, errors: list[ParseError]) -> dict[str, Item]:
    items: dict[str, Item] = {}
    for index, rec in enumerate(raw):
        label = _record_label(rec, ("sku",), index)
        item = _validate_item(rec, ITEMS_FILE, label, errors)
        if item is None:
            continue
        if item.sku in items:
            errors.append(ParseError(ITEMS_FILE, item.sku, "duplicate sku"))
            continue
        items[item.sku] = item
    return items


def _validate_item(rec, filename: str, label: str, errors: list[ParseError]) -> Item | None:
    if not isinstance(rec, dict):
        errors.append(ParseError(filename, label, "record must be an object"))
        return None
    sku = rec.get("sku")
    if not isinstance(sku, str) or not sku.strip():
        errors.append(ParseError(filename, label, "sku must be a non-empty string"))
        return None
    description = rec.get("description")
    if not isinstance(description, str):
        errors.append(ParseError(filename, sku, "description must be a string"))
        return None
    base_uom = rec.get("base_uom")
    if base_uom != "unit":
        errors.append(ParseError(filename, sku, f"base_uom must be 'unit' (v1), got {base_uom!r}"))
        return None
    pack_size = rec.get("pack_size")
    if not _positive_int(pack_size):
        errors.append(ParseError(filename, sku, "pack_size must be an integer >= 1"))
        return None
    unit_price = _parse_price(rec.get("unit_price"), filename, sku, errors)
    if unit_price is None:
        return None
    return Item(sku=sku, description=description, base_uom=base_uom,
                pack_size=pack_size, unit_price=unit_price)


# --- purchase orders -------------------------------------------------------


def _build_pos(raw: list, items: dict[str, Item], errors: list[ParseError]) -> list[PurchaseOrder]:
    purchases: list[PurchaseOrder] = []
    seen: set[str] = set()
    for index, rec in enumerate(raw):
        label = _record_label(rec, ("po_id",), index)
        po = _validate_po(rec, items, seen, errors, label)
        if po is None:
            continue
        purchases.append(po)
    return purchases


def _validate_po(rec, items: dict[str, Item], seen: set[str],
                 errors: list[ParseError], label: str) -> PurchaseOrder | None:
    if not isinstance(rec, dict):
        errors.append(ParseError(PO_FILE, label, "record must be an object"))
        return None
    po_id = rec.get("po_id")
    if not isinstance(po_id, str) or not po_id.strip():
        errors.append(ParseError(PO_FILE, label, "po_id must be a non-empty string"))
        return None
    if po_id in seen:
        errors.append(ParseError(PO_FILE, po_id, "duplicate po_id"))
        return None
    supplier = rec.get("supplier")
    if not isinstance(supplier, str) or not supplier.strip():
        errors.append(ParseError(PO_FILE, po_id, "supplier must be a non-empty string"))
        return None
    lines_raw = rec.get("lines")
    if not isinstance(lines_raw, list) or not lines_raw:
        errors.append(ParseError(PO_FILE, po_id, "lines must be a non-empty list"))
        return None
    lines: list[POLine] = []
    seen_skus: set[str] = set()
    for index, lrec in enumerate(lines_raw):
        line = _validate_po_line(lrec, po_id, index, items, errors)
        if line is None:
            return None  # reject the whole PO — one untrusted line dooms the document
        if line.sku in seen_skus:
            # v1 matches per (po_id, sku): duplicate lines would both be matched
            # against the full received/billed sums, and the queue entry ids
            # (PO/SKU) would collide — the second entry could never be signed off.
            # Reject the document instead of mis-verdicting it silently.
            errors.append(ParseError(
                PO_FILE, po_id,
                f"duplicate sku {line.sku!r} on PO — v1 matches per (po_id, sku); "
                f"merge the lines or split the PO"))
            return None
        seen_skus.add(line.sku)
        lines.append(line)
    seen.add(po_id)
    return PurchaseOrder(po_id=po_id, supplier=supplier, lines=tuple(lines))


def _validate_po_line(lrec, po_id: str, index: int, items: dict[str, Item],
                      errors: list[ParseError]) -> POLine | None:
    label = f"{po_id} line {index + 1}"
    if not isinstance(lrec, dict):
        errors.append(ParseError(PO_FILE, label, "line must be an object"))
        return None
    sku = lrec.get("sku")
    if not isinstance(sku, str) or not sku.strip():
        errors.append(ParseError(PO_FILE, label, "sku must be a non-empty string"))
        return None
    if sku not in items:
        errors.append(ParseError(PO_FILE, label, f"sku {sku!r} not in item master"))
        return None
    qty = lrec.get("qty")
    if not _positive_int(qty):
        errors.append(ParseError(PO_FILE, label, "qty must be a positive integer"))
        return None
    uom = lrec.get("uom")
    if uom not in VALID_UOM:
        errors.append(ParseError(PO_FILE, label, f"uom must be 'unit' or 'case', got {uom!r}"))
        return None
    price = _parse_price(lrec.get("unit_price"), PO_FILE, label, errors)
    if price is None:
        return None
    return POLine(sku=sku, qty=qty, uom=uom, unit_price=price)


# --- goods receipts --------------------------------------------------------


def _build_grs(raw: list, items: dict[str, Item], errors: list[ParseError]) -> list[GoodsReceipt]:
    receipts: list[GoodsReceipt] = []
    seen: set[str] = set()
    for index, rec in enumerate(raw):
        label = _record_label(rec, ("gr_id",), index)
        gr = _validate_gr(rec, items, seen, errors, label)
        if gr is None:
            continue
        receipts.append(gr)
    return receipts


def _validate_gr(rec, items: dict[str, Item], seen: set[str],
                 errors: list[ParseError], label: str) -> GoodsReceipt | None:
    if not isinstance(rec, dict):
        errors.append(ParseError(GR_FILE, label, "record must be an object"))
        return None
    gr_id = rec.get("gr_id")
    if not isinstance(gr_id, str) or not gr_id.strip():
        errors.append(ParseError(GR_FILE, label, "gr_id must be a non-empty string"))
        return None
    if gr_id in seen:
        errors.append(ParseError(GR_FILE, gr_id, "duplicate gr_id"))
        return None
    # po_id is deliberately NOT checked for existence here: a receipt against an
    # unknown PO is an orphan_gr finding, not a malformed record.
    po_id = rec.get("po_id")
    if not isinstance(po_id, str) or not po_id.strip():
        errors.append(ParseError(GR_FILE, gr_id, "po_id must be a non-empty string"))
        return None
    lines_raw = rec.get("lines")
    if not isinstance(lines_raw, list) or not lines_raw:
        errors.append(ParseError(GR_FILE, gr_id, "lines must be a non-empty list"))
        return None
    lines: list[GRLine] = []
    for index, lrec in enumerate(lines_raw):
        line = _validate_gr_line(lrec, gr_id, index, items, errors)
        if line is None:
            return None
        lines.append(line)
    seen.add(gr_id)
    return GoodsReceipt(gr_id=gr_id, po_id=po_id, lines=tuple(lines))


def _validate_gr_line(lrec, gr_id: str, index: int, items: dict[str, Item],
                      errors: list[ParseError]) -> GRLine | None:
    label = f"{gr_id} line {index + 1}"
    if not isinstance(lrec, dict):
        errors.append(ParseError(GR_FILE, label, "line must be an object"))
        return None
    sku = lrec.get("sku")
    if not isinstance(sku, str) or not sku.strip():
        errors.append(ParseError(GR_FILE, label, "sku must be a non-empty string"))
        return None
    if sku not in items:
        errors.append(ParseError(GR_FILE, label, f"sku {sku!r} not in item master"))
        return None
    qty = lrec.get("qty")
    if not _positive_int(qty):
        errors.append(ParseError(GR_FILE, label, "qty must be a positive integer"))
        return None
    uom = lrec.get("uom")
    if uom != "unit":
        errors.append(ParseError(GR_FILE, label, f"GR lines must be uom 'unit', got {uom!r}"))
        return None
    return GRLine(sku=sku, qty=qty, uom=uom)


# --- invoices --------------------------------------------------------------


def build_invoices(raw: list, items: dict[str, Item], po_skus: dict[str, set[str]],
                   errors: list[ParseError], source_name: str) -> list[Invoice]:
    """Validate invoice records against the item master AND the referenced PO.

    Public because the Lane B feeder (feeder.py) feeds extracted records through
    the SAME fail-closed validation as fixture invoices — one rule, one receipt
    format. ``source_name`` labels the ParseError file column, so records that
    arrive via the feeder name their lane instead of ``invoices.json``.
    """
    invoices: list[Invoice] = []
    seen: set[str] = set()
    for index, rec in enumerate(raw):
        label = _record_label(rec, ("invoice_id",), index)
        inv = _validate_invoice(rec, items, po_skus, seen, errors, label,
                                source_name)
        if inv is None:
            continue
        invoices.append(inv)
    return invoices


def _validate_invoice(rec, items: dict[str, Item], po_skus: dict[str, set[str]],
                      seen: set[str], errors: list[ParseError], label: str,
                      source_name: str) -> Invoice | None:
    if not isinstance(rec, dict):
        errors.append(ParseError(source_name, label, "record must be an object"))
        return None
    invoice_id = rec.get("invoice_id")
    if not isinstance(invoice_id, str) or not invoice_id.strip():
        errors.append(ParseError(source_name, label, "invoice_id must be a non-empty string"))
        return None
    if invoice_id in seen:
        errors.append(ParseError(source_name, invoice_id, "duplicate invoice_id"))
        return None
    po_id = rec.get("po_id")
    if not isinstance(po_id, str) or not po_id.strip():
        errors.append(ParseError(source_name, invoice_id, "po_id must be a non-empty string"))
        return None
    if po_id not in po_skus:
        errors.append(ParseError(source_name, invoice_id,
                                 f"po_id {po_id!r} does not reference a known PO"))
        return None
    supplier = rec.get("supplier")
    if not isinstance(supplier, str) or not supplier.strip():
        errors.append(ParseError(source_name, invoice_id, "supplier must be a non-empty string"))
        return None
    lines_raw = rec.get("lines")
    if not isinstance(lines_raw, list) or not lines_raw:
        errors.append(ParseError(source_name, invoice_id, "lines must be a non-empty list"))
        return None
    lines: list[InvoiceLine] = []
    for index, lrec in enumerate(lines_raw):
        line = _validate_invoice_line(lrec, invoice_id, index, items, po_skus[po_id],
                                      errors, source_name)
        if line is None:
            return None
        lines.append(line)
    seen.add(invoice_id)
    return Invoice(invoice_id=invoice_id, po_id=po_id, supplier=supplier, lines=tuple(lines))


def _validate_invoice_line(lrec, invoice_id: str, index: int, items: dict[str, Item],
                           po_skus_on_po: set[str], errors: list[ParseError],
                           source_name: str) -> InvoiceLine | None:
    label = f"{invoice_id} line {index + 1}"
    if not isinstance(lrec, dict):
        errors.append(ParseError(source_name, label, "line must be an object"))
        return None
    sku = lrec.get("sku")
    if not isinstance(sku, str) or not sku.strip():
        errors.append(ParseError(source_name, label, "sku must be a non-empty string"))
        return None
    if sku not in items:
        errors.append(ParseError(source_name, label, f"sku {sku!r} not in item master"))
        return None
    if sku not in po_skus_on_po:
        errors.append(ParseError(source_name, label, f"sku {sku!r} not on referenced PO"))
        return None
    qty = lrec.get("qty")
    if not _positive_int(qty):
        errors.append(ParseError(source_name, label, "qty must be a positive integer"))
        return None
    uom = lrec.get("uom")
    if uom not in VALID_UOM:
        errors.append(ParseError(source_name, label, f"uom must be 'unit' or 'case', got {uom!r}"))
        return None
    units_per_case = lrec.get("units_per_case")
    if uom == "case":
        if not _positive_int(units_per_case):
            errors.append(ParseError(source_name, label,
                                     "case line requires units_per_case integer >= 1"))
            return None
    elif units_per_case is not None:
        errors.append(ParseError(source_name, label,
                                 "unit line must not carry units_per_case"))
        return None
    price = _parse_price(lrec.get("unit_price"), source_name, label, errors)
    if price is None:
        return None
    return InvoiceLine(sku=sku, qty=qty, uom=uom, units_per_case=units_per_case, unit_price=price)
