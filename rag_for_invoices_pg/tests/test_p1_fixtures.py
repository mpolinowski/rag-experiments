"""P1 gate — role-fixture scoring, demotion, and identity stability.

Six synthetic invoices, each playing a different role — same offline style
as ``test_inbox_outbox`` (real inbox fixtures copied to ``tmp_path``, the
Ollama seam faked at ``generate``, dispatching on the enhanced image's
base64 so each (image, attempt) pair is deterministic):

    invoice1.jpg  clean         8 consistent lines, all six fields present
    invoice2.jpg  missing-field total not extracted (5 of 6 fields)
    invoice3.jpg  role-swapped  bill_from == bill_to (model filled both sides
                                 with the same party)
    invoice4.jpg  sum-mismatch  8 lines sum to 400 but subtotal/total says 350
    invoice5.jpg  two-line      only 2 line items (the line-count penalty)
    invoice6.jpg  twelve-line   12 line items

The gate:

  * good roles land SUCCESS with their exact score;
  * bad roles land MANUAL_REVIEW with the *named* failing signal (hard
    check or missing field) in the stored metrics;
  * re-ingesting the same six files under the same inbox names must not
    grow the store: one row per (invoice_number, due_date) pair, and
    ``duplicate_identities()`` stays empty.
"""

import base64
import json
from pathlib import Path

import rag_for_invoices
from rag_for_invoices.ingestion import invoice_html, invoice_json, loop
from rag_for_invoices.ingestion.preprocessing.config import PreprocessConfig
from rag_for_invoices.ingestion.preprocessing.engine import (
    encode_image,
    load_image,
    process as real_process,
)
from rag_for_invoices.ingestion.preprocessing.quality import (
    HARD_CHECK_LINE_SUM,
    HARD_CHECK_SAME_PARTY,
    SUCCESS_THRESHOLD,
    assess,
)

INBOX = Path(rag_for_invoices.__file__).resolve().parent / "inbox"

ROLES = {
    "invoice1.jpg": "clean",
    "invoice2.jpg": "missing-field",
    "invoice3.jpg": "role-swapped",
    "invoice4.jpg": "sum-mismatch",
    "invoice5.jpg": "two-line",
    "invoice6.jpg": "twelve-line",
}

# The identical party on both sides is the role-swap trap; the model has
# been observed filling bill_from and bill_to with the same entity.
_SWAP_PARTY = {"name": "SwapCo", "address": "7 Same Street", "email": "swap@example.com"}


def _party(name: str, email: str) -> dict:
    return {"name": name, "address": f"{name} HQ", "email": email}


def _lines(n: int, unit_price: float, description: str) -> list[dict]:
    return [
        {"description": description, "quantity": 1.0, "unit": "pcs",
         "unit_price": unit_price, "amount": unit_price}
        for _ in range(n)
    ]


def _payload(
    role: str, invoice_number: str, due_date: str, n_lines: int, unit_price: float, **overrides
) -> dict:
    line_sum = round(n_lines * unit_price, 2)
    payload = {
        "invoice_number": invoice_number,
        "invoice_date": "2026-11-20",
        "due_date": due_date,
        "currency": "USD",
        "bill_from": _party(f"{role} Vendor", f"vendor-{invoice_number.lower()}@example.com"),
        "bill_to": _party(f"{role} Buyer", f"buyer-{invoice_number.lower()}@example.com"),
        "line_items": _lines(n_lines, unit_price, f"{role} line item"),
        "subtotal": line_sum,
        "tax_rate": None,
        "total": line_sum,
    }
    payload.update(overrides)
    return payload


PAYLOADS = {
    "clean": _payload("clean", "P1-001", "2026-12-01", 8, 50.0),
    "missing-field": _payload("missing", "P1-002", "2026-12-02", 8, 50.0, total=None),
    "role-swapped": _payload(
        "swap", "P1-003", "2026-12-03", 8, 50.0, bill_from=_SWAP_PARTY, bill_to=_SWAP_PARTY
    ),
    "sum-mismatch": _payload("sum", "P1-004", "2026-12-04", 8, 50.0, subtotal=350.0, total=350.0),
    "two-line": _payload("two", "P1-005", "2026-12-05", 2, 100.0),
    "twelve-line": _payload("twelve", "P1-006", "2026-12-06", 12, 20.0),
}

# Expected per the gate: score (quality.assess), extraction status (the loop
# demotes a SUCCESS that fails a named hard check *or* is missing a headline
# field), attempts spent (SUCCESS finalizes on attempt 1; demoted roles burn
# the full 4-attempt budget), and the exact named signals the stored metrics
# must carry.
EXPECTED = {
    "clean": {"score": 1.0, "status": "SUCCESS", "attempts": 1, "hard": (), "missing": ()},
    "missing-field": {
        "score": 0.95,
        "status": "MANUAL_REVIEW",
        "attempts": 4,
        "hard": (),
        "missing": ("total",),
    },
    "role-swapped": {
        "score": 1.0,
        "status": "MANUAL_REVIEW",
        "attempts": 4,
        "hard": (HARD_CHECK_SAME_PARTY,),
        "missing": (),
    },
    "sum-mismatch": {
        "score": 1.0,
        "status": "MANUAL_REVIEW",
        "attempts": 4,
        "hard": (HARD_CHECK_LINE_SUM,),
        "missing": (),
    },
    "two-line": {"score": 0.85, "status": "SUCCESS", "attempts": 1, "hard": (), "missing": ()},
    "twelve-line": {"score": 1.0, "status": "SUCCESS", "attempts": 1, "hard": (), "missing": ()},
}


# -- fakes -------------------------------------------------------------------


# The loop's deterministic knob schedule (attempts 2-4; attempt 1 is the P1
# defaults). Cumulative: an unlisted knob keeps the previous attempt's value.
KNOB_SCHEDULE = {
    2: {"clahe_clip": 3.0},
    3: {"clahe_tile": 12, "sharpen_strength": 0.3},
    4: {"clahe_clip": 4.0, "sharpen_strength": 0.5},
}


def _attempt_configs(count: int) -> list[PreprocessConfig]:
    cfgs = [PreprocessConfig.from_dict(None)]
    cfg = cfgs[0]
    for attempt in range(2, count + 1):
        cfg = cfg.with_overrides(KNOB_SCHEDULE[attempt])
        cfgs.append(cfg)
    return cfgs


def _copy_images(inbox: Path, names: list[str]) -> None:
    inbox.mkdir(exist_ok=True)
    for name in names:
        (inbox / name).write_bytes((INBOX / name).read_bytes())


def _b64_dispatch(inbox: Path) -> dict[str, dict]:
    """Map the enhanced image's base64 (what the model sees) to the role's
    payload.

    Roles finalizing on attempt 1 only ever send that one preprocessed
    variant; demoted roles burn the full budget, so all four variants must
    be recognized."""
    mapping: dict[str, dict] = {}
    for name, role in ROLES.items():
        attempts = EXPECTED[role]["attempts"]
        image = inbox / name
        for cfg in _attempt_configs(attempts):
            data = encode_image(real_process(load_image(image), cfg), image)
            mapping[base64.b64encode(data).decode()] = PAYLOADS[role]
    return mapping


def _mock_generate(monkeypatch, b64_to_payload: dict[str, dict]) -> None:
    def fake(prompt: str, b64: str) -> str:
        payload = b64_to_payload.get(b64)
        if payload is None:
            raise AssertionError(
                f"fake OCR saw an unexpected enhanced image (b64 prefix {b64[:24]}…)"
            )
        # Both extraction passes (JSON and HTML) return the same payload —
        # the role is determined by the image, not by the prompt.
        return json.dumps(payload, ensure_ascii=False)

    monkeypatch.setattr(invoice_html, "generate", fake)
    monkeypatch.setattr(invoice_json, "generate", fake)


# -- the gate ------------------------------------------------------------------


class TestP1Fixtures:
    def test_assess_scores_and_names_each_role(self):
        for role, payload in PAYLOADS.items():
            expected = EXPECTED[role]
            report = assess(payload, [])

            assert report.payload_ok is True
            assert report.score == expected["score"]
            assert report.hard_failures == expected["hard"]
            assert report.missing_fields == expected["missing"]

            # The demotion gate must agree with the role's expected status:
            # demote on a named hard failure or a missing headline field,
            # and only then.
            demoted = bool(report.hard_failures) or bool(report.missing_fields)
            assert demoted == (expected["status"] == "MANUAL_REVIEW")
            if expected["status"] == "SUCCESS":
                assert report.score >= SUCCESS_THRESHOLD

    def test_ingest_marks_roles_and_survives_double_ingest(
        self, store, storage, tmp_path, monkeypatch
    ):
        inbox = tmp_path / "inbox"
        outbox = tmp_path / "outbox"
        names = sorted(ROLES)
        _copy_images(inbox, names)
        _mock_generate(monkeypatch, _b64_dispatch(inbox))

        db = storage.sqlite()._conn

        # --- run 1: every role ends where the gate says it belongs ---------
        report = loop.process_inbox(inbox, outbox, store)
        assert report["processed"] == 6
        assert report["errors"] == []
        results = report["results"]
        assert [Path(r["image"]).name for r in results] == names
        by_name = {Path(r["image"]).name: r for r in results}

        for name, role in ROLES.items():
            row = by_name[name]
            expected = EXPECTED[role]
            assert row["extraction_status"] == expected["status"]
            assert row["ocr_retries"] == expected["attempts"]
            assert abs(row["best_score"] - expected["score"]) < 1e-9
            # Identical payload on every attempt → attempt 1 is the best.
            assert row["best"]["attempt"] == 1
            assert row["best"]["outcome"] == expected["status"]
            assert row["disposition"] == "outbox"
            assert row["identity_action"] == "created"
            assert row["original_path"] is not None
            assert row["processed_path"] is not None
            assert row["markdown_path"] is not None
            assert 1 <= row["chunks"] <= 30

            # The stored metrics must name the exact failing signal.
            metrics = store.cycle_history(inbox / name)["attempts"][0]["metrics"]
            assert metrics["hard_failures"] == list(expected["hard"])
            assert metrics["missing_fields"] == list(expected["missing"])

        # Ground-truth rows: one per invoice, stored as the role says.
        rows = db.execute(
            "SELECT invoice_number, due_date, extraction_status, best_score, clean_text "
            "FROM invoices"
        ).fetchall()
        stored_by_number = {r["invoice_number"]: r for r in rows}
        assert len(stored_by_number) == 6
        for role, payload in PAYLOADS.items():
            stored = stored_by_number[payload["invoice_number"]]
            expected = EXPECTED[role]
            assert stored["due_date"] == payload["due_date"]
            assert stored["extraction_status"] == expected["status"]
            assert abs(stored["best_score"] - expected["score"]) < 1e-9
            assert stored["clean_text"]

        # Six distinct (invoice_number, due_date) pairs — no collisions.
        pairs = {r["invoice_number"] + " " + r["due_date"] for r in rows}
        assert len(pairs) == 6
        assert storage.sqlite().duplicate_identities() == []

        # --- run 2: same six files, same inbox names ------------------------
        # The identity upsert must swallow the whole batch: the first run's
        # rows, outputs, and files win; nothing new lands in the store.
        _copy_images(inbox, names)
        report2 = loop.process_inbox(inbox, outbox, store)
        assert report2["processed"] == 6
        assert report2["errors"] == []

        for row in report2["results"]:
            expected = EXPECTED[ROLES[Path(row["image"]).name]]
            assert row["disposition"] == "kept-previous"
            assert row["extraction_status"] == expected["status"]
            assert row["row_id"] is not None
            assert row["processed_path"] is None
            assert row["markdown_path"] is None
            assert row["chunks"] == 0

        # Still exactly six rows, still one per identity — the invariant
        # the gate exists for.
        rows = db.execute("SELECT invoice_number, due_date FROM invoices").fetchall()
        assert len(rows) == 6
        assert len({(r["invoice_number"], r["due_date"]) for r in rows}) == 6
        assert storage.sqlite().duplicate_identities() == []
