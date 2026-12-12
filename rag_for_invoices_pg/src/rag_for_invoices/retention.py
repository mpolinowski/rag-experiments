"""Retention and erasure (spec P4.2).

Two jobs, one module:

* **``erase``** — remove one invoice from everywhere it exists: the
  ground-truth row (SQLite), its chunks (Chroma), and every file we produced
  for it (outbox day-dir artifacts, quarantine copy, archived copies, and the
  in-place ``<stem>.json/.md/.html`` siblings when the source is still where
  we wrote it). The erasure is *logged*: the event spine gets one
  ``erase`` line naming what was deleted, because compliance is proof — the
  audit trail must record what was erased, not just what happened.

* **``prune``** — enforce the retention horizon (``RETENTION_DAYS``):
  attempt rows strictly older than the cutoff are pruned, and outbox day-dirs
  older than the cutoff move to ``outbox/archive/<day>/``. Pruning is
  recorded as one ``prune`` line with the counts.

The helpers here are pure and filesystem-local — no model, no network — so
the whole module is testable offline. Only true failures propagate (store
errors); a file that is already gone is not a failure, erasure deletes what
is still there and reports exactly what it removed.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from .observability import record_event

__all__ = [
    "ErasureResult",
    "archive_old_outbox",
    "erase_target",
    "in_place_artifacts",
    "is_image_hash",
    "log_erasure",
    "log_prune",
    "matched_outbox_files",
    "outbox_artifacts",
    "retention_cutoff",
    "sha256_of",
]

_HEX = set("0123456789abcdef")


def is_image_hash(token: str) -> bool:
    """True when ``token`` is a 64-char hex digest (case-insensitive).

    This is the target discriminator for ``erase``: a 64-hex token is an
    image hash, anything else is an invoice number. Invoice numbers in this
    system are short ``INV-…`` identifiers, so there is no real collision —
    but the rule is stated explicitly rather than assumed."""
    token = token.strip().lower()
    return len(token) == 64 and all(c in _HEX for c in token)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def matched_outbox_files(outbox_dir: Path, image_hash: str) -> list[Path]:
    """Every file under ``outbox_dir`` whose sha256 equals ``image_hash``.

    Covers day-dirs, ``quarantine/``, and anything under ``archive/`` — a
    hash match is a hash match, wherever the copy landed. Sorted by path so
    results are deterministic."""
    outbox_dir = Path(outbox_dir)
    matches: list[Path] = []
    if not outbox_dir.is_dir():
        return matches
    for path in sorted(outbox_dir.rglob("*")):
        if path.is_file() and sha256_of(path) == image_hash:
            matches.append(path)
    return matches


def _day_dirs(outbox_dir: Path) -> list[Path]:
    """Outbox day-dirs, including the archived ones.

    The outbox layout is fixed: top-level ``<YYYY-MM-DD>/`` day-dirs,
    ``quarantine/`` (the review queue — never touched), and ``archive/``
    whose children are the archived day-dirs. Enumerated explicitly (no
    glob) so a stem containing glob metacharacters can never mis-match."""
    outbox_dir = Path(outbox_dir)
    dirs: list[Path] = []
    if not outbox_dir.is_dir():
        return dirs
    for child in sorted(outbox_dir.iterdir()):
        if not child.is_dir() or child.name == "quarantine":
            continue
        dirs.append(child)
        if child.name == "archive":
            for sub in sorted(child.iterdir()):
                if sub.is_dir():
                    dirs.append(sub)
    return dirs


def outbox_artifacts(stem: str, ext: str, outbox_dir: Path) -> list[Path]:
    """All outbox files produced for source image ``<stem><ext>``.

    Day-dir artifacts (``<stem>_original<ext>``, ``<stem>_processed<ext>``,
    ``<stem>_<timestamp>_invoice.md``) wherever they live — live day-dirs,
    archived day-dirs — plus the quarantine copy ``<stem><ext>`` and the
    resolved-archive copy ``resolved/<stem><ext>`` (same invoice bytes, so
    erasure must cover it). Only files that actually exist are returned;
    what is already gone was already deleted, and erasure must not pretend
    it removed something."""
    quarantine = Path(outbox_dir) / "quarantine"
    candidates: list[Path] = [
        quarantine / f"{stem}{ext}",
        quarantine / "resolved" / f"{stem}{ext}",
    ]
    prefix, suffix = f"{stem}_", "_invoice.md"
    for day_dir in _day_dirs(Path(outbox_dir)):
        candidates.append(day_dir / f"{stem}_original{ext}")
        candidates.append(day_dir / f"{stem}_processed{ext}")
        try:
            entries = sorted(day_dir.iterdir())
        except OSError:
            continue
        for entry in entries:
            if (
                entry.is_file()
                and entry.name.startswith(prefix)
                and entry.name.endswith(suffix)
            ):
                candidates.append(entry)
    return sorted({p for p in candidates if p.is_file()})


def in_place_artifacts(source: Path) -> list[Path]:
    """The siblings the in-place finalize (``reprocess`` path) writes beside
    the source image: ``<stem>.json`` (always) and ``<stem>.md`` /
    ``<stem>.html`` (when the HTML pass ran).

    No existence check here: the source may already be gone (moved to the
    outbox, or deleted), and a sibling left behind is exactly what erasure
    should clean up. The caller filters to what exists."""
    source = Path(source)
    if not source.stem:
        return []
    return [
        source.with_name(source.stem + ".json"),
        source.with_name(source.stem + ".md"),
        source.with_name(source.stem + ".html"),
    ]


def _stem_from_match(filename: str) -> tuple[str, str]:
    """Recover ``(stem, ext)`` of the source image from a produced filename.

    ``acme_original.jpg`` / ``acme_processed.jpg`` / ``acme.jpg`` all yield
    ``(acme, .jpg)``; the ``_original``/``_processed`` marker is stripped."""
    stem, ext = Path(filename).stem, Path(filename).suffix
    for marker in ("_original", "_processed"):
        if stem.endswith(marker):
            stem = stem[: -len(marker)]
    return stem, ext


def _remove(paths: list[Path]) -> list[Path]:
    removed: list[Path] = []
    for path in paths:
        try:
            path.unlink()
        except FileNotFoundError:
            # Gone in the meantime — "already erased" is not a failure.
            continue
        removed.append(path)
    return removed


@dataclass
class ErasureResult:
    """What ``erase_target`` actually did — the exact evidence the audit
    line (and the CLI report) is built from."""

    target: str
    target_kind: str                      # "invoice_number" | "image_hash"
    row_id: int | None = None
    invoice_number: str | None = None
    row_deleted: bool = False
    chunks_deleted: int = 0
    files_removed: list[Path] = field(default_factory=list)

    @property
    def found(self) -> bool:
        """Something was resolved to delete — a row and/or produced files.
        False = nothing matched, and the CLI must exit 1 on that: erasing a
        typo'd identifier and reporting success is the dangerous outcome."""
        return self.row_id is not None or bool(self.files_removed)


def erase_target(
    token: str,
    sqlite_store: Any,
    chroma_store: Any,
    outbox_dir: Path | str,
) -> ErasureResult:
    """Erase one invoice by invoice number or image sha256.

    ``sqlite_store`` / ``chroma_store`` must expose
    ``find_by_invoice_number`` / ``find_by_path`` / ``delete_invoice`` and
    ``delete_chunks_for_row`` respectively (``InvoiceStore`` /
    ``ChromaStore``). Ownership split: this module decides *what* to delete;
    the stores perform the row/chunk deletions so each store keeps owning
    its own consistency. Store errors propagate — an erasure that cannot
    verify what it deleted must fail, not report a clean bill of health."""
    token = token.strip()
    if is_image_hash(token):
        return _erase_by_hash(token.lower(), sqlite_store, chroma_store, Path(outbox_dir))
    return _erase_by_number(token, sqlite_store, chroma_store, Path(outbox_dir))


def _erase_by_number(invoice_number, db, chroma, outbox_dir) -> ErasureResult:
    row = db.find_by_invoice_number(invoice_number)
    if row is None:
        return ErasureResult(invoice_number, "invoice_number")
    row_id = int(row["id"])
    source = Path(row["image_path"]) if row.get("image_path") else None
    all_artifacts: set[Path] = set(in_place_artifacts(source)) if source is not None else set()
    if source is not None and source.stem:
        all_artifacts |= set(outbox_artifacts(source.stem, source.suffix, outbox_dir))
    removed = _remove(sorted(p for p in all_artifacts if p.is_file()))
    row_deleted = db.delete_invoice(row_id)
    chunks = chroma.delete_chunks_for_row(row_id) if row_deleted else 0
    return ErasureResult(
        invoice_number, "invoice_number", row_id, invoice_number,
        row_deleted, chunks, removed,
    )


def _erase_by_hash(digest, db, chroma, outbox_dir) -> ErasureResult:
    matched = matched_outbox_files(outbox_dir, digest)
    if not matched:
        return ErasureResult(digest, "image_hash")
    stem, ext = _stem_from_match(matched[0].name)
    # Sweep every artifact of that source image, not just the hash match:
    # the processed copy and the markdown belong to the same invoice and
    # must go with it. Union with the raw matches so a copy that sits where
    # the artifact rules do not predict is still erased, not orphaned.
    sweep = set(outbox_artifacts(stem, ext, outbox_dir)) | set(matched)
    removed = _remove(sorted(sweep))
    rows: dict[int, dict] = {}
    for path in matched:
        row = db.find_by_path(str(path))
        if row is not None:
            rows[int(row["id"])] = row
    row_id = next(iter(rows), None)
    invoice_number = rows[row_id].get("invoice_number") if row_id is not None else None
    row_deleted = False
    chunks = 0
    for rid in rows:
        if db.delete_invoice(rid):
            row_deleted = True
            chunks += chroma.delete_chunks_for_row(rid)
    return ErasureResult(
        digest, "image_hash", row_id, invoice_number, row_deleted, chunks, removed
    )


def log_erasure(result: ErasureResult) -> Path | None:
    """Record the erasure itself in the event spine.

    Compliance is proof: the audit trail must state what was erased — target,
    row id, chunk count, exact file list — so a later "where did this
    invoice go?" is answerable from the log alone. Never raises."""
    return record_event(
        "erase",
        target=result.target,
        target_kind=result.target_kind,
        row_id=result.row_id,
        invoice_number=result.invoice_number,
        row_deleted=result.row_deleted,
        chunks_deleted=result.chunks_deleted,
        files_removed=[str(p) for p in result.files_removed],
        found=result.found,
    )


def retention_cutoff(retention_days: int, today: date | None = None) -> date:
    """Cutoff date = today minus the horizon.

    Items strictly *older* than the cutoff are archived/pruned; the cutoff
    day itself is kept. ``retention_days=0`` means "disabled" and must not
    produce a cutoff of today that would archive *everything* — the caller
    is expected to check for 0 first (``main._prune`` does)."""
    if retention_days < 0:
        raise ValueError(f"retention_days must be >= 0, got {retention_days}")
    return (today or date.today()) - timedelta(days=retention_days)


def _parse_day(name: str) -> date | None:
    try:
        return date.fromisoformat(name)
    except ValueError:
        return None


def archive_old_outbox(outbox_dir: Path | str, cutoff: date) -> list[Path]:
    """Move outbox day-dirs strictly older than ``cutoff`` into
    ``archive/<day>/``; returns the relocated files (their new paths).

    Deliberate skips: ``quarantine/`` is the review queue — files there are
    unresolved, and retention must not empty a queue an operator has not
    acted on. Non-ISO top-level entries are skipped, not guessed at. An
    already-existing archive dir is merged into, so re-running the job is
    idempotent."""
    outbox_dir = Path(outbox_dir)
    moved: list[Path] = []
    if not outbox_dir.is_dir():
        return moved
    archive_root = outbox_dir / "archive"
    for child in sorted(outbox_dir.iterdir()):
        if not child.is_dir() or child.name in ("quarantine", "archive"):
            continue
        day = _parse_day(child.name)
        if day is None or day >= cutoff:
            continue
        target = archive_root / child.name
        target.mkdir(parents=True, exist_ok=True)
        try:
            entries = sorted(child.iterdir())
        except OSError:
            continue
        for entry in entries:
            destination = target / entry.name
            entry.rename(destination)
            moved.append(destination)
        # The day-dir is empty now (it only held that invoice's artifacts);
        # best-effort — a lingering non-empty dir must not break the job.
        try:
            child.rmdir()
        except OSError:
            pass
    return moved


def log_prune(
    cutoff: date,
    retention_days: int,
    attempts_pruned: int,
    archived_files: int,
) -> Path | None:
    """One ``prune`` line for the retention run — never raises."""
    return record_event(
        "prune",
        cutoff=cutoff.isoformat(),
        retention_days=retention_days,
        attempts_pruned=attempts_pruned,
        archived_files=archived_files,
    )
