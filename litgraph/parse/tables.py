# SPDX-License-Identifier: GPL-3.0-or-later
# LitGraph — Copyright (C) 2026 LitGraph contributors. GNU GPL v3.0.
"""Table reconstruction from PDF pages via ``pdfplumber``.

The heavy dependency (``pdfplumber``) is imported lazily inside
:func:`recover_tables` so that importing this module — and ``litgraph`` as a
whole — succeeds with only the core dependencies installed.  When ``pdfplumber``
is unavailable the function raises a clear, actionable :class:`ImportError`.
"""
from __future__ import annotations

from litgraph.config import LitGraphConfig, get_logger
from litgraph.ingest.types import BBox, Page, Table

_LOGGER = get_logger(__name__)


def _cell_to_text(cell: object) -> str:
    """Coerce a single pdfplumber table cell into a stripped string.

    Args:
        cell: A raw cell value from ``pdfplumber`` (``str`` or ``None``).

    Returns:
        The cell text with surrounding whitespace collapsed; an empty string
        for ``None`` cells.
    """
    if cell is None:
        return ""
    return " ".join(str(cell).split())


def _rows_to_raw_text(rows: list[list[str]]) -> str:
    """Render reconstructed rows into a tab/newline-delimited plain-text blob.

    Args:
        rows: The reconstructed table as a list of string rows.

    Returns:
        A human-readable representation: cells joined by tabs, rows by newlines.
    """
    return "\n".join("\t".join(row) for row in rows)


def recover_tables(
    pdf_path: str,
    page: Page,
    config: LitGraphConfig,
    plumber_pdf: object = None,
) -> list[Table]:
    """Reconstruct tables on a single page using ``pdfplumber``.

    Each detected table is normalized into a rectangular ``rows`` matrix of
    strings, a flattened ``raw_text`` blob, a generated id of the form
    ``"{page_number}-tbl-{i}"``, and a :class:`BBox` in PDF point coordinates.

    Args:
        pdf_path: Filesystem path to the source PDF.
        page: The :class:`~litgraph.ingest.types.Page` to extract tables from;
            ``page.number`` supplies the 1-based page index and the id prefix.
        config: The active :class:`~litgraph.config.LitGraphConfig` (reserved for
            future tuning of extraction strategy; currently uses pdfplumber
            defaults).
        plumber_pdf: An already-open ``pdfplumber.PDF`` to reuse.  When ``None``
            the PDF is opened (and closed) for this call; callers iterating many
            pages should open once and pass it here to avoid re-parsing the whole
            document per page (O(pages^2)).

    Returns:
        A list of :class:`~litgraph.ingest.types.Table` objects (possibly empty)
        in the order ``pdfplumber`` reports them on the page.

    Raises:
        ImportError: If ``pdfplumber`` is not installed (only when it must open
            the PDF itself, i.e. ``plumber_pdf is None``).
    """
    owns_pdf = plumber_pdf is None
    if owns_pdf:
        try:
            import pdfplumber  # type: ignore
        except ImportError as exc:  # pragma: no cover - exercised only without pdfplumber
            raise ImportError(
                "Table recovery needs `pip install litgraph[pdf]`"
            ) from exc
        plumber_pdf = pdfplumber.open(pdf_path)

    # ``config`` is accepted for API stability / future tuning; reference it so
    # linters do not flag it and so subclasses/callers see a consistent shape.
    _ = config

    page_number = page.number
    tables: list[Table] = []

    try:
        # pdfplumber pages are 0-indexed; LitGraph pages are 1-based.
        index = page_number - 1
        if index < 0 or index >= len(plumber_pdf.pages):
            _LOGGER.warning(
                "Page number %s out of range for %s (%s pages); no tables.",
                page_number,
                pdf_path,
                len(plumber_pdf.pages),
            )
            return tables

        plumber_page = plumber_pdf.pages[index]
        found = plumber_page.find_tables()
        for i, found_table in enumerate(found):
            raw_rows = found_table.extract() or []
            rows: list[list[str]] = [
                [_cell_to_text(cell) for cell in row] for row in raw_rows
            ]
            # Drop fully empty rows that pdfplumber sometimes emits for ruling lines.
            rows = [row for row in rows if any(cell for cell in row)]

            x0, top, x1, bottom = found_table.bbox
            bbox = BBox(
                x0=float(x0),
                y0=float(top),
                x1=float(x1),
                y1=float(bottom),
                page=page_number,
            )
            tables.append(
                Table(
                    id=f"{page_number}-tbl-{i}",
                    page=page_number,
                    bbox=bbox,
                    rows=rows,
                    raw_text=_rows_to_raw_text(rows),
                )
            )
    finally:
        if owns_pdf:
            plumber_pdf.close()

    _LOGGER.debug("Recovered %d table(s) on page %s.", len(tables), page_number)
    return tables
