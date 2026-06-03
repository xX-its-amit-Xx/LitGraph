# SPDX-License-Identifier: GPL-3.0-or-later
# LitGraph — Copyright (C) 2026 LitGraph contributors. GNU GPL v3.0.
"""Layout-aware PDF ingestion.

Turns a PDF on disk into a fully typed :class:`~litgraph.ingest.types.IngestedDocument`:
ordered pages, text blocks with bounding boxes, detected captions, exported
figure images, and recovered tables (delegated to
:func:`litgraph.parse.tables.recover_tables`).  Heavy libraries (``fitz``/PyMuPDF
and ``pdfplumber``) are imported lazily inside the methods that use them, so
``import litgraph.ingest.pdf_ingest`` succeeds with only the core dependencies
installed.

Coordinate convention follows PyMuPDF: origin at the top-left of the page, ``x``
increasing left->right, ``y`` increasing top->bottom, in PDF points (1/72").
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Literal, Optional

from litgraph.config import LitGraphConfig, get_logger
from litgraph.ingest.types import (
    BBox,
    Caption,
    Figure,
    IngestedDocument,
    Page,
    Table,
    TextBlock,
)

_LOGGER = get_logger(__name__)

# Caption labels such as "Figure 1", "Fig. 2", "Table 3", "Scheme 1".  Schemes
# are treated as figures (they are image-like, not tabular).
_CAPTION_RE = re.compile(
    r"^\s*(?P<kind>Fig(?:ure)?|Table|Scheme)\s*\.?\s*(?P<num>\d+)",
    re.IGNORECASE,
)


def detect_caption_label(text: str) -> Optional[tuple[str, Literal["figure", "table"]]]:
    """Detect a caption label at the start of a text block.

    Recognises ``Figure``/``Fig``/``Fig.``, ``Table``, and ``Scheme`` followed by
    a number.  ``Table`` maps to ``"table"``; everything else (figures, schemes)
    maps to ``"figure"``.

    Args:
        text: The raw text of a candidate block.

    Returns:
        A ``(label, target_kind)`` tuple — for example ``("Figure 1", "figure")``
        or ``("Table 2", "table")`` — or ``None`` if ``text`` does not begin with
        a recognised caption label.
    """
    if not text:
        return None
    match = _CAPTION_RE.match(text)
    if match is None:
        return None
    raw_kind = match.group("kind").lower()
    num = match.group("num")
    if raw_kind.startswith("fig"):
        label = f"Figure {num}"
        target: Literal["figure", "table"] = "figure"
    elif raw_kind == "scheme":
        label = f"Scheme {num}"
        target = "figure"
    else:  # table
        label = f"Table {num}"
        target = "table"
    return label, target


class PdfIngestor:
    """Parses a PDF into an :class:`IngestedDocument` using PyMuPDF + pdfplumber.

    The ingestor is configured once and may be reused across documents.  All
    heavy imports happen inside :meth:`ingest` (and its helpers), so constructing
    a ``PdfIngestor`` never requires the PDF stack to be installed.

    Attributes:
        config: The active :class:`LitGraphConfig`.
    """

    def __init__(self, config: LitGraphConfig) -> None:
        """Initialise the ingestor.

        Args:
            config: Runtime configuration controlling image export, OCR
                fallback, and rendering DPI.
        """
        self.config = config

    def ingest(self, path: str | Path) -> IngestedDocument:
        """Ingest a single PDF file.

        Args:
            path: Filesystem path to the PDF.

        Returns:
            A populated :class:`IngestedDocument` with one :class:`Page` per
            PDF page, text blocks, detected captions, exported figures, and
            recovered tables.

        Raises:
            ImportError: If PyMuPDF (``fitz``) is not installed.
            FileNotFoundError: If ``path`` does not exist.
        """
        try:
            import fitz  # type: ignore  # PyMuPDF
        except ImportError as exc:  # pragma: no cover - exercised without fitz
            raise ImportError(
                "PDF ingestion needs `pip install litgraph[pdf]`"
            ) from exc

        pdf_path = Path(path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        doc_id = self._make_doc_id(pdf_path)
        figures_dir = Path(self.config.output_dir) / "figures" / doc_id

        document = fitz.open(str(pdf_path))
        # Open pdfplumber ONCE for the whole document (reused per page) so table
        # recovery does not re-parse the entire PDF on every page (O(pages^2)).
        plumber_pdf = self._open_plumber(str(pdf_path))
        try:
            meta = document.metadata or {}
            pages: list[Page] = []
            for page_index in range(document.page_count):
                fitz_page = document.load_page(page_index)
                page = self._ingest_page(
                    fitz=fitz,
                    fitz_page=fitz_page,
                    page_number=page_index + 1,
                    doc_id=doc_id,
                    figures_dir=figures_dir,
                )
                self._maybe_recover_tables(str(pdf_path), page, doc_id, plumber_pdf)
                self._maybe_ocr(str(pdf_path), page, doc_id)
                pages.append(page)
        finally:
            document.close()
            if plumber_pdf is not None:
                try:
                    plumber_pdf.close()
                except Exception:  # noqa: BLE001 - best-effort cleanup
                    pass

        ingested = IngestedDocument(
            doc_id=doc_id,
            source_path=str(pdf_path),
            title=(meta.get("title") or None),
            authors=self._split_authors(meta.get("author")),
            pages=pages,
            metadata={k: v for k, v in meta.items() if v},
        )
        _LOGGER.info(
            "Ingested %s: %d page(s), %d figure(s), %d table(s)",
            doc_id,
            len(ingested.pages),
            sum(1 for _ in ingested.iter_figures()),
            sum(1 for _ in ingested.iter_tables()),
        )
        return ingested

    # ------------------------------------------------------------------ #
    # Per-page extraction
    # ------------------------------------------------------------------ #
    def _ingest_page(
        self,
        *,
        fitz,
        fitz_page,
        page_number: int,
        doc_id: str,
        figures_dir: Path,
    ) -> Page:
        """Extract text blocks, captions, and figures for a single page."""
        rect = fitz_page.rect
        page = Page(number=page_number, width=float(rect.width), height=float(rect.height))

        self._extract_text_blocks(fitz_page, page, doc_id)
        if self.config.ingest.extract_images:
            self._extract_figures(
                fitz=fitz,
                fitz_page=fitz_page,
                page=page,
                doc_id=doc_id,
                figures_dir=figures_dir,
            )
        return page

    def _extract_text_blocks(self, fitz_page, page: Page, doc_id: str) -> None:
        """Populate ``page.text_blocks`` and ``page.captions`` from text blocks."""
        raw = fitz_page.get_text("dict")
        order = 0
        for block in raw.get("blocks", []):
            if block.get("type", 0) != 0:  # 0 == text block; 1 == image block
                continue
            lines = block.get("lines", [])
            text_parts: list[str] = []
            font_sizes: list[float] = []
            for line in lines:
                for span in line.get("spans", []):
                    span_text = span.get("text", "")
                    if span_text:
                        text_parts.append(span_text)
                    size = span.get("size")
                    if size is not None:
                        font_sizes.append(float(size))
            text = " ".join(part.strip() for part in text_parts if part.strip()).strip()
            if not text:
                continue

            bx0, by0, bx1, by1 = block.get("bbox", (0.0, 0.0, 0.0, 0.0))
            bbox = BBox(
                x0=float(bx0),
                y0=float(by0),
                x1=float(bx1),
                y1=float(by1),
                page=page.number,
            )
            font_size = (sum(font_sizes) / len(font_sizes)) if font_sizes else None

            block_id = f"{doc_id}-p{page.number}-b{order}"
            caption_info = detect_caption_label(text)
            kind: str = "caption" if caption_info is not None else "paragraph"
            page.text_blocks.append(
                TextBlock(
                    id=block_id,
                    page=page.number,
                    bbox=bbox,
                    text=text,
                    kind=kind,  # type: ignore[arg-type]
                    font_size=font_size,
                    order=order,
                )
            )
            if caption_info is not None:
                label, target_kind = caption_info
                cap_index = len(page.captions)
                page.captions.append(
                    Caption(
                        id=f"{doc_id}-p{page.number}-cap{cap_index}",
                        page=page.number,
                        bbox=bbox,
                        text=text,
                        label=label,
                        target_kind=target_kind,
                    )
                )
            order += 1

    def _extract_figures(
        self,
        *,
        fitz,
        fitz_page,
        page: Page,
        doc_id: str,
        figures_dir: Path,
    ) -> None:
        """Export raster images on the page as figures and set ``image_path``."""
        min_area = self.config.ingest.min_image_area
        fig_index = 0
        seen_xrefs: set[int] = set()
        for img in fitz_page.get_images(full=True):
            xref = img[0]
            if xref in seen_xrefs:
                continue
            seen_xrefs.add(xref)

            rects = fitz_page.get_image_rects(xref)
            if not rects:
                continue
            rect = rects[0]
            bbox = BBox(
                x0=float(rect.x0),
                y0=float(rect.y0),
                x1=float(rect.x1),
                y1=float(rect.y1),
                page=page.number,
            )
            if bbox.area < min_area:
                continue

            fig_id = f"{doc_id}-p{page.number}-fig{fig_index}"
            image_path = self._export_image(fitz, fitz_page.parent, xref, fig_id, figures_dir)
            page.figures.append(
                Figure(
                    id=fig_id,
                    page=page.number,
                    bbox=bbox,
                    image_path=image_path,
                )
            )
            fig_index += 1

    def _export_image(
        self,
        fitz,
        document,
        xref: int,
        fig_id: str,
        figures_dir: Path,
    ) -> Optional[str]:
        """Write a single image xref to ``{figures_dir}/{fig_id}.png``.

        Returns the written path, or ``None`` if extraction failed (the figure
        is still recorded with its bounding box so linking can proceed).
        """
        figures_dir.mkdir(parents=True, exist_ok=True)
        out_path = figures_dir / f"{fig_id}.png"
        try:
            pix = fitz.Pixmap(document, xref)
            # Normalise to RGB (drop alpha / CMYK) before writing PNG.
            if pix.n - pix.alpha >= 4 or pix.alpha:
                pix = fitz.Pixmap(fitz.csRGB, pix)
            pix.save(str(out_path))
        except Exception as exc:  # noqa: BLE001 - image export is best-effort
            _LOGGER.warning("Failed to export image %s (xref=%d): %s", fig_id, xref, exc)
            return None
        return str(out_path)

    # ------------------------------------------------------------------ #
    # Delegated structure recovery + OCR fallback
    # ------------------------------------------------------------------ #
    @staticmethod
    def _open_plumber(pdf_path: str) -> object:
        """Open a ``pdfplumber.PDF`` once per document, or ``None`` if unavailable.

        Returning ``None`` (pdfplumber missing or open failed) makes table
        recovery degrade gracefully instead of aborting ingestion.
        """
        try:
            import pdfplumber  # type: ignore
        except ImportError:
            return None
        try:
            return pdfplumber.open(pdf_path)
        except Exception as exc:  # noqa: BLE001 - best-effort; ingestion continues
            _LOGGER.warning("Could not open %s with pdfplumber: %s", pdf_path, exc)
            return None

    def _maybe_recover_tables(
        self, pdf_path: str, page: Page, doc_id: str, plumber_pdf: object = None
    ) -> None:
        """Delegate table recovery to :func:`litgraph.parse.tables.recover_tables`.

        Imported lazily here to avoid an import cycle (``parse`` depends on the
        ingest types).  Failures are logged and swallowed so a missing optional
        feature never aborts ingestion.  ``plumber_pdf`` is the document-level
        handle opened once by :meth:`ingest`.
        """
        try:
            from litgraph.parse.tables import recover_tables
        except ImportError as exc:
            _LOGGER.debug("Table recovery unavailable (%s); skipping page %d", exc, page.number)
            return
        try:
            tables: list[Table] = recover_tables(pdf_path, page, self.config, plumber_pdf)
        except ImportError as exc:
            _LOGGER.debug("Table recovery needs extra deps (%s); skipping", exc)
            return
        except Exception as exc:  # noqa: BLE001 - table recovery is best-effort
            _LOGGER.warning("Table recovery failed on page %d: %s", page.number, exc)
            return
        page.tables.extend(tables)

    def _maybe_ocr(self, pdf_path: str, page: Page, doc_id: str) -> None:
        """Run OCR fallback when a page has too little extracted text.

        Imports :mod:`litgraph.ingest.ocr` lazily.  When OCR augments the page,
        the recovered blocks are appended and ``page.ocr_used`` is set.
        """
        if not self.config.ocr.enabled:
            return
        from litgraph.ingest.ocr import ocr_page, page_needs_ocr

        if not page_needs_ocr(page, self.config):
            return
        page.is_scanned = True
        try:
            ocr_blocks = ocr_page(pdf_path, page.number, self.config)
        except ImportError as exc:
            _LOGGER.warning(
                "Page %d looks scanned but OCR is unavailable: %s", page.number, exc
            )
            return
        except Exception as exc:  # noqa: BLE001 - OCR is best-effort
            _LOGGER.warning("OCR failed on page %d: %s", page.number, exc)
            return
        if ocr_blocks:
            page.text_blocks.extend(ocr_blocks)
            page.ocr_used = True
            # OCR text may itself contain captions.
            for tb in ocr_blocks:
                caption_info = detect_caption_label(tb.text)
                if caption_info is not None:
                    tb.kind = "caption"
                    label, target_kind = caption_info
                    cap_index = len(page.captions)
                    page.captions.append(
                        Caption(
                            id=f"{doc_id}-p{page.number}-cap{cap_index}",
                            page=page.number,
                            bbox=tb.bbox,
                            text=tb.text,
                            label=label,
                            target_kind=target_kind,
                        )
                    )

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _make_doc_id(pdf_path: Path) -> str:
        """Derive a stable, filesystem-safe doc id from the PDF stem."""
        stem = pdf_path.stem or "document"
        cleaned = re.sub(r"[^0-9A-Za-z._-]+", "-", stem).strip("-")
        return cleaned or "document"

    @staticmethod
    def _split_authors(author: Optional[str]) -> list[str]:
        """Split a PDF ``author`` metadata string into individual names."""
        if not author:
            return []
        parts = re.split(r"\s*(?:;|,| and | & )\s*", author)
        return [p.strip() for p in parts if p.strip()]


def ingest_pdf(path: str | Path, config: LitGraphConfig) -> IngestedDocument:
    """Convenience wrapper around :class:`PdfIngestor`.

    Args:
        path: Filesystem path to the PDF.
        config: Runtime configuration.

    Returns:
        The ingested document.
    """
    return PdfIngestor(config).ingest(path)
