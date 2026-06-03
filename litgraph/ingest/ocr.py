# SPDX-License-Identifier: GPL-3.0-or-later
# LitGraph — Copyright (C) 2026 LitGraph contributors. GNU GPL v3.0.
"""Optical character recognition fallback for scanned / image-only PDF pages.

When a page yields too little extractable text (a scanned image, a figure-heavy
page, or a born-digital page with embedded fonts that PyMuPDF cannot decode), we
render it to a raster image and run OCR.  Heavy libraries (``pytesseract`` or
``doctr``, ``PIL``, and ``fitz``/PyMuPDF for rendering) are imported lazily inside
:func:`ocr_page`, so importing this module needs only the core dependencies.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from litgraph.config import LitGraphConfig, get_logger
from litgraph.ingest.types import BBox, Page, TextBlock

if TYPE_CHECKING:  # pragma: no cover - typing only
    pass

_LOGGER = get_logger(__name__)


def page_needs_ocr(page: Page, config: LitGraphConfig) -> bool:
    """Decide whether a page should be sent through OCR.

    A page needs OCR when OCR is enabled and the total number of characters
    already extracted from its text blocks is below
    ``config.ocr.min_text_chars_for_skip``.  A page that has already been OCR'd
    is never re-processed.

    Args:
        page: The page to inspect.
        config: Runtime configuration (uses ``config.ocr``).

    Returns:
        ``True`` if OCR should be run for this page, otherwise ``False``.
    """
    if not config.ocr.enabled:
        return False
    if page.ocr_used:
        return False
    total_chars = sum(len(block.text.strip()) for block in page.text_blocks)
    return total_chars < config.ocr.min_text_chars_for_skip


def ocr_page(pdf_path: str, page_number: int, config: LitGraphConfig) -> list[TextBlock]:
    """Render a PDF page and OCR it into text blocks.

    The page is rendered to a raster image with PyMuPDF at
    ``config.ingest.render_dpi`` and passed to the configured OCR engine
    (``pytesseract`` or ``doctr``).  Recognised words are grouped into
    line-level :class:`TextBlock` objects whose bounding boxes are mapped back
    from pixel coordinates to PDF points.

    Args:
        pdf_path: Path to the source PDF.
        page_number: 1-based page number to OCR.
        config: Runtime configuration (uses ``config.ingest.render_dpi`` and
            ``config.ocr``).

    Returns:
        A list of OCR-derived text blocks (possibly empty if nothing legible was
        found).  Each block's ``id`` is namespaced with ``ocr`` and ``kind`` is
        ``"other"`` so callers can distinguish OCR output from native text.

    Raises:
        ImportError: If PyMuPDF or the selected OCR engine is not installed.
        ValueError: If ``page_number`` is out of range for the document.
    """
    try:
        import fitz  # type: ignore  # PyMuPDF
    except ImportError as exc:  # pragma: no cover - exercised without fitz
        raise ImportError("OCR rendering needs `pip install litgraph[pdf]`") from exc

    dpi = max(1, int(config.ingest.render_dpi))
    scale = dpi / 72.0  # PDF points are 1/72"; pixmap scale maps pt -> px.

    document = fitz.open(pdf_path)
    try:
        index = page_number - 1
        if index < 0 or index >= document.page_count:
            raise ValueError(
                f"page_number {page_number} out of range (document has "
                f"{document.page_count} page(s))"
            )
        fitz_page = document.load_page(index)
        matrix = fitz.Matrix(scale, scale)
        pix = fitz_page.get_pixmap(matrix=matrix, alpha=False)
        png_bytes = pix.tobytes("png")
    finally:
        document.close()

    engine = config.ocr.engine
    if engine == "pytesseract":
        return _ocr_pytesseract(png_bytes, page_number, scale, config)
    if engine == "doctr":
        return _ocr_doctr(png_bytes, page_number, scale, config)
    raise ImportError(  # pragma: no cover - guarded by config Literal
        f"OCR engine {engine!r} needs `pip install litgraph[ocr]`"
    )


def _load_pil_image(png_bytes: bytes):
    """Decode PNG bytes into a PIL image (lazy import)."""
    try:
        import io

        from PIL import Image  # type: ignore
    except ImportError as exc:  # pragma: no cover - exercised without PIL
        raise ImportError("OCR needs `pip install litgraph[ocr]`") from exc
    return Image.open(io.BytesIO(png_bytes))


def _ocr_pytesseract(
    png_bytes: bytes,
    page_number: int,
    scale: float,
    config: LitGraphConfig,
) -> list[TextBlock]:
    """Run pytesseract and group words into line-level text blocks."""
    try:
        import pytesseract  # type: ignore
        from pytesseract import Output  # type: ignore
    except ImportError as exc:  # pragma: no cover - exercised without pytesseract
        raise ImportError("Tesseract OCR needs `pip install litgraph[ocr]`") from exc

    image = _load_pil_image(png_bytes)
    data = pytesseract.image_to_data(
        image, lang=config.ocr.language, output_type=Output.DICT
    )

    n = len(data.get("text", []))
    # Group recognised words by (block, paragraph, line) to form text blocks.
    lines: dict[tuple[int, int, int], dict] = {}
    for i in range(n):
        word = (data["text"][i] or "").strip()
        if not word:
            continue
        try:
            conf = float(data["conf"][i])
        except (TypeError, ValueError):
            conf = -1.0
        if conf < 0:  # tesseract emits -1 for non-text regions
            continue
        key = (
            int(data.get("block_num", [0] * n)[i]),
            int(data.get("par_num", [0] * n)[i]),
            int(data.get("line_num", [0] * n)[i]),
        )
        left = float(data["left"][i])
        top = float(data["top"][i])
        right = left + float(data["width"][i])
        bottom = top + float(data["height"][i])
        entry = lines.setdefault(
            key,
            {"words": [], "x0": left, "y0": top, "x1": right, "y1": bottom},
        )
        entry["words"].append(word)
        entry["x0"] = min(entry["x0"], left)
        entry["y0"] = min(entry["y0"], top)
        entry["x1"] = max(entry["x1"], right)
        entry["y1"] = max(entry["y1"], bottom)

    blocks: list[TextBlock] = []
    for order, key in enumerate(sorted(lines.keys())):
        entry = lines[key]
        text = " ".join(entry["words"]).strip()
        if not text:
            continue
        bbox = BBox(
            x0=entry["x0"] / scale,
            y0=entry["y0"] / scale,
            x1=entry["x1"] / scale,
            y1=entry["y1"] / scale,
            page=page_number,
        )
        blocks.append(
            TextBlock(
                id=f"ocr-p{page_number}-l{order}",
                page=page_number,
                bbox=bbox,
                text=text,
                kind="other",
                order=order,
            )
        )
    return blocks


def _ocr_doctr(
    png_bytes: bytes,
    page_number: int,
    scale: float,
    config: LitGraphConfig,
) -> list[TextBlock]:
    """Run docTR and convert its hierarchical export into text blocks."""
    try:
        import numpy as np

        from doctr.models import ocr_predictor  # type: ignore
    except ImportError as exc:  # pragma: no cover - exercised without doctr
        raise ImportError("docTR OCR needs `pip install litgraph[ocr]`") from exc

    image = _load_pil_image(png_bytes).convert("RGB")
    arr = np.asarray(image)
    height_px, width_px = arr.shape[0], arr.shape[1]

    predictor = ocr_predictor(pretrained=True)
    result = predictor([arr])
    export = result.export()

    blocks: list[TextBlock] = []
    order = 0
    for page in export.get("pages", []):
        for block in page.get("blocks", []):
            for line in block.get("lines", []):
                words = [w.get("value", "") for w in line.get("words", [])]
                text = " ".join(w for w in words if w).strip()
                if not text:
                    continue
                (rx0, ry0), (rx1, ry1) = line.get(
                    "geometry", ((0.0, 0.0), (0.0, 0.0))
                )
                # docTR geometry is relative [0, 1]; map to px then to PDF points.
                bbox = BBox(
                    x0=(rx0 * width_px) / scale,
                    y0=(ry0 * height_px) / scale,
                    x1=(rx1 * width_px) / scale,
                    y1=(ry1 * height_px) / scale,
                    page=page_number,
                )
                blocks.append(
                    TextBlock(
                        id=f"ocr-p{page_number}-l{order}",
                        page=page_number,
                        bbox=bbox,
                        text=text,
                        kind="other",
                        order=order,
                    )
                )
                order += 1
    return blocks
