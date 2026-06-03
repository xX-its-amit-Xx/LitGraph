# SPDX-License-Identifier: GPL-3.0-or-later
# LitGraph — Copyright (C) 2026 LitGraph contributors. GNU GPL v3.0.
"""Unit tests for PDF ingestion and OCR fallback.

These tests run with only the core dependencies installed: they build small
in-memory fixtures and never require a real PDF or model.  The one test that
exercises real ingestion is guarded with ``pytest.importorskip("fitz")`` so it
is skipped wherever PyMuPDF is not available.
"""
from __future__ import annotations

import pytest

from litgraph.config import LitGraphConfig
from litgraph.ingest.ocr import ocr_page, page_needs_ocr
from litgraph.ingest.pdf_ingest import PdfIngestor, detect_caption_label, ingest_pdf
from litgraph.ingest.types import BBox, Page, TextBlock


# --------------------------------------------------------------------------- #
# detect_caption_label
# --------------------------------------------------------------------------- #
def test_detect_caption_label_figure():
    result = detect_caption_label("Figure 1. Device architecture of the cell.")
    assert result == ("Figure 1", "figure")


def test_detect_caption_label_figure_abbreviated():
    assert detect_caption_label("Fig. 3 shows the J-V curves.") == ("Figure 3", "figure")
    assert detect_caption_label("Fig 12: absorption spectra") == ("Figure 12", "figure")


def test_detect_caption_label_table():
    result = detect_caption_label("Table 2 Photovoltaic parameters of the devices.")
    assert result == ("Table 2", "table")


def test_detect_caption_label_scheme_is_figure():
    result = detect_caption_label("Scheme 1 Synthetic route to the dye.")
    assert result == ("Scheme 1", "figure")


def test_detect_caption_label_non_caption():
    assert detect_caption_label("The power conversion efficiency was 22.1%.") is None
    assert detect_caption_label("") is None
    assert detect_caption_label("Figures were drawn in matplotlib.") is None  # no number


def test_detect_caption_label_case_insensitive():
    assert detect_caption_label("FIGURE 5. Bandgap diagram") == ("Figure 5", "figure")
    assert detect_caption_label("table 7 results") == ("Table 7", "table")


# --------------------------------------------------------------------------- #
# page_needs_ocr
# --------------------------------------------------------------------------- #
def _text_block(text: str, *, page: int = 1, order: int = 0) -> TextBlock:
    return TextBlock(
        id=f"b{order}",
        page=page,
        bbox=BBox(x0=0, y0=0, x1=100, y1=20, page=page),
        text=text,
        order=order,
    )


def _text_rich_page() -> Page:
    page = Page(number=1, width=612.0, height=792.0)
    page.text_blocks = [
        _text_block(
            "The perovskite solar cell achieved a power conversion efficiency "
            "of 22.1% under standard AM1.5G illumination conditions.",
            order=0,
        ),
        _text_block("Further characterisation confirmed the band gap of 1.55 eV.", order=1),
    ]
    return page


def _near_empty_page() -> Page:
    page = Page(number=2, width=612.0, height=792.0)
    page.text_blocks = [_text_block("Fig 1", page=2, order=0)]
    return page


def test_page_needs_ocr_text_rich_is_false():
    config = LitGraphConfig.default()
    assert page_needs_ocr(_text_rich_page(), config) is False


def test_page_needs_ocr_near_empty_is_true():
    config = LitGraphConfig.default()
    assert page_needs_ocr(_near_empty_page(), config) is True


def test_page_needs_ocr_empty_page_is_true():
    config = LitGraphConfig.default()
    empty = Page(number=3, width=612.0, height=792.0)
    assert page_needs_ocr(empty, config) is True


def test_page_needs_ocr_respects_disabled_flag():
    config = LitGraphConfig.default()
    config.ocr.enabled = False
    assert page_needs_ocr(_near_empty_page(), config) is False


def test_page_needs_ocr_skips_already_ocred_page():
    config = LitGraphConfig.default()
    page = _near_empty_page()
    page.ocr_used = True
    assert page_needs_ocr(page, config) is False


def test_page_needs_ocr_threshold_boundary():
    config = LitGraphConfig.default()
    config.ocr.min_text_chars_for_skip = 10
    page = Page(number=1, width=612.0, height=792.0)
    # Exactly 10 chars -> not below threshold -> no OCR.
    page.text_blocks = [_text_block("0123456789")]
    assert page_needs_ocr(page, config) is False
    # 9 chars -> below threshold -> needs OCR.
    page.text_blocks = [_text_block("012345678")]
    assert page_needs_ocr(page, config) is True


# --------------------------------------------------------------------------- #
# Module importability with core deps only
# --------------------------------------------------------------------------- #
def test_modules_import_without_heavy_deps():
    # The imports at the top of this file already exercise this; assert the
    # public API is present.
    assert callable(detect_caption_label)
    assert callable(page_needs_ocr)
    assert callable(ocr_page)
    assert callable(ingest_pdf)
    assert PdfIngestor(LitGraphConfig.default()).config is not None


def test_ocr_page_without_fitz_raises_importerror(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "fitz" or name.startswith("fitz."):
            raise ImportError("no fitz")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ImportError, match=r"litgraph\[pdf\]"):
        ocr_page("nonexistent.pdf", 1, LitGraphConfig.default())


def test_ingest_pdf_without_fitz_raises_importerror(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "fitz" or name.startswith("fitz."):
            raise ImportError("no fitz")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ImportError, match=r"litgraph\[pdf\]"):
        ingest_pdf("nonexistent.pdf", LitGraphConfig.default())


# --------------------------------------------------------------------------- #
# Real ingestion (only if PyMuPDF is installed)
# --------------------------------------------------------------------------- #
def _make_sample_pdf(fitz, path: str) -> None:
    """Build a tiny 1-page PDF with a paragraph and a figure caption."""
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text(
        (72, 100),
        "The perovskite solar cell achieved a power conversion efficiency of "
        "22.1% under AM1.5G illumination.",
        fontsize=11,
    )
    page.insert_text(
        (72, 400),
        "Figure 1. Current-voltage characteristics of the champion device.",
        fontsize=10,
    )
    doc.save(path)
    doc.close()


def test_ingest_real_pdf(tmp_path):
    fitz = pytest.importorskip("fitz")
    pdf_path = tmp_path / "sample.pdf"
    _make_sample_pdf(fitz, str(pdf_path))

    config = LitGraphConfig.default()
    config.output_dir = str(tmp_path / "out")
    # No tables/images in this synthetic PDF; disable OCR path noise.
    config.ocr.enabled = True

    doc = ingest_pdf(str(pdf_path), config)
    assert doc.doc_id == "sample"
    assert doc.source_path == str(pdf_path)
    assert len(doc.pages) == 1

    page = doc.get_page(1)
    assert page is not None
    full = doc.full_text
    assert "power conversion efficiency" in full
    assert "Figure 1" in full

    captions = list(doc.iter_captions())
    assert any(c.label == "Figure 1" and c.target_kind == "figure" for c in captions)

    # The caption block must be tagged kind="caption".
    caption_blocks = [b for b in doc.iter_text_blocks() if b.kind == "caption"]
    assert any(b.text.startswith("Figure 1") for b in caption_blocks)
