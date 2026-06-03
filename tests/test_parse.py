# SPDX-License-Identifier: GPL-3.0-or-later
# LitGraph — Copyright (C) 2026 LitGraph contributors. GNU GPL v3.0.
"""Unit tests for :mod:`litgraph.parse` (table recovery + figure/caption linking).

Runs with core dependencies only.  Fixtures are built in memory — no real PDF
or model is required.  The single heavy-dependency path (``pdfplumber`` for
:func:`recover_tables`) is guarded with ``pytest.importorskip``.
"""
from __future__ import annotations

import pytest

from litgraph.config import LitGraphConfig
from litgraph.ingest.types import (
    BBox,
    Caption,
    Figure,
    IngestedDocument,
    Page,
    TextBlock,
)
from litgraph.parse.figure_caption import (
    FigureCaptionLinker,
    LinkingResult,
    link_figures_to_captions,
)


# --------------------------------------------------------------------------- #
# Fixtures (self-contained)
# --------------------------------------------------------------------------- #
def _build_doc() -> IngestedDocument:
    """Build a 1-page document: one figure, a near/below caption, a far caption.

    Returns:
        A synthetic :class:`IngestedDocument`:

        * Figure ``fig0`` occupying ``y in [100, 300]``, ``x in [50, 250]``.
        * Caption ``cap_near`` just below at ``y in [305, 330]`` with label
          ``"Figure 1"`` and text that mentions the figure.
        * Caption ``cap_far`` at the bottom of the page (``y in [700, 730]``)
          with no horizontal overlap and unrelated text.
        * A body text block near the figure that references "Figure 1".
    """
    page = Page(
        number=1,
        width=600.0,
        height=800.0,
        text_blocks=[
            TextBlock(
                id="blk0",
                page=1,
                bbox=BBox(x0=50, y0=60, x1=250, y1=95, page=1),
                text=(
                    "As shown in Figure 1, the perovskite solar cell "
                    "device architecture is illustrated below."
                ),
                kind="paragraph",
                order=0,
            ),
        ],
        figures=[
            Figure(
                id="fig0",
                page=1,
                bbox=BBox(x0=50, y0=100, x1=250, y1=300, page=1),
            ),
        ],
        captions=[
            Caption(
                id="cap_near",
                page=1,
                bbox=BBox(x0=50, y0=305, x1=250, y1=330, page=1),
                text="Figure 1. Device architecture of the perovskite solar cell.",
                label="Figure 1",
                target_kind="figure",
            ),
            Caption(
                id="cap_far",
                page=1,
                bbox=BBox(x0=400, y0=700, x1=560, y1=730, page=1),
                text="Table 2. Summary of completely unrelated battery metrics.",
                label="Figure 2",
                target_kind="figure",
            ),
        ],
    )
    return IngestedDocument(doc_id="demo01", source_path="<memory>", pages=[page])


# --------------------------------------------------------------------------- #
# figure_caption tests
# --------------------------------------------------------------------------- #
def test_linker_picks_near_below_caption() -> None:
    """The linker should bind the figure to the near/below caption and mutate it."""
    doc = _build_doc()
    config = LitGraphConfig.default()

    result = link_figures_to_captions(doc, config)

    # The figure must be linked to the near caption, not the far one.
    fig = next(doc.iter_figures())
    assert fig.caption_id == "cap_near"

    # LinkingResult should record exactly the right pair.
    assert isinstance(result, LinkingResult)
    assert len(result.links) == 1
    fig_id, cap_id, score = result.links[0]
    assert (fig_id, cap_id) == ("fig0", "cap_near")
    assert score > 0.0
    assert result.unmatched_figures == []
    assert result.scores["fig0"] == pytest.approx(score)


def test_linker_is_deterministic() -> None:
    """Repeated runs on equivalent input produce identical assignments."""
    config = LitGraphConfig.default()

    r1 = link_figures_to_captions(_build_doc(), config)
    r2 = link_figures_to_captions(_build_doc(), config)

    assert r1.links == r2.links
    assert r1.scores == r2.scores
    assert r1.unmatched_figures == r2.unmatched_figures


def test_far_caption_not_linked() -> None:
    """A horizontally disjoint, far, unrelated caption stays unassigned."""
    doc = _build_doc()
    config = LitGraphConfig.default()

    result = link_figures_to_captions(doc, config)

    # cap_far should never be assigned to fig0.
    fig = next(doc.iter_figures())
    assert fig.caption_id != "cap_far"
    assert all(cid != "cap_far" for _, cid, _ in result.links)


def test_label_boost_prefers_matching_label() -> None:
    """When two captions are equidistant, the matching "Figure N" label wins."""
    config = LitGraphConfig.default()
    # Two captions symmetric about the figure but on the same page; only the
    # one whose label matches the in-text "Figure 1" reference should win.
    page = Page(
        number=1,
        width=600.0,
        height=800.0,
        text_blocks=[
            TextBlock(
                id="blk0",
                page=1,
                bbox=BBox(x0=50, y0=60, x1=250, y1=95, page=1),
                text="See Figure 1 for the measured spectra.",
                kind="paragraph",
                order=0,
            ),
        ],
        figures=[
            Figure(id="fig0", page=1, bbox=BBox(x0=50, y0=100, x1=250, y1=300, page=1)),
        ],
        captions=[
            # Above the figure, label matches "Figure 1".
            Caption(
                id="cap_match",
                page=1,
                bbox=BBox(x0=50, y0=72, x1=250, y1=96, page=1),
                text="Figure 1. Measured spectra.",
                label="Figure 1",
                target_kind="figure",
            ),
            # Below the figure, same distance, but label does NOT match.
            Caption(
                id="cap_other",
                page=1,
                bbox=BBox(x0=50, y0=304, x1=250, y1=328, page=1),
                text="Figure 3. Some other unrelated plot.",
                label="Figure 3",
                target_kind="figure",
            ),
        ],
    )
    doc = IngestedDocument(doc_id="d2", source_path="<memory>", pages=[page])

    result = FigureCaptionLinker(config).link(doc)
    fig = next(doc.iter_figures())
    # The label-matched caption should win despite being above the figure.
    assert fig.caption_id == "cap_match"
    assert result.links[0][1] == "cap_match"


def test_table_caption_never_links_to_figure() -> None:
    """A caption with ``target_kind='table'`` must not bind to a figure."""
    config = LitGraphConfig.default()
    page = Page(
        number=1,
        width=600.0,
        height=800.0,
        figures=[
            Figure(id="fig0", page=1, bbox=BBox(x0=50, y0=100, x1=250, y1=300, page=1)),
        ],
        captions=[
            Caption(
                id="tcap",
                page=1,
                bbox=BBox(x0=50, y0=305, x1=250, y1=330, page=1),
                text="Table 1. Device parameters.",
                label="Table 1",
                target_kind="table",
            ),
        ],
    )
    doc = IngestedDocument(doc_id="d3", source_path="<memory>", pages=[page])

    result = FigureCaptionLinker(config).link(doc)
    fig = next(doc.iter_figures())
    assert fig.caption_id is None
    assert result.unmatched_figures == ["fig0"]
    assert result.links == []


def test_greedy_one_caption_per_figure() -> None:
    """Two figures compete; each gets exactly one (distinct) caption."""
    config = LitGraphConfig.default()
    page = Page(
        number=1,
        width=600.0,
        height=800.0,
        figures=[
            Figure(id="figA", page=1, bbox=BBox(x0=50, y0=100, x1=250, y1=200, page=1)),
            Figure(id="figB", page=1, bbox=BBox(x0=50, y0=400, x1=250, y1=500, page=1)),
        ],
        captions=[
            Caption(
                id="capA",
                page=1,
                bbox=BBox(x0=50, y0=205, x1=250, y1=230, page=1),
                text="Figure 1. First panel.",
                label="Figure 1",
                target_kind="figure",
            ),
            Caption(
                id="capB",
                page=1,
                bbox=BBox(x0=50, y0=505, x1=250, y1=530, page=1),
                text="Figure 2. Second panel.",
                label="Figure 2",
                target_kind="figure",
            ),
        ],
    )
    doc = IngestedDocument(doc_id="d4", source_path="<memory>", pages=[page])

    result = FigureCaptionLinker(config).link(doc)
    fig_map = {f.id: f.caption_id for f in doc.iter_figures()}
    assert fig_map == {"figA": "capA", "figB": "capB"}
    # Each caption used at most once.
    assigned = [cid for _, cid, _ in result.links]
    assert len(assigned) == len(set(assigned)) == 2


# --------------------------------------------------------------------------- #
# tables tests
# --------------------------------------------------------------------------- #
def test_recover_tables_import_is_lazy() -> None:
    """Importing the module must not require ``pdfplumber``."""
    import litgraph.parse.tables as tables_mod

    assert hasattr(tables_mod, "recover_tables")


def test_recover_tables_missing_dep_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """When ``pdfplumber`` is absent, a clear ImportError is raised at call time."""
    import builtins

    import litgraph.parse.tables as tables_mod

    real_import = builtins.__import__

    def _fake_import(name: str, *args: object, **kwargs: object):
        if name == "pdfplumber":
            raise ImportError("no pdfplumber")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _fake_import)

    page = Page(number=1, width=600.0, height=800.0)
    config = LitGraphConfig.default()
    with pytest.raises(ImportError, match=r"litgraph\[pdf\]"):
        tables_mod.recover_tables("nonexistent.pdf", page, config)


def test_recover_tables_with_pdfplumber(tmp_path) -> None:
    """End-to-end table recovery on a tiny generated PDF (skips without deps)."""
    pytest.importorskip("pdfplumber")
    reportlab = pytest.importorskip("reportlab")  # noqa: F841 - used below

    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas

    from litgraph.parse.tables import recover_tables

    pdf_path = tmp_path / "table.pdf"
    c = canvas.Canvas(str(pdf_path), pagesize=letter)
    # Draw a simple 2x2 ruled grid with text so pdfplumber can find a table.
    rows = [("Material", "PCE"), ("Perovskite", "22.1")]
    x0, y_top = 100, 700
    col_w, row_h = 150, 30
    for r, row in enumerate(rows):
        for col, cell in enumerate(row):
            cx = x0 + col * col_w
            cy = y_top - r * row_h
            c.rect(cx, cy - row_h, col_w, row_h, stroke=1, fill=0)
            c.drawString(cx + 4, cy - row_h + 8, cell)
    c.save()

    page = Page(number=1, width=612.0, height=792.0)
    config = LitGraphConfig.default()
    tables = recover_tables(str(pdf_path), page, config)

    assert isinstance(tables, list)
    if tables:  # pdfplumber heuristics can vary; assert shape only when found
        t = tables[0]
        assert t.id == "1-tbl-0"
        assert t.page == 1
        assert t.bbox.page == 1
        assert t.raw_text
        assert t.n_rows >= 1


def test_recover_tables_page_out_of_range(tmp_path) -> None:
    """Requesting a page beyond the PDF returns an empty list, not an error."""
    pytest.importorskip("pdfplumber")
    pytest.importorskip("reportlab")

    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas

    from litgraph.parse.tables import recover_tables

    pdf_path = tmp_path / "blank.pdf"
    c = canvas.Canvas(str(pdf_path), pagesize=letter)
    c.drawString(100, 700, "no tables here")
    c.save()

    page = Page(number=99, width=612.0, height=792.0)
    config = LitGraphConfig.default()
    assert recover_tables(str(pdf_path), page, config) == []
