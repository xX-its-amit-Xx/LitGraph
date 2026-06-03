# SPDX-License-Identifier: GPL-3.0-or-later
# LitGraph — Copyright (C) 2026 LitGraph contributors. GNU GPL v3.0.
"""Typed, layout-aware data models for the ingestion stage.

These Pydantic v2 models are the contract between :mod:`litgraph.ingest` and
every downstream stage.  They depend only on the standard library and Pydantic,
so this module imports with no heavy dependencies installed.

Coordinate convention (PyMuPDF): origin is the top-left of the page, ``x``
increases left->right and ``y`` increases top->bottom, in PDF points (1/72").
"""
from __future__ import annotations

from typing import Iterator, Literal, Optional

from pydantic import BaseModel, Field

BlockKind = Literal["paragraph", "heading", "caption", "reference", "table", "other"]


class BBox(BaseModel):
    """Axis-aligned bounding box in PDF point coordinates."""

    x0: float
    y0: float
    x1: float
    y1: float
    page: int = 0

    @property
    def width(self) -> float:
        return max(0.0, self.x1 - self.x0)

    @property
    def height(self) -> float:
        return max(0.0, self.y1 - self.y0)

    @property
    def area(self) -> float:
        return self.width * self.height

    def center(self) -> tuple[float, float]:
        return ((self.x0 + self.x1) / 2.0, (self.y0 + self.y1) / 2.0)

    def iou(self, other: "BBox") -> float:
        """Intersection-over-union with ``other`` (``0.0`` on different pages)."""
        if self.page != other.page:
            return 0.0
        ix0, iy0 = max(self.x0, other.x0), max(self.y0, other.y0)
        ix1, iy1 = min(self.x1, other.x1), min(self.y1, other.y1)
        inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
        union = self.area + other.area - inter
        return inter / union if union > 0 else 0.0

    def vertical_distance(self, other: "BBox") -> float:
        """Signed vertical gap to ``other``.

        Positive when ``other`` lies *below* this box, negative when *above*,
        and ``0.0`` when the two overlap vertically.  Captions usually sit just
        below a figure, so a small positive value is a strong link signal.
        """
        if other.y0 >= self.y1:
            return other.y0 - self.y1
        if other.y1 <= self.y0:
            return other.y1 - self.y0
        return 0.0

    def horizontal_overlap(self, other: "BBox") -> float:
        """Width of horizontal overlap between the two boxes (``0`` if disjoint)."""
        return max(0.0, min(self.x1, other.x1) - max(self.x0, other.x0))


class TextBlock(BaseModel):
    id: str
    page: int
    bbox: BBox
    text: str
    kind: BlockKind = "paragraph"
    font_size: Optional[float] = None
    order: int = 0


class Caption(BaseModel):
    id: str
    page: int
    bbox: BBox
    text: str
    label: Optional[str] = None  # e.g. "Figure 1", "Table 2"
    target_kind: Literal["figure", "table"] = "figure"


class Table(BaseModel):
    id: str
    page: int
    bbox: BBox
    rows: list[list[str]] = Field(default_factory=list)
    caption_id: Optional[str] = None
    raw_text: str = ""

    @property
    def n_rows(self) -> int:
        return len(self.rows)

    @property
    def n_cols(self) -> int:
        return max((len(r) for r in self.rows), default=0)


class Figure(BaseModel):
    id: str
    page: int
    bbox: BBox
    image_path: Optional[str] = None
    caption_id: Optional[str] = None


class Page(BaseModel):
    number: int
    width: float
    height: float
    text_blocks: list[TextBlock] = Field(default_factory=list)
    tables: list[Table] = Field(default_factory=list)
    figures: list[Figure] = Field(default_factory=list)
    captions: list[Caption] = Field(default_factory=list)
    is_scanned: bool = False
    ocr_used: bool = False


class IngestedDocument(BaseModel):
    """A fully parsed document: ordered pages with typed layout elements."""

    doc_id: str
    source_path: str
    title: Optional[str] = None
    doi: Optional[str] = None
    year: Optional[int] = None
    authors: list[str] = Field(default_factory=list)
    pages: list[Page] = Field(default_factory=list)
    metadata: dict = Field(default_factory=dict)

    def iter_text_blocks(self) -> Iterator[TextBlock]:
        for p in self.pages:
            yield from p.text_blocks

    def iter_figures(self) -> Iterator[Figure]:
        for p in self.pages:
            yield from p.figures

    def iter_tables(self) -> Iterator[Table]:
        for p in self.pages:
            yield from p.tables

    def iter_captions(self) -> Iterator[Caption]:
        for p in self.pages:
            yield from p.captions

    def get_caption(self, caption_id: str) -> Optional[Caption]:
        for c in self.iter_captions():
            if c.id == caption_id:
                return c
        return None

    def get_page(self, number: int) -> Optional[Page]:
        for p in self.pages:
            if p.number == number:
                return p
        return None

    @property
    def full_text(self) -> str:
        return "\n".join(b.text for b in self.iter_text_blocks())
