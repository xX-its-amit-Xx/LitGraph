# SPDX-License-Identifier: GPL-3.0-or-later
"""Layout-aware ingestion: PDF -> structured page objects with bounding boxes.

Public data models live in :mod:`litgraph.ingest.types` (pydantic-only, safe to
import anywhere).  PDF parsing (:mod:`litgraph.ingest.pdf_ingest`) and OCR
(:mod:`litgraph.ingest.ocr`) import heavy libraries lazily.
"""
from __future__ import annotations

__all__ = [
    "BBox",
    "TextBlock",
    "Caption",
    "Table",
    "Figure",
    "Page",
    "IngestedDocument",
]


def __getattr__(name: str):
    if name in __all__:
        from litgraph.ingest import types

        return getattr(types, name)
    raise AttributeError(f"module 'litgraph.ingest' has no attribute {name!r}")
