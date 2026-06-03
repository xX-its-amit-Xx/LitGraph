# LitGraph — multimodal scientific-PDF -> knowledge-graph pipeline.
# Copyright (C) 2026  LitGraph contributors.
# SPDX-License-Identifier: GPL-3.0-or-later
# This program is free software under the GNU GPL v3.0; see the LICENSE file.
"""LitGraph: ingest scientific PDFs and build a queryable knowledge graph.

Importing the top-level package is intentionally cheap: it pulls in **no** heavy
dependencies (torch, transformers, rdkit, pymupdf, ...).  Those are imported
lazily inside the functions that need them, so ``import litgraph`` works in a
minimal environment with only ``pydantic`` installed.
"""
from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__", "load_config", "LitGraphConfig"]


def __getattr__(name: str):  # PEP 562 lazy attribute access
    if name in ("load_config", "LitGraphConfig"):
        from litgraph import config

        return getattr(config, name)
    raise AttributeError(f"module 'litgraph' has no attribute {name!r}")
