# SPDX-License-Identifier: GPL-3.0-or-later
"""Structure recovery: table reconstruction and figure<->caption linking."""
from __future__ import annotations

__all__ = ["FigureCaptionLinker", "link_figures_to_captions", "LinkingResult", "recover_tables"]


def __getattr__(name: str):
    if name in ("FigureCaptionLinker", "link_figures_to_captions", "LinkingResult"):
        from litgraph.parse import figure_caption

        return getattr(figure_caption, name)
    if name in ("recover_tables",):
        from litgraph.parse import tables

        return getattr(tables, name)
    raise AttributeError(f"module 'litgraph.parse' has no attribute {name!r}")
