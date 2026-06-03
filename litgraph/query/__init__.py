# SPDX-License-Identifier: GPL-3.0-or-later
"""Natural-language querying over the knowledge graph, with provenance."""
from __future__ import annotations

__all__ = ["NL2CypherTranslator", "GraphQuery", "QueryEngine", "QueryResult", "Answer"]


def __getattr__(name: str):
    if name in ("NL2CypherTranslator", "GraphQuery"):
        from litgraph.query import nl2cypher

        return getattr(nl2cypher, name)
    if name in ("QueryEngine", "QueryResult"):
        from litgraph.query import engine

        return getattr(engine, name)
    if name in ("Answer",):
        from litgraph.query import traversals

        return getattr(traversals, name)
    raise AttributeError(f"module 'litgraph.query' has no attribute {name!r}")
