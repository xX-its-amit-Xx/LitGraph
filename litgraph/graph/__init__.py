# SPDX-License-Identifier: GPL-3.0-or-later
"""Knowledge-graph schema, entity resolution, and builders (networkx + Neo4j)."""
from __future__ import annotations

__all__ = [
    "NodeType",
    "EdgeType",
    "Node",
    "Edge",
    "Triple",
    "Provenance",
    "GraphStats",
    "EntityResolver",
    "GraphBuilder",
    "KnowledgeGraph",
    "to_cypher_script",
    "Neo4jExporter",
]


def __getattr__(name: str):
    _schema = {"NodeType", "EdgeType", "Node", "Edge", "Triple", "Provenance", "GraphStats"}
    if name in _schema:
        from litgraph.graph import schema

        return getattr(schema, name)
    if name in ("EntityResolver", "ResolutionResult"):
        from litgraph.graph import resolve

        return getattr(resolve, name)
    if name in ("GraphBuilder", "KnowledgeGraph"):
        from litgraph.graph import builder

        return getattr(builder, name)
    if name in ("to_cypher_script", "Neo4jExporter"):
        from litgraph.graph import neo4j_adapter

        return getattr(neo4j_adapter, name)
    raise AttributeError(f"module 'litgraph.graph' has no attribute {name!r}")
