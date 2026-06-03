# SPDX-License-Identifier: GPL-3.0-or-later
# LitGraph — Copyright (C) 2026 LitGraph contributors. GNU GPL v3.0.
"""Neo4j export: an offline Cypher-script generator and a live exporter.

:func:`to_cypher_script` renders a :class:`~litgraph.graph.builder.KnowledgeGraph`
as a sequence of ``MERGE`` statements that can be pasted into the Neo4j Browser
with no Python driver installed. :class:`Neo4jExporter` writes the same graph to
a running database; it imports the ``neo4j`` driver lazily so this module always
imports with only the core dependencies present.
"""
from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING, Any

from litgraph.config import LitGraphConfig, get_logger
from litgraph.graph.schema import Provenance

if TYPE_CHECKING:  # pragma: no cover - typing only, no runtime import
    from litgraph.graph.builder import KnowledgeGraph

logger = get_logger(__name__)


def _escape(value: str) -> str:
    r"""Escape a string for embedding inside a single-quoted Cypher literal.

    Backslashes and single quotes are escaped; control characters that would
    break a one-line statement are turned into escape sequences.

    Args:
        value: The raw string.

    Returns:
        The escaped string (without surrounding quotes).
    """
    out = value.replace("\\", "\\\\").replace("'", "\\'")
    out = out.replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t")
    return out


def _cypher_literal(value: Any) -> str:
    """Render a Python value as a Cypher literal.

    Args:
        value: A scalar (``str``/``int``/``float``/``bool``/``None``) or a
            container (rendered as a JSON string literal).

    Returns:
        The Cypher literal text.
    """
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        # NaN/Inf are not valid Cypher literals — emit null instead.
        if isinstance(value, float) and not math.isfinite(value):
            return "null"
        return repr(value)
    if isinstance(value, str):
        return f"'{_escape(value)}'"
    # Fallback: serialize complex values as a JSON string literal.
    return f"'{_escape(json.dumps(value, ensure_ascii=True))}'"


def _provenance_to_json(provs: list) -> str:
    """Serialize a provenance list to a compact JSON string.

    Args:
        provs: A list of :class:`Provenance` objects and/or dicts.

    Returns:
        A JSON array string.
    """
    items: list[dict] = []
    for p in provs:
        if isinstance(p, Provenance):
            items.append(p.model_dump(mode="json"))
        elif isinstance(p, dict):
            items.append(p)
        else:  # pragma: no cover - defensive
            items.append(Provenance.model_validate(p).model_dump(mode="json"))
    return json.dumps(items, ensure_ascii=True)


def to_cypher_script(kg: "KnowledgeGraph") -> str:
    """Render ``kg`` as a Cypher ``MERGE`` script.

    Each node becomes ``MERGE (n:Label {id: '...'}) SET n += {...}`` where the
    label is the :class:`NodeType` value. Each edge becomes a ``MATCH`` of its
    endpoints followed by a ``MERGE`` of the relationship. ``attributes`` and
    ``provenance`` are flattened/serialized to scalar properties so the script
    is valid standalone Cypher.

    Args:
        kg: The knowledge graph to export.

    Returns:
        A newline-joined Cypher script string (always contains ``MERGE``).
    """
    lines: list[str] = [
        "// LitGraph knowledge-graph export (Cypher).",
        "// Paste into the Neo4j Browser or run with cypher-shell.",
    ]

    # --- nodes ---
    for node_id, data in sorted(kg.g.nodes(data=True), key=lambda kv: kv[0]):
        label = _node_label(str(data.get("type", "")))
        props: dict[str, Any] = {
            "name": data.get("name", ""),
            "aliases": json.dumps(list(data.get("aliases", [])), ensure_ascii=True),
            "node_type": str(data.get("type", "")),
        }
        for k, v in dict(data.get("attributes", {})).items():
            props[f"attr_{k}"] = v
        props["provenance"] = _provenance_to_json(data.get("provenance", []))
        set_clause = ", ".join(
            f"n.{_safe_key(k)} = {_cypher_literal(v)}" for k, v in props.items()
        )
        lines.append(f"MERGE (n:{label} {{id: {_cypher_literal(node_id)}}})")
        if set_clause:
            lines.append(f"  SET {set_clause};")
        else:  # pragma: no cover - nodes always have props here
            lines[-1] = lines[-1] + ";"

    # --- edges ---
    for src, dst, key, data in sorted(
        kg.g.edges(keys=True, data=True), key=lambda e: (e[0], e[1], str(e[2]))
    ):
        rel = _rel_type(str(data.get("type", "RELATED_TO")))
        edge_props: dict[str, Any] = {
            "id": data.get("id", str(key)),
            "edge_type": str(data.get("type", "")),
        }
        for k, v in dict(data.get("attributes", {})).items():
            edge_props[f"attr_{k}"] = v
        edge_props["provenance"] = _provenance_to_json(data.get("provenance", []))
        set_clause = ", ".join(
            f"r.{_safe_key(k)} = {_cypher_literal(v)}" for k, v in edge_props.items()
        )
        lines.append(
            f"MATCH (a {{id: {_cypher_literal(src)}}}), (b {{id: {_cypher_literal(dst)}}})"
        )
        lines.append(
            f"  MERGE (a)-[r:{rel} {{id: {_cypher_literal(edge_props['id'])}}}]->(b)"
        )
        lines.append(f"  SET {set_clause};")

    return "\n".join(lines) + "\n"


def _node_label(type_value: str) -> str:
    """Return a valid Neo4j label for a node type value.

    Args:
        type_value: The :class:`NodeType` value string (e.g. ``"Material"``).

    Returns:
        A sanitized label, defaulting to ``"Entity"`` when empty/unknown.
    """
    label = "".join(ch for ch in type_value if ch.isalnum() or ch == "_")
    return label or "Entity"


def _rel_type(type_value: str) -> str:
    """Return a valid Neo4j relationship type for an edge type value.

    Args:
        type_value: The :class:`EdgeType` value string (e.g. ``"HAS_PROPERTY"``).

    Returns:
        A sanitized, upper-cased relationship type, defaulting to
        ``"RELATED_TO"``.
    """
    rel = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in type_value).upper()
    return rel or "RELATED_TO"


def _safe_key(key: str) -> str:
    """Sanitize a property key for use unquoted in Cypher.

    Args:
        key: The raw property name.

    Returns:
        An identifier-safe key; leading non-letters are prefixed with ``p_``.
    """
    safe = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in str(key))
    if not safe:
        return "prop"
    if not (safe[0].isalpha() or safe[0] == "_"):
        safe = f"p_{safe}"
    return safe


class Neo4jExporter:
    """Export a :class:`KnowledgeGraph` to a live Neo4j database.

    The ``neo4j`` driver is imported lazily, so constructing the exporter and
    importing this module never requires the driver to be installed.
    """

    def __init__(self, config: LitGraphConfig) -> None:
        """Initialize the exporter (does not yet open a connection).

        Args:
            config: Global configuration; ``config.graph`` supplies the URI,
                credentials and database name.
        """
        self.config = config
        self._driver = None

    def _get_driver(self):
        """Return a connected Neo4j driver, creating it on first use.

        Returns:
            The ``neo4j`` driver instance.

        Raises:
            ImportError: If the ``neo4j`` package is not installed.
        """
        if self._driver is not None:
            return self._driver
        try:
            from neo4j import GraphDatabase
        except ImportError as exc:  # pragma: no cover - exercised only without neo4j
            raise ImportError(
                "Neo4j export needs `pip install litgraph[neo4j]`"
            ) from exc
        gc = self.config.graph
        self._driver = GraphDatabase.driver(
            gc.neo4j_uri, auth=(gc.neo4j_user, gc.neo4j_password)
        )
        return self._driver

    def export(self, kg: "KnowledgeGraph") -> None:
        """Write all nodes and edges of ``kg`` to the database in one transaction.

        Args:
            kg: The knowledge graph to export.

        Raises:
            ImportError: If the ``neo4j`` package is not installed.
        """
        driver = self._get_driver()
        nodes = [
            {
                "id": node_id,
                "label": _node_label(str(data.get("type", ""))),
                "props": self._node_props(data),
            }
            for node_id, data in kg.g.nodes(data=True)
        ]
        edges = [
            {
                "src": src,
                "dst": dst,
                "rel": _rel_type(str(data.get("type", "RELATED_TO"))),
                "props": self._edge_props(key, data),
            }
            for src, dst, key, data in kg.g.edges(keys=True, data=True)
        ]
        with driver.session(database=self.config.graph.neo4j_database) as session:
            session.execute_write(self._write_tx, nodes, edges)
        logger.info("Exported %d nodes and %d edges to Neo4j", len(nodes), len(edges))

    @staticmethod
    def _node_props(data: dict) -> dict:
        """Flatten a node data dict to scalar Neo4j properties.

        Args:
            data: The in-memory node data dict.

        Returns:
            A dict of Neo4j-safe scalar properties.
        """
        props: dict[str, Any] = {
            "name": data.get("name", ""),
            "node_type": str(data.get("type", "")),
            "aliases": json.dumps(list(data.get("aliases", [])), ensure_ascii=True),
            "provenance": _provenance_to_json(data.get("provenance", [])),
        }
        for k, v in dict(data.get("attributes", {})).items():
            props[_safe_key(f"attr_{k}")] = v if _is_scalar(v) else json.dumps(
                v, ensure_ascii=True
            )
        return props

    @staticmethod
    def _edge_props(key: Any, data: dict) -> dict:
        """Flatten an edge data dict to scalar Neo4j properties.

        Args:
            key: The multigraph edge key.
            data: The in-memory edge data dict.

        Returns:
            A dict of Neo4j-safe scalar properties.
        """
        props: dict[str, Any] = {
            "id": data.get("id", str(key)),
            "edge_type": str(data.get("type", "")),
            "provenance": _provenance_to_json(data.get("provenance", [])),
        }
        for k, v in dict(data.get("attributes", {})).items():
            props[_safe_key(f"attr_{k}")] = v if _is_scalar(v) else json.dumps(
                v, ensure_ascii=True
            )
        return props

    @staticmethod
    def _write_tx(tx, nodes: list[dict], edges: list[dict]) -> None:
        """Transaction function that MERGEs all nodes then all edges.

        Args:
            tx: The Neo4j managed transaction.
            nodes: Node specs (``id``, ``label``, ``props``).
            edges: Edge specs (``src``, ``dst``, ``rel``, ``props``).
        """
        for node in nodes:
            tx.run(
                f"MERGE (n:{node['label']} {{id: $id}}) SET n += $props",
                id=node["id"],
                props=node["props"],
            )
        for edge in edges:
            tx.run(
                "MATCH (a {id: $src}), (b {id: $dst}) "
                f"MERGE (a)-[r:{edge['rel']} {{id: $rid}}]->(b) SET r += $props",
                src=edge["src"],
                dst=edge["dst"],
                rid=edge["props"]["id"],
                props=edge["props"],
            )

    def close(self) -> None:
        """Close the underlying driver connection if one was opened."""
        if self._driver is not None:
            self._driver.close()
            self._driver = None


def _is_scalar(value: Any) -> bool:
    """Return whether ``value`` is a Neo4j-storable scalar.

    Args:
        value: Any Python value.

    Returns:
        ``True`` for ``None``/``bool``/``int``/``float``/``str``.
    """
    return value is None or isinstance(value, (bool, int, float, str))
