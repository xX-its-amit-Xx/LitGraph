# SPDX-License-Identifier: GPL-3.0-or-later
# LitGraph — Copyright (C) 2026 LitGraph contributors. GNU GPL v3.0.
"""Unit tests for the graph layer: resolve, builder, and neo4j_adapter.

These tests run with only the core dependencies installed (no real PDFs, models
or database). They build small in-memory :class:`Triple` and :class:`Node`
fixtures and assert deterministic graph behavior.
"""
from __future__ import annotations

from pathlib import Path

from litgraph.config import LitGraphConfig
from litgraph.graph.builder import GraphBuilder, KnowledgeGraph
from litgraph.graph.neo4j_adapter import to_cypher_script
from litgraph.graph.resolve import EntityResolver, ResolutionResult
from litgraph.graph.schema import (
    EdgeType,
    Node,
    NodeType,
    Provenance,
    Triple,
)


# --------------------------------------------------------------------- helpers
def _prov(doc_id: str, element_id: str, snippet: str) -> Provenance:
    """Build a deterministic text-source provenance record."""
    return Provenance(
        doc_id=doc_id,
        source_type="text",
        page=1,
        element_id=element_id,
        snippet=snippet,
        extractor="test",
        confidence=1.0,
    )


def _triple(
    subject: str,
    obj: str,
    *,
    value: float | None = None,
    unit: str | None = None,
    relation: str | None = None,
    doc_id: str = "d1",
    element_id: str = "b0",
    subject_type: NodeType = NodeType.MATERIAL,
    object_type: NodeType = NodeType.PROPERTY,
) -> Triple:
    """Build a quantitative property triple for tests."""
    return Triple(
        subject=subject,
        subject_type=subject_type,
        predicate="has_property",
        object=obj,
        object_type=object_type,
        value=value,
        unit=unit,
        relation=relation,
        confidence=1.0,
        provenance=_prov(doc_id, element_id, f"{subject} {obj} {value}{unit or ''}"),
    )


def _sample_triples() -> list[Triple]:
    """Three in-memory triples for document ``d1``."""
    return [
        _triple("MAPbI3", "power conversion efficiency", value=22.1, unit="%", relation="="),
        _triple("MAPbI3", "band gap", value=1.6, unit="eV", relation="="),
        _triple(
            "TiO2",
            "X-ray diffraction",
            subject_type=NodeType.MATERIAL,
            object_type=NodeType.METHOD,
        ),
    ]


# ------------------------------------------------------------------- resolver
def test_resolver_groups_by_canonical_key() -> None:
    """Nodes with identical canonical keys collapse to one canonical node."""
    config = LitGraphConfig.default()
    resolver = EntityResolver(config)
    nodes = [
        Node(id="n1", type=NodeType.MATERIAL, name="MAPbI3", provenance=[_prov("d1", "b0", "a")]),
        Node(id="n2", type=NodeType.MATERIAL, name="mapbi3", provenance=[_prov("d2", "b1", "b")]),
        Node(id="n3", type=NodeType.PROPERTY, name="band gap"),
    ]
    result = resolver.resolve(nodes)
    assert isinstance(result, ResolutionResult)
    # MAPbI3 / mapbi3 share a normalized key -> one node; band gap separate.
    materials = [n for n in result.merged_nodes if n.type == NodeType.MATERIAL]
    assert len(materials) == 1
    assert result.id_map["n1"] == result.id_map["n2"]
    # Merged provenance from both members.
    assert len(materials[0].provenance) == 2


def test_resolver_fuzzy_synonym_merge() -> None:
    """A permissive fuzzy threshold merges near-identical spellings."""
    config = LitGraphConfig.default()
    # token_sort_ratio("mapbi3", "mapbi 3") ~= 77, so a 70 threshold permits the
    # merge while still rejecting genuinely different materials (see below).
    config.graph.fuzzy_threshold = 70  # permissive
    resolver = EntityResolver(config)
    nodes = [
        Node(id="a", type=NodeType.MATERIAL, name="MAPbI3"),
        Node(id="b", type=NodeType.MATERIAL, name="mapbi 3"),
    ]
    result = resolver.resolve(nodes)
    materials = [n for n in result.merged_nodes if n.type == NodeType.MATERIAL]
    assert len(materials) == 1, "fuzzy threshold should collapse MAPbI3 and 'mapbi 3'"
    assert result.id_map["a"] == result.id_map["b"]


def test_resolver_high_threshold_keeps_distinct() -> None:
    """A strict threshold keeps genuinely different names apart."""
    config = LitGraphConfig.default()
    config.graph.fuzzy_threshold = 99
    resolver = EntityResolver(config)
    nodes = [
        Node(id="a", type=NodeType.MATERIAL, name="MAPbI3"),
        Node(id="b", type=NodeType.MATERIAL, name="CsPbBr3"),
    ]
    result = resolver.resolve(nodes)
    materials = [n for n in result.merged_nodes if n.type == NodeType.MATERIAL]
    assert len(materials) == 2


# -------------------------------------------------------------------- builder
def test_builder_build_counts_and_document() -> None:
    """Building 3 triples yields the expected nodes/edges and a Document."""
    config = LitGraphConfig.default()
    builder = GraphBuilder(config)
    builder.add_triples("d1", _sample_triples())
    kg = builder.build()

    # Nodes: 1 Document, 2 Materials (MAPbI3, TiO2), 3 objects (PCE, band gap,
    # XRD method), 2 Measurements (PCE value, band gap value). XRD has no value.
    stats = kg.stats()
    assert stats.n_documents == 1
    assert stats.nodes_by_type.get(NodeType.DOCUMENT.value) == 1
    assert stats.nodes_by_type.get(NodeType.MATERIAL.value) == 2
    assert stats.nodes_by_type.get(NodeType.PROPERTY.value) == 2
    assert stats.nodes_by_type.get(NodeType.METHOD.value) == 1
    assert stats.nodes_by_type.get(NodeType.MEASUREMENT.value) == 2
    assert stats.n_nodes == 8

    # n_nodes/n_edges in stats agree with the underlying graph.
    assert stats.n_nodes == kg.g.number_of_nodes()
    assert stats.n_edges == kg.g.number_of_edges()

    # A Document node exists and has REPORTED_IN edges pointing at it.
    docs = kg.nodes_by_type(NodeType.DOCUMENT)
    assert len(docs) == 1
    doc_id = docs[0]["id"]
    reported_in = [
        (u, v)
        for u, v, data in kg.g.edges(data=True)
        if data.get("type") == EdgeType.REPORTED_IN.value and v == doc_id
    ]
    # Two materials + two measurements each report into the document.
    assert len(reported_in) >= 3
    assert all(v == doc_id for _, v in reported_in)


def test_builder_edge_types_present() -> None:
    """Typed edges (HAS_PROPERTY, USES_METHOD, MEASURED_AS) are created."""
    config = LitGraphConfig.default()
    builder = GraphBuilder(config)
    builder.add_triples("d1", _sample_triples())
    kg = builder.build()
    edge_types = {data["type"] for _, _, data in kg.g.edges(data=True)}
    assert EdgeType.HAS_PROPERTY.value in edge_types
    assert EdgeType.USES_METHOD.value in edge_types
    assert EdgeType.MEASURED_AS.value in edge_types
    assert EdgeType.REPORTED_IN.value in edge_types


def test_builder_synonym_merge_collapses_subjects() -> None:
    """Two triples whose subjects are fuzzy synonyms share one subject node."""
    config = LitGraphConfig.default()
    config.graph.fuzzy_threshold = 70
    builder = GraphBuilder(config)
    builder.add_triples(
        "d1",
        [
            _triple("MAPbI3", "power conversion efficiency", value=22.1, unit="%"),
            _triple("mapbi 3", "band gap", value=1.6, unit="eV", element_id="b1"),
        ],
    )
    kg = builder.build()
    materials = kg.nodes_by_type(NodeType.MATERIAL)
    assert len(materials) == 1, "fuzzy-equivalent subjects must collapse to one node"


def test_builder_provenance_for_node() -> None:
    """provenance_for returns Provenance objects for a built node."""
    config = LitGraphConfig.default()
    builder = GraphBuilder(config)
    builder.add_triples("d1", _sample_triples())
    kg = builder.build()
    materials = kg.nodes_by_type(NodeType.MATERIAL)
    node_id = materials[0]["id"]
    provs = kg.provenance_for(node_id)
    assert provs
    assert all(isinstance(p, Provenance) for p in provs)


def test_builder_neighbors_and_get_node() -> None:
    """get_node and neighbors expose graph structure for a subject node."""
    config = LitGraphConfig.default()
    builder = GraphBuilder(config)
    builder.add_triples("d1", _sample_triples())
    kg = builder.build()
    mapbi3 = next(n for n in kg.nodes_by_type(NodeType.MATERIAL) if "MAPbI3" in n["name"])
    assert kg.get_node(mapbi3["id"])["name"] == "MAPbI3"
    assert kg.get_node("does-not-exist") is None
    # MAPbI3 connects to its properties, measurements, and the document.
    assert len(kg.neighbors(mapbi3["id"])) >= 3
    assert kg.neighbors("does-not-exist") == []


# ------------------------------------------------------------- graphml round-trip
def test_graphml_round_trip(tmp_path: Path) -> None:
    """to_graphml then from_graphml preserves node/edge counts and provenance."""
    config = LitGraphConfig.default()
    builder = GraphBuilder(config)
    builder.add_triples("d1", _sample_triples())
    kg = builder.build()

    out = tmp_path / "graph.graphml"
    kg.to_graphml(str(out))
    assert out.exists()

    restored = KnowledgeGraph.from_graphml(str(out))
    assert restored.g.number_of_nodes() == kg.g.number_of_nodes()
    assert restored.g.number_of_edges() == kg.g.number_of_edges()

    # Stats survive the round-trip.
    assert restored.stats().nodes_by_type == kg.stats().nodes_by_type

    # Provenance is restored as Provenance objects with intact fields.
    materials = restored.nodes_by_type(NodeType.MATERIAL)
    node_id = materials[0]["id"]
    provs = restored.provenance_for(node_id)
    assert provs
    assert all(isinstance(p, Provenance) for p in provs)
    assert provs[0].doc_id == "d1"


# ------------------------------------------------------------------ cypher script
def test_to_cypher_script_contains_merge() -> None:
    """The exported Cypher script contains MERGE statements and node labels."""
    config = LitGraphConfig.default()
    builder = GraphBuilder(config)
    builder.add_triples("d1", _sample_triples())
    kg = builder.build()

    script = to_cypher_script(kg)
    assert "MERGE" in script
    # Node labels match NodeType values.
    assert f":{NodeType.MATERIAL.value}" in script
    assert f":{NodeType.DOCUMENT.value}" in script
    # Relationship type appears.
    assert EdgeType.HAS_PROPERTY.value in script
    # Single quotes inside names are escaped (none here, but ensure no crash and
    # that the document id literal is present).
    assert "'d1'" in script


def test_to_cypher_script_escapes_quotes() -> None:
    """Single quotes in names are escaped so the Cypher stays valid."""
    config = LitGraphConfig.default()
    builder = GraphBuilder(config)
    builder.add_triples(
        "d1",
        [
            _triple("O'Brien's alloy", "hardness", value=5.0, unit="GPa"),
        ],
    )
    kg = builder.build()
    script = to_cypher_script(kg)
    assert "MERGE" in script
    # The raw apostrophe must be backslash-escaped, not left bare.
    assert "O\\'Brien\\'s alloy" in script
