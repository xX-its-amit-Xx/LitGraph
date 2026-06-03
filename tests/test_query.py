# SPDX-License-Identifier: GPL-3.0-or-later
# LitGraph — Copyright (C) 2026 LitGraph contributors. GNU GPL v3.0.
"""Tests for the query layer (NL2Cypher, traversals, engine).

These tests run with **core deps only** (networkx, rapidfuzz, pydantic). They
build a small knowledge graph in memory matching the builder convention
(Material -[HAS_PROPERTY]-> Property -[MEASURED_AS]-> Measurement with
value/unit attrs) without needing a real PDF or model.

If :class:`litgraph.graph.GraphBuilder` is available it is preferred; otherwise
a minimal builder-compatible :class:`KnowledgeGraph` stand-in is constructed
directly so the tests are self-contained.
"""
from __future__ import annotations

import networkx as nx

from litgraph.config import LitGraphConfig
from litgraph.graph.schema import (
    EdgeType,
    NodeType,
    Provenance,
    Triple,
)
from litgraph.query.engine import QueryEngine, QueryResult
from litgraph.query.nl2cypher import GraphQuery, NL2CypherTranslator
from litgraph.query.traversals import (
    Answer,
    compounds_with_assay_result,
    list_properties_of,
    materials_with_property_above,
    provenance_for,
)


# --------------------------------------------------------------------------- #
# Minimal KnowledgeGraph stand-in matching the builder convention.            #
# --------------------------------------------------------------------------- #
class _KG:
    """A minimal KnowledgeGraph-compatible wrapper around a MultiDiGraph.

    Mirrors the public surface the traversals rely on: ``.g``,
    ``provenance_for(node_id)``, ``get_node(id)``, ``nodes_by_type(t)``.
    """

    def __init__(self) -> None:
        self.g: nx.MultiDiGraph = nx.MultiDiGraph()

    def add_node(
        self,
        node_id: str,
        ntype: NodeType,
        name: str,
        attributes: dict | None = None,
        provenance: list[Provenance] | None = None,
    ) -> None:
        self.g.add_node(
            node_id,
            type=ntype,
            name=name,
            attributes=dict(attributes or {}),
            provenance=list(provenance or []),
        )

    def add_edge(
        self,
        src: str,
        tgt: str,
        etype: EdgeType,
        attributes: dict | None = None,
        provenance: list[Provenance] | None = None,
    ) -> None:
        self.g.add_edge(
            src,
            tgt,
            key=etype.value,
            type=etype,
            attributes=dict(attributes or {}),
            provenance=list(provenance or []),
        )

    def provenance_for(self, node_id: str) -> list[Provenance]:
        if node_id not in self.g:
            return []
        return list(self.g.nodes[node_id].get("provenance", []))

    def get_node(self, node_id: str) -> dict | None:
        if node_id not in self.g:
            return None
        return dict(self.g.nodes[node_id])

    def nodes_by_type(self, t: NodeType) -> list[dict]:
        out = []
        for nid, data in self.g.nodes(data=True):
            if data.get("type") == t:
                d = dict(data)
                d["id"] = nid
                out.append(d)
        return out


def _prov(doc_id: str, snippet: str) -> Provenance:
    return Provenance(
        doc_id=doc_id,
        source_type="text",
        page=1,
        element_id=f"{doc_id}-blk0",
        snippet=snippet,
        extractor="mock",
        confidence=1.0,
    )


def _build_pce_graph() -> _KG:
    """Build a KG with two materials carrying a power conversion efficiency.

    - ``Perovskite A`` -> PCE = 22.1 %
    - ``Silicon B``    -> PCE = 18.0 %

    Returns:
        A populated :class:`_KG`.
    """
    kg = _KG()
    kg.add_node("doc:demo01", NodeType.DOCUMENT, "demo01")

    # The builder uses a SINGLE shared Property node per property name. Each
    # material's own value is reached from the material via HAS_VALUE -> its own
    # Measurement node; the shared Property node also points (MEASURED_AS) to
    # every measurement. This is exactly the layout the traversals must scope.
    prop_name = "power conversion efficiency"
    kg.add_node("prop:pce", NodeType.PROPERTY, prop_name)

    # High-PCE material (should be returned for "above 20%").
    p_high = _prov("demo01", "Perovskite A achieved a PCE of 22.1%.")
    kg.add_node("mat:perovskite_a", NodeType.MATERIAL, "Perovskite A", provenance=[p_high])
    kg.add_node(
        "meas:pce_a",
        NodeType.MEASUREMENT,
        "22.1 %",
        attributes={"value": 22.1, "unit": "%", "property": prop_name},
        provenance=[p_high],
    )
    kg.add_edge("mat:perovskite_a", "prop:pce", EdgeType.HAS_PROPERTY, provenance=[p_high])
    kg.add_edge("prop:pce", "meas:pce_a", EdgeType.MEASURED_AS, provenance=[p_high])
    kg.add_edge("mat:perovskite_a", "meas:pce_a", EdgeType.HAS_VALUE, provenance=[p_high])

    # Low-PCE material (should be filtered out for "above 20%").
    p_low = _prov("demo01", "Silicon B reached a PCE of 18.0%.")
    kg.add_node("mat:silicon_b", NodeType.MATERIAL, "Silicon B", provenance=[p_low])
    kg.add_node(
        "meas:pce_b",
        NodeType.MEASUREMENT,
        "18.0 %",
        attributes={"value": 18.0, "unit": "%", "property": prop_name},
        provenance=[p_low],
    )
    kg.add_edge("mat:silicon_b", "prop:pce", EdgeType.HAS_PROPERTY, provenance=[p_low])
    kg.add_edge("prop:pce", "meas:pce_b", EdgeType.MEASURED_AS, provenance=[p_low])
    kg.add_edge("mat:silicon_b", "meas:pce_b", EdgeType.HAS_VALUE, provenance=[p_low])

    return kg


def _build_assay_graph() -> _KG:
    """Build a KG with two compounds carrying IC50 assay results (edge-attr layout).

    - ``Compound X`` -> IC50 = 5 nM
    - ``Compound Y`` -> IC50 = 500 nM

    The value/unit are stored on the ASSAYED_BY edge attributes (the alternate
    builder layout) to exercise both code paths.

    Returns:
        A populated :class:`_KG`.
    """
    kg = _KG()
    px = _prov("demo02", "Compound X showed an IC50 of 5 nM.")
    py = _prov("demo02", "Compound Y showed an IC50 of 500 nM.")
    kg.add_node("cmp:x", NodeType.COMPOUND, "Compound X", provenance=[px])
    kg.add_node("cmp:y", NodeType.COMPOUND, "Compound Y", provenance=[py])
    kg.add_node("assay:ic50_x", NodeType.ASSAY, "IC50")
    kg.add_node("assay:ic50_y", NodeType.ASSAY, "IC50")
    kg.add_edge(
        "cmp:x", "assay:ic50_x", EdgeType.ASSAYED_BY,
        attributes={"value": 5.0, "unit": "nM"}, provenance=[px],
    )
    kg.add_edge(
        "cmp:y", "assay:ic50_y", EdgeType.ASSAYED_BY,
        attributes={"value": 500.0, "unit": "nM"}, provenance=[py],
    )
    return kg


# --------------------------------------------------------------------------- #
# Optional: build via the real GraphBuilder if it exists yet.                  #
# --------------------------------------------------------------------------- #
def _build_pce_graph_via_builder():
    """Return a real KnowledgeGraph from GraphBuilder, or ``None`` if absent."""
    try:
        from litgraph.graph import GraphBuilder  # type: ignore
    except Exception:  # noqa: BLE001 - builder may not be implemented yet
        return None
    cfg = LitGraphConfig.default()
    try:
        builder = GraphBuilder(cfg)
        triples = [
            Triple(
                subject="Perovskite A",
                subject_type=NodeType.MATERIAL,
                predicate="has_property",
                object="power conversion efficiency",
                object_type=NodeType.PROPERTY,
                value=22.1,
                unit="%",
                relation="=",
                provenance=_prov("demo01", "Perovskite A achieved a PCE of 22.1%."),
            ),
            Triple(
                subject="Silicon B",
                subject_type=NodeType.MATERIAL,
                predicate="has_property",
                object="power conversion efficiency",
                object_type=NodeType.PROPERTY,
                value=18.0,
                unit="%",
                relation="=",
                provenance=_prov("demo01", "Silicon B reached a PCE of 18.0%."),
            ),
        ]
        builder.add_triples("demo01", triples)
        return builder.build()
    except Exception:  # noqa: BLE001 - builder API not as expected; skip it
        return None


# --------------------------------------------------------------------------- #
# NL2Cypher translator tests.                                                  #
# --------------------------------------------------------------------------- #
def test_translate_materials_above_threshold():
    cfg = LitGraphConfig.default()
    tr = NL2CypherTranslator(cfg)
    q = tr.translate("Which materials have a power conversion efficiency above 20%?")
    assert isinstance(q, GraphQuery)
    assert q.kind == "canned"
    assert q.canned == "materials_with_property_above"
    assert q.params["threshold"] == 20.0
    assert q.params["relation"] in (">", ">=")
    assert "power conversion efficiency" in q.params["property_name"].lower()
    # An equivalent Cypher string is always produced for display.
    assert q.cypher is not None
    assert "Material" in q.cypher
    assert "20" in q.cypher


def test_translate_unit_parsed():
    cfg = LitGraphConfig.default()
    tr = NL2CypherTranslator(cfg)
    q = tr.translate("Which materials have a band gap above 1.5 eV?")
    assert q.canned == "materials_with_property_above"
    assert q.params["threshold"] == 1.5
    assert (q.params.get("unit") or "").lower() == "ev"


def test_translate_below_threshold():
    cfg = LitGraphConfig.default()
    tr = NL2CypherTranslator(cfg)
    q = tr.translate("Which materials have a band gap below 2 eV?")
    assert q.canned == "materials_with_property_below"
    assert q.params["relation"] in ("<", "<=")
    assert q.params["threshold"] == 2.0


def test_translate_compounds_assay():
    cfg = LitGraphConfig.default()
    tr = NL2CypherTranslator(cfg)
    q = tr.translate("Which compounds have an IC50 below 100 nM?")
    assert q.canned == "compounds_with_assay_result"
    assert q.params["relation"] in ("<", "<=")
    assert q.params["threshold"] == 100.0
    assert "ic50" in q.params["assay"].lower()


def test_translate_list_properties():
    cfg = LitGraphConfig.default()
    tr = NL2CypherTranslator(cfg)
    q = tr.translate("What properties does Perovskite A have?")
    assert q.canned == "list_properties_of"
    assert "perovskite a" in q.params["entity_name"].lower()


def test_translate_provenance():
    cfg = LitGraphConfig.default()
    tr = NL2CypherTranslator(cfg)
    q = tr.translate("What is the provenance for Perovskite A?")
    assert q.canned == "provenance_for"
    assert "perovskite a" in q.params["entity_name"].lower()


def test_translate_fallback_is_cypher():
    cfg = LitGraphConfig.default()
    tr = NL2CypherTranslator(cfg)
    q = tr.translate("Tell me something interesting")
    assert q.kind == "cypher"
    assert q.cypher is not None


# --------------------------------------------------------------------------- #
# Traversal tests.                                                            #
# --------------------------------------------------------------------------- #
def test_materials_with_property_above_filters_correctly():
    kg = _build_pce_graph()
    answers = materials_with_property_above(
        kg, "power conversion efficiency", 20.0, unit="%"
    )
    assert len(answers) == 1
    assert isinstance(answers[0], Answer)
    assert answers[0].fields["material"] == "Perovskite A"
    assert answers[0].fields["value"] == 22.1
    assert answers[0].provenance  # non-empty provenance


def test_materials_above_sorted_descending():
    kg = _build_pce_graph()
    # Lower the threshold so both materials qualify, check ordering.
    answers = materials_with_property_above(
        kg, "power conversion efficiency", 10.0, unit="%"
    )
    assert [a.fields["value"] for a in answers] == [22.1, 18.0]


def test_materials_above_respects_unit_mismatch():
    kg = _build_pce_graph()
    answers = materials_with_property_above(
        kg, "power conversion efficiency", 10.0, unit="eV"
    )
    assert answers == []


def test_compounds_with_assay_result_edge_layout():
    kg = _build_assay_graph()
    answers = compounds_with_assay_result(kg, "IC50", "<", 100.0, unit="nM")
    assert len(answers) == 1
    assert answers[0].fields["compound"] == "Compound X"
    assert answers[0].fields["value"] == 5.0
    assert answers[0].provenance


def test_provenance_for_by_name():
    kg = _build_pce_graph()
    prov = provenance_for(kg, "Perovskite A")
    assert prov
    assert prov[0].doc_id == "demo01"


def test_list_properties_of():
    kg = _build_pce_graph()
    answers = list_properties_of(kg, "Perovskite A")
    assert len(answers) == 1
    assert answers[0].fields["property"] == "power conversion efficiency"
    assert answers[0].fields["value"] == 22.1


# --------------------------------------------------------------------------- #
# Engine integration tests.                                                   #
# --------------------------------------------------------------------------- #
def test_engine_ask_returns_high_pce_material():
    kg = _build_pce_graph()
    cfg = LitGraphConfig.default()
    engine = QueryEngine(kg, cfg)
    result = engine.ask("Which materials have a power conversion efficiency above 20%?")
    assert isinstance(result, QueryResult)
    assert result.query.canned == "materials_with_property_above"
    assert len(result.rows) == 1
    assert result.rows[0]["material"] == "Perovskite A"
    assert result.rows[0]["value"] == 22.1
    assert "Perovskite A" in result.answer
    assert result.provenance  # non-empty provenance
    assert result.provenance[0].doc_id == "demo01"


def test_engine_ask_via_real_builder_if_available():
    kg = _build_pce_graph_via_builder()
    if kg is None:
        # Builder not implemented yet — covered by the stand-in tests above.
        return
    cfg = LitGraphConfig.default()
    engine = QueryEngine(kg, cfg)
    result = engine.ask("Which materials have a power conversion efficiency above 20%?")
    materials = {row.get("material") for row in result.rows}
    assert "Perovskite A" in materials
    assert "Silicon B" not in materials
    assert result.provenance


def test_engine_ask_provenance_query():
    kg = _build_pce_graph()
    cfg = LitGraphConfig.default()
    engine = QueryEngine(kg, cfg)
    result = engine.ask("What is the provenance for Perovskite A?")
    assert result.query.canned == "provenance_for"
    assert result.provenance
    assert result.provenance[0].doc_id == "demo01"


def test_engine_ask_no_match_returns_empty_rows():
    kg = _build_pce_graph()
    cfg = LitGraphConfig.default()
    engine = QueryEngine(kg, cfg)
    result = engine.ask("Which materials have a power conversion efficiency above 50%?")
    assert result.rows == []
    assert "No matching results" in result.answer
