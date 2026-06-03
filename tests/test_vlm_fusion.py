# SPDX-License-Identifier: GPL-3.0-or-later
# LitGraph — Copyright (C) 2026 LitGraph contributors. GNU GPL v3.0.
"""Unit tests for :mod:`litgraph.extract.vlm` and :mod:`litgraph.extract.fusion`.

Runs with core dependencies only; the mock VLM backend is deterministic and
needs no model or real PDF.  Fixtures are built in-memory.
"""
from __future__ import annotations

from litgraph.config import LitGraphConfig
from litgraph.extract.fusion import fuse, merged_provenance_for
from litgraph.extract.vlm import (
    MockVLMBackend,
    Qwen2VLBackend,
    VLMBackend,
    get_vlm_backend,
)
from litgraph.graph.schema import NodeType, Provenance, Triple
from litgraph.ingest.types import BBox, Table


# --------------------------------------------------------------------------- #
# Fixtures (self-contained)
# --------------------------------------------------------------------------- #


def _ic50_table() -> Table:
    """Build the canonical demo IC50 table."""
    return Table(
        id="demo01-p2-tbl0",
        page=2,
        bbox=BBox(x0=0, y0=0, x1=100, y1=50, page=2),
        rows=[["Compound", "IC50 (nM)"], ["3a", "45"], ["3b", "120"]],
        raw_text="Compound IC50 (nM) 3a 45 3b 120",
    )


def _make_triple(
    subject: str,
    subject_type: NodeType,
    obj: str,
    value: float | None,
    unit: str | None,
    *,
    source_type: str = "text",
    extractor: str = "regex",
    confidence: float = 1.0,
    snippet: str | None = None,
) -> Triple:
    """Build a canonical ``has_property`` triple for fusion tests."""
    return Triple(
        subject=subject,
        subject_type=subject_type,
        predicate="has_property",
        object=obj,
        object_type=NodeType.PROPERTY,
        value=value,
        unit=unit,
        relation="=",
        confidence=confidence,
        provenance=Provenance(
            doc_id="demo01",
            source_type=source_type,  # type: ignore[arg-type]
            extractor=extractor,
            confidence=confidence,
            snippet=snippet,
        ),
    )


# --------------------------------------------------------------------------- #
# VLM: figure understanding
# --------------------------------------------------------------------------- #


def test_understand_figure_extracts_ff_and_voc():
    """The demo caption yields fill-factor=0.79 and Voc=1.12 V triples."""
    backend = MockVLMBackend()
    caption = (
        "Figure 1. The MAPbI3 device shows a fill factor of 0.79 and an "
        "open-circuit voltage (Voc) of 1.12 V."
    )
    triples = backend.understand_figure(None, caption, context="[doc_id=demo01]")

    assert len(triples) == 2
    by_obj = {t.object: t for t in triples}
    assert set(by_obj) == {"fill factor", "open-circuit voltage"}

    ff = by_obj["fill factor"]
    assert ff.subject == "MAPbI3"
    assert ff.subject_type == NodeType.MATERIAL
    assert ff.value == 0.79
    assert ff.unit is None  # dimensionless; must not absorb the next clause word
    assert ff.relation == "="
    assert ff.predicate == "has_property"
    assert ff.object_type == NodeType.PROPERTY

    voc = by_obj["open-circuit voltage"]
    assert voc.subject == "MAPbI3"
    assert voc.value == 1.12
    assert voc.unit == "V"

    for t in triples:
        assert t.provenance.source_type == "vlm"
        assert t.provenance.extractor == "mock-vlm"
        assert t.provenance.doc_id == "demo01"


def test_understand_figure_pce_caption():
    """Caption with PCE abbreviation and percent unit parses to PCE triple."""
    backend = MockVLMBackend()
    caption = "Figure 2. The perovskite cell exhibits a power conversion efficiency (PCE) of 22.1%."
    triples = backend.understand_figure(None, caption, context="[doc_id=demo01]")

    assert len(triples) == 1
    t = triples[0]
    assert t.object == "power conversion efficiency"
    assert t.subject == "perovskite"
    assert t.subject_type == NodeType.MATERIAL
    assert t.value == 22.1
    assert t.unit == "%"


def test_understand_figure_estimated_at_phrasing():
    """The 'was estimated at' phrasing is recognised."""
    backend = MockVLMBackend()
    caption = "Figure 3. The band gap of MAPbI3 was estimated at 1.55 eV."
    triples = backend.understand_figure(None, caption, context="[doc_id=demo01]")

    assert len(triples) == 1
    t = triples[0]
    assert t.object == "band gap"
    assert t.value == 1.55
    assert t.unit == "eV"
    assert t.subject == "MAPbI3"


def test_understand_figure_deterministic():
    """Identical inputs yield identical outputs."""
    backend = MockVLMBackend()
    caption = "Figure 1. The MAPbI3 device shows a fill factor of 0.79."
    a = backend.understand_figure(None, caption, "[doc_id=demo01]")
    b = backend.understand_figure(None, caption, "[doc_id=demo01]")
    assert [t.model_dump() for t in a] == [t.model_dump() for t in b]


def test_understand_figure_subject_from_context():
    """When the caption omits the subject, it is taken from context."""
    backend = MockVLMBackend()
    caption = "Figure 4. The fill factor of 0.79 is shown."
    triples = backend.understand_figure(
        None, caption, context="The MAPbI3 film [doc_id=demo01]"
    )
    assert len(triples) == 1
    assert triples[0].subject == "MAPbI3"


def test_understand_figure_no_subject_returns_empty():
    """No material/compound anywhere -> no triples."""
    backend = MockVLMBackend()
    caption = "Figure 5. The fill factor of 0.79 was measured."
    triples = backend.understand_figure(None, caption, context="[doc_id=demo01]")
    assert triples == []


# --------------------------------------------------------------------------- #
# VLM: table understanding
# --------------------------------------------------------------------------- #


def test_understand_table_ic50():
    """The IC50 table yields 3a=45 nM and 3b=120 nM compound triples."""
    backend = MockVLMBackend()
    table = _ic50_table()
    triples = backend.understand_table(table, "Table 1. IC50 values.", "[doc_id=demo01]")

    assert len(triples) == 2
    by_subject = {t.subject: t for t in triples}
    assert set(by_subject) == {"3a", "3b"}

    a = by_subject["3a"]
    assert a.value == 45.0
    assert a.unit == "nM"
    assert a.object == "IC50"
    assert a.object_type == NodeType.PROPERTY
    assert a.subject_type == NodeType.COMPOUND
    assert a.predicate == "has_property"

    b = by_subject["3b"]
    assert b.value == 120.0
    assert b.unit == "nM"

    for t in triples:
        assert t.provenance.source_type == "table"
        assert t.provenance.extractor == "mock-vlm"
        assert t.provenance.element_id == "demo01-p2-tbl0"


def test_understand_table_empty_returns_empty():
    """A table without recognisable property columns yields nothing."""
    backend = MockVLMBackend()
    table = Table(
        id="t",
        page=1,
        bbox=BBox(x0=0, y0=0, x1=10, y1=10, page=1),
        rows=[["Name", "Notes"], ["3a", "stable"]],
    )
    assert backend.understand_table(table, "", "") == []


def test_understand_table_deterministic():
    """Repeated table extraction is stable."""
    backend = MockVLMBackend()
    table = _ic50_table()
    a = backend.understand_table(table, "", "[doc_id=demo01]")
    b = backend.understand_table(table, "", "[doc_id=demo01]")
    assert [t.model_dump() for t in a] == [t.model_dump() for t in b]


# --------------------------------------------------------------------------- #
# Backend dispatch
# --------------------------------------------------------------------------- #


def test_get_vlm_backend_mock():
    """Default config dispatches to the mock backend."""
    backend = get_vlm_backend(LitGraphConfig.default())
    assert isinstance(backend, MockVLMBackend)
    assert isinstance(backend, VLMBackend)


def test_get_vlm_backend_qwen_is_lazy():
    """Selecting the qwen backend constructs without importing torch."""
    cfg = LitGraphConfig.default()
    cfg.vlm.backend = "qwen2-vl"
    backend = get_vlm_backend(cfg)
    assert isinstance(backend, Qwen2VLBackend)


def test_get_vlm_backend_unknown_raises():
    """An unrecognised backend name is rejected."""
    cfg = LitGraphConfig.default()
    cfg.vlm.backend = "mock"
    # Bypass the pydantic Literal validation by mutating the attribute directly.
    object.__setattr__(cfg.vlm, "backend", "nope")
    import pytest

    with pytest.raises(ValueError):
        get_vlm_backend(cfg)


# --------------------------------------------------------------------------- #
# Fusion
# --------------------------------------------------------------------------- #


def test_fuse_collapses_duplicates_and_merges_provenance():
    """fuse([t],[t]) collapses identical facts to one and merges provenance."""
    t = _make_triple(
        "MAPbI3", NodeType.MATERIAL, "power conversion efficiency", 22.1, "%"
    )
    fused = fuse([t], [t], LitGraphConfig.default())
    assert len(fused) == 1
    assert fused[0].value == 22.1
    assert fused[0].provenance is not None


def test_fuse_distinct_sources_named_in_provenance():
    """Two modalities reporting the same fact collapse, naming both sources."""
    text_t = _make_triple(
        "MAPbI3",
        NodeType.MATERIAL,
        "power conversion efficiency",
        22.1,
        "%",
        source_type="text",
        extractor="regex",
        snippet="body says 22.1%",
    )
    vlm_t = _make_triple(
        "MAPbI3",
        NodeType.MATERIAL,
        "power conversion efficiency",
        22.1,
        "%",
        source_type="vlm",
        extractor="mock-vlm",
        snippet="caption says 22.1%",
    )
    fused = fuse([text_t], [vlm_t], LitGraphConfig.default())
    assert len(fused) == 1
    prov = fused[0].provenance
    assert "regex" in (prov.extractor or "")
    assert "mock-vlm" in (prov.extractor or "")

    merged = merged_provenance_for([text_t, vlm_t])
    assert len(merged) == 2


def test_fuse_keeps_higher_confidence():
    """On collision the higher-confidence triple wins."""
    low = _make_triple(
        "3a", NodeType.COMPOUND, "IC50", 45.0, "nM", confidence=0.6, extractor="text"
    )
    high = _make_triple(
        "3a", NodeType.COMPOUND, "IC50", 45.0, "nM", confidence=0.95, extractor="vlm"
    )
    fused = fuse([low], [high], LitGraphConfig.default())
    assert len(fused) == 1
    assert fused[0].confidence == 0.95


def test_fuse_prefers_numeric_value():
    """A duplicate with a numeric value supplies the value when one side lacks it."""
    no_value = _make_triple("3a", NodeType.COMPOUND, "IC50", None, None, confidence=0.8)
    with_value = _make_triple(
        "3a", NodeType.COMPOUND, "IC50", 45.0, None, confidence=0.8
    )
    fused = fuse([no_value], [with_value], LitGraphConfig.default())
    assert len(fused) == 1
    assert fused[0].value == 45.0


def test_fuse_preserves_distinct_facts_and_order():
    """Distinct facts are all kept in first-seen order (text before vlm)."""
    ff = _make_triple("MAPbI3", NodeType.MATERIAL, "fill factor", 0.79, None)
    voc = _make_triple(
        "MAPbI3", NodeType.MATERIAL, "open-circuit voltage", 1.12, "V"
    )
    pce = _make_triple(
        "perovskite", NodeType.MATERIAL, "power conversion efficiency", 22.1, "%"
    )
    fused = fuse([ff], [voc, pce], LitGraphConfig.default())
    assert len(fused) == 3
    assert [t.object for t in fused] == [
        "fill factor",
        "open-circuit voltage",
        "power conversion efficiency",
    ]


def test_fuse_empty_inputs():
    """Empty inputs produce an empty result."""
    assert fuse([], [], LitGraphConfig.default()) == []


# --------------------------------------------------------------------------- #
# End-to-end: VLM output flows through fusion (multimodal recall)
# --------------------------------------------------------------------------- #


def test_vlm_then_fuse_roundtrip():
    """VLM table triples survive fusion with no text duplicates."""
    backend = MockVLMBackend()
    vlm_triples = backend.understand_table(
        _ic50_table(), "Table 1.", "[doc_id=demo01]"
    )
    fused = fuse([], vlm_triples, LitGraphConfig.default())
    assert len(fused) == 2
    assert {t.subject for t in fused} == {"3a", "3b"}
