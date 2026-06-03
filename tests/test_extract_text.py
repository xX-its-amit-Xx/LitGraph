# SPDX-License-Identifier: GPL-3.0-or-later
# LitGraph — Copyright (C) 2026 LitGraph contributors. GNU GPL v3.0.
"""Unit tests for text-stage extraction: SciNER + relation extraction.

These tests run with core dependencies only (mock NER backend, pure-stdlib
measurement parsing) and are fully deterministic.  They build small in-memory
:class:`~litgraph.ingest.types.TextBlock` fixtures rather than parsing real PDFs.
"""
from __future__ import annotations

from litgraph.config import LitGraphConfig
from litgraph.extract.ner import Entity, SciNER
from litgraph.extract.relations import extract_relations
from litgraph.graph.schema import NodeType
from litgraph.ingest.types import BBox, TextBlock


def _config() -> LitGraphConfig:
    """Return a default (mock-backend) configuration."""
    return LitGraphConfig.default()


def _block(text: str, block_id: str = "demo01-p1-blk0", page: int = 1) -> TextBlock:
    """Build a minimal in-memory text block fixture."""
    return TextBlock(
        id=block_id,
        page=page,
        bbox=BBox(x0=0.0, y0=0.0, x1=400.0, y1=20.0, page=page),
        text=text,
        kind="paragraph",
        order=0,
    )


# ---------------------------------------------------------------------------
# SciNER
# ---------------------------------------------------------------------------
def test_sciner_finds_material_and_property() -> None:
    """SciNER tags MAPbI3 as MATERIAL and PCE as the canonical PROPERTY."""
    ner = SciNER(_config())
    text = "The perovskite MAPbI3 exhibits a power conversion efficiency (PCE) of 22.1%."
    ents = ner.extract(text)

    by_label: dict[str, list[Entity]] = {}
    for e in ents:
        by_label.setdefault(e.label, []).append(e)

    materials = {e.text for e in by_label.get("MATERIAL", [])}
    properties = {e.text for e in by_label.get("PROPERTY", [])}

    assert "MAPbI3" in materials
    assert "perovskite" in materials
    # Both the full phrase and the "PCE" abbreviation canonicalize to the same name.
    assert "power conversion efficiency" in properties


def test_sciner_abbreviation_canonicalizes() -> None:
    """A bare 'PCE' abbreviation resolves to the canonical property name."""
    ner = SciNER(_config())
    ents = ner.extract("The PCE reached 20%.")
    props = [e for e in ents if e.label == "PROPERTY"]
    assert any(e.text == "power conversion efficiency" for e in props)
    # The literal matched substring is preserved separately.
    pce = next(e for e in props if e.text == "power conversion efficiency")
    assert pce.span_text == "PCE"


def test_sciner_offsets_are_correct() -> None:
    """Entity offsets index back into the original text."""
    ner = SciNER(_config())
    text = "MAPbI3 is a perovskite."
    ents = ner.extract(text)
    mapbi3 = next(e for e in ents if e.text == "MAPbI3")
    assert text[mapbi3.start : mapbi3.end] == "MAPbI3"


def test_sciner_no_overlapping_entities() -> None:
    """Overlapping gazetteer hits are resolved to non-overlapping spans."""
    ner = SciNER(_config())
    text = "power conversion efficiency band gap IC50 EGFR DFT"
    ents = ner.extract(text)
    spans = sorted((e.start, e.end) for e in ents)
    for (s1, e1), (s2, e2) in zip(spans, spans[1:]):
        assert e1 <= s2  # no overlap


def test_sciner_empty_text() -> None:
    """Empty input yields no entities."""
    assert SciNER(_config()).extract("") == []


def test_sciner_compound_and_assay() -> None:
    """Compound labels (3a/3b) and the EGFR assay are recognized."""
    ner = SciNER(_config())
    ents = ner.extract("Compound 3a inhibited EGFR with an IC50 of 45 nM.")
    labels = {(e.text, e.label) for e in ents}
    assert ("3a", "COMPOUND") in labels
    assert ("EGFR", "ASSAY") in labels
    assert ("IC50", "PROPERTY") in labels


# ---------------------------------------------------------------------------
# extract_relations
# ---------------------------------------------------------------------------
def test_extract_relations_pce_triple() -> None:
    """The canonical PCE sentence yields a single quantitative triple."""
    config = _config()
    ner = SciNER(config)
    block = _block(
        "The perovskite MAPbI3 exhibits a power conversion efficiency (PCE) of 22.1%."
    )
    entities_by_block = {block.id: ner.extract(block.text)}

    triples = extract_relations([block], entities_by_block, config)

    assert len(triples) == 1
    t = triples[0]
    assert t.subject == "MAPbI3"
    assert t.subject_type == NodeType.MATERIAL
    assert t.predicate == "has_property"
    assert t.object == "power conversion efficiency"
    assert t.object_type == NodeType.PROPERTY
    assert t.relation == "="
    assert t.value == 22.1
    assert t.unit == "%"
    # Provenance is text-sourced and points back at the block.
    assert t.provenance.source_type == "text"
    assert t.provenance.element_id == block.id
    assert t.provenance.snippet is not None
    assert "power conversion efficiency" in t.provenance.snippet


def test_extract_relations_band_gap_ev() -> None:
    """A band-gap-in-eV phrasing parses value and unit correctly."""
    config = _config()
    ner = SciNER(config)
    block = _block(
        "MAPbI3 shows a band gap of 1.55 eV under AM1.5G illumination.",
        block_id="demo01-p1-blk1",
    )
    triples = extract_relations([block], {block.id: ner.extract(block.text)}, config)

    bandgaps = [t for t in triples if t.object == "band gap"]
    assert len(bandgaps) == 1
    assert bandgaps[0].value == 1.55
    assert bandgaps[0].unit == "eV"
    assert bandgaps[0].subject == "MAPbI3"


def test_extract_relations_ic50_compound() -> None:
    """A compound IC50 (nM) sentence yields a COMPOUND-subject triple."""
    config = _config()
    ner = SciNER(config)
    block = _block(
        "Compound 3a showed an IC50 of 45 nM against EGFR.",
        block_id="demo01-p2-blk0",
        page=2,
    )
    triples = extract_relations([block], {block.id: ner.extract(block.text)}, config)

    ic50s = [t for t in triples if t.object == "IC50"]
    assert len(ic50s) == 1
    t = ic50s[0]
    assert t.subject == "3a"
    assert t.subject_type == NodeType.COMPOUND
    assert t.value == 45.0
    assert t.unit == "nM"


def test_extract_relations_property_before_subject_phrasing() -> None:
    """The '<property> of <subject> was estimated at <value>' order is handled."""
    config = _config()
    ner = SciNER(config)
    block = _block(
        "The band gap of MAPbI3 was estimated at 1.55 eV.",
        block_id="demo01-p1-blk2",
    )
    triples = extract_relations([block], {block.id: ner.extract(block.text)}, config)
    bandgaps = [t for t in triples if t.object == "band gap"]
    assert len(bandgaps) == 1
    assert bandgaps[0].subject == "MAPbI3"
    assert bandgaps[0].value == 1.55


def test_extract_relations_no_measurement_no_triple() -> None:
    """A property mention without a measurement yields no triple."""
    config = _config()
    ner = SciNER(config)
    block = _block("MAPbI3 is a perovskite with a high power conversion efficiency.")
    triples = extract_relations([block], {block.id: ner.extract(block.text)}, config)
    assert triples == []


def test_extract_relations_requires_subject_and_property() -> None:
    """Blocks lacking either a subject or a property produce nothing."""
    config = _config()
    ner = SciNER(config)
    # Property + measurement but no subject entity.
    block = _block("A power conversion efficiency of 22.1% was reported.")
    triples = extract_relations([block], {block.id: ner.extract(block.text)}, config)
    assert all(t.subject_type != NodeType.MATERIAL or t.subject for t in triples)
    # No material/compound subject in the sentence -> no triple.
    assert triples == []


def test_extract_relations_deterministic_and_deduped() -> None:
    """Identical facts within a call are deduplicated; output is stable."""
    config = _config()
    ner = SciNER(config)
    sentence = "The perovskite MAPbI3 exhibits a power conversion efficiency (PCE) of 22.1%."
    block = _block(sentence + " " + sentence)
    triples = extract_relations([block], {block.id: ner.extract(block.text)}, config)
    # The same canonical fact stated twice collapses to one triple.
    assert len(triples) == 1


def test_extract_relations_empty_blocks() -> None:
    """No blocks -> no triples."""
    assert extract_relations([], {}, _config()) == []
